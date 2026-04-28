from __future__ import print_function

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import tqdm
from sklearn.mixture import GaussianMixture
from torchvision import transforms

from models.backbones.preact_resnet import ResNet18
from models.wrappers.simclr import SimCLRWrapper
from param_managers.clr_params import hyper_params
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from rectification.gmm import gmm_based_assignment
from rectification.utils import IndexedDataset, MultiViewTransform, is_root_worker, move_batch_to_device


@dataclass
class CLRDataBundle:
    """Datasets, loaders, and labels used by one CLR refinement round."""

    train_dataset: torch.utils.data.Dataset
    memory_dataset: torch.utils.data.Dataset
    train_loader: torch.utils.data.DataLoader
    memory_loader: torch.utils.data.DataLoader
    labels: torch.Tensor
    num_clusters: int


class SyntheticImageDataset(torch.utils.data.Dataset):
    """Dataset wrapper for RoCoFed condensed PIL images and noisy labels."""

    def __init__(self, images, labels: torch.Tensor, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = self.images[index]
        label = self.labels[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class CLRTransformFactory:
    """Build the deterministic and multi-view transforms used by CLR."""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name

    def normalize(self):
        normalize_params = {
            'mnist': [(0.1307,), (0.3081,)],
            'cifar10': [(0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201)],
            'cifar20': [(0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)],
            'cifar100': [(0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)],
            'imagenet': [(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)],
            'tinyimagenet': [(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)],
            'stl10': [(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)],
        }
        if self.dataset_name not in normalize_params:
            mean, std = normalize_params['imagenet']
            print(f'Dataset {self.dataset_name} does not exist in normalize_params, use default normalizations: mean {str(mean)}, std {str(std)}.')
        else:
            mean, std = normalize_params[self.dataset_name]
        return transforms.Normalize(mean=mean, std=std, inplace=True)

    def train_transform(self):
        normalize = self.normalize()
        strong_transform = transforms.Compose([
            transforms.RandomResizedCrop(
                size=hyper_params['img_size'],
                scale=(hyper_params['resized_crop_scale'], 1),
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomSolarize(threshold=128, p=0.5),
            transforms.ToTensor(),
            normalize,
        ])
        weak_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(hyper_params['img_size'], padding=int(hyper_params['img_size'] * 0.125)),
            transforms.ToTensor(),
            normalize,
        ])
        return MultiViewTransform([weak_transform, strong_transform, strong_transform])

    def test_transform(self):
        normalize = self.normalize()
        transform_steps = []
        if hyper_params['test_resized_crop']:
            transform_steps.extend([transforms.Resize(256), transforms.CenterCrop(224)])
        transform_steps.extend([self._resize_if_needed, transforms.ToTensor(), normalize])
        return transforms.Compose(transform_steps)

    @staticmethod
    def _resize_if_needed(image):
        size = (hyper_params['img_size'], hyper_params['img_size'])
        if image.size == size:
            return image
        return image.resize(size)


class IterationLearningRatePolicy:
    """Compute per-iteration learning rates inside one CLR call."""

    def __init__(self, params: dict[str, Any]):
        self.params = params

    def __call__(self, n_iter: int, max_lr: float, iter_per_epoch: int) -> float:
        epoch = n_iter / iter_per_epoch
        if epoch < self.params['warmup_epochs']:
            return max_lr * epoch / self.params['warmup_epochs']
        if self.params['step_lr']:
            return self._step_decay(epoch, max_lr)
        return self._cosine_decay(epoch, max_lr)

    def _step_decay(self, epoch: float, max_lr: float) -> float:
        lr = max_lr
        for milestone in self.params['lr_decay_milestone']:
            if epoch >= milestone:
                lr *= self.params['lr_decay_gamma']
        return lr

    def _cosine_decay(self, epoch: float, max_lr: float) -> float:
        min_lr = max_lr * self.params['learning_eta_min']
        cosine = np.cos((epoch - self.params['warmup_epochs']) * np.pi / self.params['epochs'])
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + cosine)


class RoundLearningRatePolicy:
    """Compute the round-level base LR used before iteration scheduling."""

    def __init__(self, params: dict[str, Any]):
        self.params = params

    def __call__(self, current_round: int) -> float:
        max_lr = self.params['max_lr']
        min_lr = self.params['min_lr']
        begin_rnd = self.params['lr_decay_begin_rnd']
        end_rnd = self.params['lr_decay_end_rnd']
        if common_params.data_attack_method in ['Dynamic_LabFlp', 'Random_Noise']:
            return max_lr
        if common_params.data_attack_method == 'Static_LabFlp':
            if current_round < begin_rnd:
                return max_lr
            if current_round >= end_rnd:
                return min_lr
            cosine = np.cos((current_round - begin_rnd) * np.pi / (end_rnd - begin_rnd))
            return min_lr + 0.5 * (max_lr - min_lr) * (1 + cosine)
        return max_lr


class CLR:
    """Stateful controller for RoCoFed contrastive label rectification."""

    single_view = False
    l2_normalize = True

    def __init__(self):
        self.verbose = is_root_worker()
        total_batch_size = hyper_params['batch_size'] * hyper_params['acc_grd_step']
        hyper_params['max_lr'] = hyper_params['max_lr'] * (total_batch_size / 256)
        if hyper_params['resume_epoch'] > 0:
            hyper_params['run_name'] = hyper_params['resume_name']
        self.cur_epoch = 1
        self.gmm_model = None
        self.real_labels = None
        self.cluster_labels = None
        self.transforms = CLRTransformFactory(dataset_related_params.dataset)
        self.iteration_lr = IterationLearningRatePolicy(hyper_params)

    def build_data_bundle(self, syn_images, syn_labels_poisoned: torch.Tensor) -> CLRDataBundle:
        """Create datasets and dataloaders for one synthetic-data window."""
        train_dataset = SyntheticImageDataset(
            syn_images,
            syn_labels_poisoned.clone(),
            transform=self.transforms.train_transform(),
        )
        memory_dataset = SyntheticImageDataset(
            syn_images,
            syn_labels_poisoned.clone(),
            transform=self.transforms.test_transform(),
        )
        train_loader, memory_loader = self._create_loaders(train_dataset, memory_dataset)
        labels = torch.as_tensor(np.array(train_dataset.labels.cpu()), device=common_params.device)
        return CLRDataBundle(
            train_dataset=train_dataset,
            memory_dataset=memory_dataset,
            train_loader=train_loader,
            memory_loader=memory_loader,
            labels=labels,
            num_clusters=dataset_related_params.num_classes,
        )

    def attach_round_data(
        self,
        data: CLRDataBundle,
        syn_images,
        syn_labels_poisoned: torch.Tensor,
        real_labels: torch.Tensor | None,
    ) -> None:
        """Store round-local datasets and labels on the controller."""
        self.real_labels = real_labels
        self.syn_images = syn_images
        self.syn_labels_poisoned = syn_labels_poisoned
        self.num_cluster = data.num_clusters
        self.train_loader = data.train_loader
        self.memory_loader = data.memory_loader
        self.sampler = data.train_loader.sampler
        self.iter_per_epoch = len(data.train_loader)
        self.gt_labels = data.labels

    def attach_model(self, clr_model: SimCLRWrapper) -> None:
        self.clr = clr_model.to(common_params.device)

    def adjust_learning_rate(self, n_iter: int, max_lr: float) -> None:
        """Update all optimizer parameter groups for the current iteration."""
        lr = self.iteration_lr(n_iter, max_lr, self.iter_per_epoch)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def train_step(self, inputs, indices, n_iter: int) -> None:
        """Run one optimization step of contrastive rectification."""
        self.clr.warmup = self.cur_epoch < hyper_params['warmup_epochs']
        images, _ = inputs
        im_w, im_q, im_k = images
        self.clr.train()
        losses = self.clr(im_w, im_q, im_k, indices)
        contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss = losses
        total_loss = (
            contrastive_loss
            + hyper_params['cls_loss_weight'] * (cls_loss1 + cls_loss2)
            + hyper_params['ent_loss_weight'] * ent_loss
            + hyper_params['ne_loss_weight'] * ne_loss
            + hyper_params['align_loss_weight'] * align_loss
        )
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

    def extract_features(self, model: SimCLRWrapper, loader: torch.utils.data.DataLoader):
        """Extract normalized projection features and classifier probabilities."""
        model.eval()
        encoder = model.encoder_q.to(common_params.device)
        classifier = model.classifier_q.to(common_params.device)
        projector = model.projector_q.to(common_params.device)
        all_features = []
        all_cluster_labels = []
        all_labels = []
        with torch.no_grad():
            for images, labels in tqdm.tqdm(loader, disable=not self.verbose):
                if torch.cuda.is_available():
                    images = images.to(common_params.device, non_blocking=True)
                    labels = labels.to(common_params.device, non_blocking=True)
                embedded = encoder.embed(images)
                all_features.append(F.normalize(projector(embedded), dim=1).cpu())
                all_cluster_labels.append(F.softmax(classifier(embedded), dim=1).cpu())
                all_labels.append(labels.cpu())
        features = torch.cat(all_features, dim=0)
        cluster_labels = torch.cat(all_cluster_labels, dim=0)
        labels = torch.cat(all_labels, dim=0)
        if torch.cuda.is_available():
            features = features.to(common_params.device)
            cluster_labels = cluster_labels.to(common_params.device)
            labels = labels.to(common_params.device)
        return features, cluster_labels, labels

    @torch.no_grad()
    def pseudo_labeling(self, n_iter: int) -> None:
        """Compatibility wrapper for refreshing CLR pseudo-label state."""
        self.refresh_pseudo_labels(n_iter)

    @torch.no_grad()
    def refresh_pseudo_labels(self, n_iter: int) -> None:
        """Run GMM assignment and update confidence, prototype, and cluster buffers."""
        if hyper_params['whole_dataset']:
            raise ValueError('whole_dataset is not supported in pseudo_labeling.')
        features, cluster_labels, _ = self.extract_features(self.clr, self.memory_loader)
        assignment = self._assign_contexts(features, cluster_labels, self.gt_labels)
        self._write_assignment_to_model(assignment)
        self.cluster_labels = cluster_labels
        if self.real_labels is not None:
            self.evaluate(
                self.clr,
                features,
                assignment['confidence'],
                cluster_labels,
                self.gt_labels,
                assignment['context_assignments'],
                n_iter,
            )

    def evaluate(self, model, features, confidence, cluster_labels, labels, context_assignments, n_iter):
        """Print the same lightweight label-quality diagnostics used by RoCoFed."""
        del model, features, confidence, context_assignments, n_iter
        if hyper_params['scale1'] is None:
            raise ValueError('scale1 is None')
        if hyper_params['scale2'] is None:
            raise ValueError('scale2 is None')
        is_clean = self.real_labels.cpu().numpy() == labels.cpu().numpy()
        train_acc = (torch.argmax(cluster_labels, dim=1).cpu() == self.real_labels).float().mean()
        print(f'num_of_dirty_labels = {len(is_clean) - is_clean.sum()},total = {len(is_clean)},train_acc = {train_acc}')

    def run_epochs(self, current_round: int, n_iter: int, round_base_lr: float) -> int:
        """Train CLR for the configured epoch window and refresh labels as needed."""
        has_logged_round_lr = False
        while self.cur_epoch <= hyper_params['epochs']:
            for batch in self.train_loader:
                inputs, indices = move_batch_to_device(batch, common_params.device)
                self.adjust_learning_rate(n_iter, round_base_lr)
                if not has_logged_round_lr:
                    has_logged_round_lr = True
                    self._log_round_lr(current_round)
                self.train_step(inputs, indices, n_iter)
                self.progress_bar.refresh()
                self.progress_bar.update()
                n_iter += 1
            if self._should_reassign_labels():
                self.refresh_pseudo_labels(n_iter)
            self.cur_epoch += 1
        return n_iter

    def prepare_progress(self) -> int:
        """Reset epoch/iteration counters for this call and create the progress bar."""
        n_iter = self.iter_per_epoch * hyper_params['resume_epoch'] + 1
        self.cur_epoch = int(hyper_params['resume_epoch'] + 1)
        self.progress_bar = tqdm.tqdm(
            total=self.iter_per_epoch * hyper_params['epochs'],
            initial=n_iter,
        )
        return n_iter

    def _assign_contexts(self, features: torch.Tensor, cluster_labels: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
        context_assignments, centers, self.gmm_model = gmm_based_assignment(
            features,
            cluster_labels,
            hyper_params,
            self.gmm_model,
        )
        context_assignments = context_assignments.to(labels.device)
        centers = centers.to(labels.device)
        normalized_losses = self._normalized_assignment_losses(context_assignments, labels)
        confidence = self._estimate_clean_confidence(normalized_losses, labels)
        return {
            'confidence': confidence,
            'context_assignments': context_assignments,
            'centers': centers,
        }

    def _normalized_assignment_losses(self, context_assignments: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
        row_ids = torch.arange(labels.size(0), device=labels.device)
        losses = -context_assignments[row_ids, labels].cpu().numpy()[:, np.newaxis]
        loss_min = losses.min()
        loss_max = losses.max()
        denominator = loss_max - loss_min
        if np.abs(denominator) < 1e-10:
            raise ValueError(f'Denominator too small: {denominator}')
        return (losses - loss_min) / denominator

    def _estimate_clean_confidence(self, losses: np.ndarray, labels: torch.Tensor) -> torch.Tensor:
        labels_np = labels.cpu().numpy()
        confidence = np.zeros((losses.shape[0],))
        if hyper_params['sep_gmm']:
            for cluster_id in range(self.num_cluster):
                cluster_mask = labels_np == cluster_id
                confidence[cluster_mask] = self._fit_clean_component(losses[cluster_mask, :])
        else:
            confidence = self._fit_clean_component(losses)
        return torch.from_numpy(confidence).float().to(common_params.device)

    @staticmethod
    def _fit_clean_component(losses: np.ndarray) -> np.ndarray:
        gaussian_mixture = GaussianMixture(n_components=2, random_state=0).fit(losses)
        posterior_probs = gaussian_mixture.predict_proba(losses)
        posterior_probs = posterior_probs / posterior_probs.sum(1)[:, np.newaxis]
        return posterior_probs[:, np.argmin(gaussian_mixture.means_)]

    def _write_assignment_to_model(self, assignment: dict[str, torch.Tensor]) -> None:
        self.clr.confidences.copy_(assignment['confidence'].float())
        self.clr.prototypes.copy_(assignment['centers'])
        self.clr.context_assignments.copy_(assignment['context_assignments'].float())

    def _create_loaders(self, train_dataset, memory_dataset):
        persistent_workers = False
        train_loader = torch.utils.data.DataLoader(
            IndexedDataset(train_dataset),
            batch_size=hyper_params['batch_size'],
            shuffle=True,
            num_workers=hyper_params['num_workers'],
            pin_memory=hyper_params['pin_memory'],
            drop_last=True,
            sampler=None,
            persistent_workers=persistent_workers,
        )
        memory_loader = torch.utils.data.DataLoader(
            memory_dataset,
            batch_size=hyper_params['batch_size'],
            shuffle=False,
            num_workers=hyper_params['num_workers'],
            pin_memory=hyper_params['pin_memory'],
            sampler=None,
            persistent_workers=persistent_workers,
        )
        return train_loader, memory_loader

    def _should_reassign_labels(self) -> bool:
        return self.cur_epoch % hyper_params['reassign'] == 0

    def _log_round_lr(self, current_round: int) -> None:
        lr = self.optimizer.param_groups[0]['lr']
        print(f"round {current_round} Learning Rate: {lr}")
        logging.info(f"round {current_round} Learning Rate: {lr}")


class CLRSession:
    """Owns persistent CLR model state across RoCoFed rounds."""

    def __init__(self):
        self.controller: CLR | None = None
        self.wrapper: SimCLRWrapper | None = None
        self.init_time: str | None = None
        self.load_dir: str | None = None
        self.round_lr = RoundLearningRatePolicy(hyper_params)

    def request_checkpoint_load(self, load_dir: str, resume_epoch: int) -> None:
        self.load_dir = load_dir
        print(f'@ CLR will be loaded model from {self.load_dir} @')
        hyper_params['resume_epoch'] = resume_epoch

    def run(
        self,
        syn_images,
        syn_labels_poisoned: torch.Tensor,
        current_round: int,
        real_labels: torch.Tensor | None = None,
        info: str = '',
    ) -> torch.Tensor:
        if len(syn_images) != len(syn_labels_poisoned):
            raise ValueError(f'Input data mismatch: images={len(syn_images)}, labels={len(syn_labels_poisoned)}')

        print('@ Executing contrastiveLearning @')
        self._ensure_controller()
        data = self.controller.build_data_bundle(syn_images, syn_labels_poisoned)
        self.controller.attach_round_data(data, syn_images, syn_labels_poisoned, real_labels)

        self._ensure_wrapper(num_samples=len(data.labels), num_clusters=data.num_clusters)
        self.controller.attach_model(self.wrapper)

        n_iter = self.controller.prepare_progress()
        self.controller.refresh_pseudo_labels(n_iter)
        round_base_lr = self.round_lr(current_round)
        self.controller.run_epochs(current_round, n_iter, round_base_lr)
        self._save_checkpoint(info)
        self.controller.scheduler.step()
        return self.controller.cluster_labels

    def _ensure_controller(self) -> None:
        if self.controller is not None:
            return
        self._seed_everything(dataset_related_params.seed)
        self.controller = CLR()
        if self.init_time is None:
            self.init_time = f"{time.strftime('%m%d%H%M%S', time.localtime(time.time()))}"

    def _ensure_wrapper(self, num_samples: int, num_clusters: int) -> None:
        if self.wrapper is None:
            print('@ CLR is initializing @')
            self.wrapper = self._build_wrapper(num_clusters)
            self._load_checkpoint_if_requested()
            if hyper_params['syncbn']:
                self.wrapper = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.wrapper)
            self._build_optimizer()

        self.wrapper.register_rectification_buffers(num_samples, num_clusters)
        self.wrapper.register_buffer('pseudo_labels', self.controller.gt_labels.to(common_params.device))

    def _build_wrapper(self, num_clusters: int) -> SimCLRWrapper:
        if hyper_params['arch'] != 'simclr':
            raise NotImplementedError
        dim_in = int(hyper_params['img_size'] ** 2 / 2)
        return SimCLRWrapper(
            encoder_type=ResNet18,
            in_dim=dim_in,
            fea_dim=hyper_params['feat_dim'],
            T=hyper_params['temp'],
            num_cluster=num_clusters,
            mixup_alpha=hyper_params['mixup_alpha'],
            scale1=hyper_params['scale1'],
            scale2=hyper_params['scale2'],
        )

    def _build_optimizer(self) -> None:
        params = list(self.wrapper.parameters())
        optimizer = torch.optim.SGD(
            params=params,
            lr=hyper_params['max_lr'],
            momentum=hyper_params['momentum'],
            weight_decay=hyper_params['weight_decay'],
        )
        self.controller.optimizer = optimizer
        self.controller.scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    def _load_checkpoint_if_requested(self) -> None:
        if not self.load_dir:
            return
        print(f'@ CLR is loading model from {self.load_dir} @')
        states = torch.load(self.load_dir)
        self.wrapper.load_state_dict(states['clr'], strict=False)
        self.wrapper.encoder_q.load_state_dict(states['encoder_q'])
        self.wrapper.projector_q.load_state_dict(states['projector_q'])
        self.wrapper.classifier_q.load_state_dict(states['classifier_q'])

    def _save_checkpoint(self, info: str) -> None:
        save_dir = os.path.dirname(hyper_params['save_dir'])
        save_dir = os.path.join(save_dir, f'clr_{self.init_time}')
        os.makedirs(save_dir, exist_ok=True)
        states = {
            'clr': self.wrapper.state_dict(),
            'encoder_q': self.wrapper.encoder_q.state_dict(),
            'projector_q': self.wrapper.projector_q.state_dict(),
            'classifier_q': self.wrapper.classifier_q.state_dict(),
        }
        torch.save(states, os.path.join(save_dir, f'clr_model_{info}.pt'))

    @staticmethod
    def _seed_everything(seed: int) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)


_SESSION = CLRSession()


def init_clr(_load_dir, resume_epoch):
    """Configure CLR to load an existing checkpoint on the next run."""
    _SESSION.request_checkpoint_load(_load_dir, resume_epoch)


def run_contrastive_rectification(syn_images, syn_labels_poisoned, current_round, real_labels=None, info=''):
    """Run RoCoFed contrastive rectification and return cluster probabilities."""
    return _SESSION.run(syn_images, syn_labels_poisoned, current_round, real_labels=real_labels, info=info)


def contrastiveLearning(syn_images, syn_labels_poisoned, current_round, real_labels=None, info=''):
    """Compatibility entry point for existing RoCoFed callers."""
    return run_contrastive_rectification(syn_images, syn_labels_poisoned, current_round, real_labels=real_labels, info=info)
