import copy
import hashlib
import logging
import os
import time
import pickle
import numpy as np
import torch
import torch.optim as optim
from torchvision.utils import save_image
from models.builders.syn_model import DATASET_IMAGE_SIZES, syn_model_initialization
from param_managers.client_params import client_params
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from param_managers.RoCoFed_params import RoCoFed_params
from roles.RA_utils import DiffAugment, ParamDiffAug
from roles.run_utils import clean_cuda_memory


class _PrivateProxyMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('torch', 'Size'):
            return torch.Size
        raise pickle.UnpicklingError(f'Unsupported private proxy metadata type: {module}.{name}')


class Client:

    def __init__(self, _id, local_data, local_dist, _time):
        self._id = _id
        self.local_data = local_data
        print(f'Client {_id} has {len(local_data)} samples.')
        self.data_size = len(local_data)
        self.local_dist = local_dist
        self._time = _time
        self.server = None
        self.image_syn = None
        self.label_syn = None
        self.images_all = None
        self.data_loader = None
        self.trainable_classes = None
        self.indices_class = [[] for _ in range(dataset_related_params.num_classes)]
        self.create_time = _time

    def local_learning_rate(self):
        lr = client_params['lr']
        if self.server.current_round > int(common_params.total_rounds * common_params.warmup_rounds):
            lr *= common_params.lr_decay ** (common_params.total_rounds - self.server.current_round)
        return lr

    def local_train(self, net):
        """
        :param net: nn.Module
        :return: updated model or local update
        """
        device = common_params.device
        epochs = client_params['epochs']
        lr = self.local_learning_rate()
        momentum = client_params['momentum']
        weight_decay = client_params['weight_decay']
        net.train()
        _optimizer = optim.SGD(net.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        criterion = torch.nn.CrossEntropyLoss()
        for _ in range(epochs):
            for inputs, labels in self.data_loader:
                inputs, labels = (inputs.to(device), labels.to(device))
                _optimizer.zero_grad()
                loss = criterion(net(inputs), labels)
                loss.backward()
                _optimizer.step()
        net.eval()
        return net

    def prepare_synthesis(self):
        if not self.local_data:
            self.trainable_classes = []
            self.images_all = torch.empty(0).to(common_params.device)
            return
        images_all = [torch.unsqueeze(self.server.syn_dataset[i][0], dim=0) for i in self.local_data]
        labels_all = [self.server.syn_dataset[i][1] for i in self.local_data]
        for i, lab in enumerate(labels_all):
            self.indices_class[lab].append(i)
        self.images_all = torch.cat(images_all, dim=0).to(common_params.device)
        # print(self.indices_class)
        self.trainable_classes = [c for c in range(dataset_related_params.num_classes) if len(self.indices_class[c]) >= common_params.MIN_SAMPLES_THRESHOLD]

    def local_data_synthesis_formal(self, *, save_artifacts=True, rng=None, im_dim=None):
        """
        Generate and save synthetic data
        """
        dsa_strategy = 'color_crop_cutout_flip_scale_rotate'
        dsa_param = ParamDiffAug()
        sampler = np.random if rng is None else rng
        im_dim = RoCoFed_params['im_dim'] if im_dim is None else im_dim

        def get_images(c, n):
            idx_shuffle = sampler.permutation(self.indices_class[c])[:n].tolist()
            return self.images_all[idx_shuffle]
        if self.image_syn is None or self.label_syn is None:
            self.image_syn = torch.randn(size=(dataset_related_params.num_classes * RoCoFed_params['img_per_class'], RoCoFed_params['color_ch'], *im_dim), dtype=torch.float, requires_grad=True, device=common_params.device)
            if RoCoFed_params['train_init']:
                for c in range(dataset_related_params.num_classes):
                    if len(self.indices_class[c]) >= RoCoFed_params['img_per_class']:
                        self.image_syn.data[c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']] = get_images(c, RoCoFed_params['img_per_class']).detach().data
            self.label_syn = torch.tensor([(np.ones(RoCoFed_params['img_per_class']) * i).tolist() for i in range(dataset_related_params.num_classes)], dtype=torch.long, requires_grad=False, device=common_params.device).view(-1)
        optimizer_img = optim.SGD([self.image_syn], lr=RoCoFed_params['train_syn_lr'], momentum=RoCoFed_params['train_syn_momentum'])
        optimizer_img.zero_grad()
        for epoch in range(RoCoFed_params['train_syn_epochs']):
            if hasattr(self, 'net'):
                self.net.reset_weights()
                net = self.net
            else:
                self.net = syn_model_initialization()
                net = self.net
            net.train()
            for param in list(net.parameters()):
                param.requires_grad = False
            loss = torch.tensor(0.0).to(common_params.device)
            for c in range(dataset_related_params.num_classes):
                if c not in self.trainable_classes:
                    continue
                img_real = get_images(c, self.local_dist[c])
                img_syn = self.image_syn[c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']].reshape(RoCoFed_params['img_per_class'], RoCoFed_params['color_ch'], *im_dim)
                if RoCoFed_params['dsa']:
                    seed = int(time.time() * 1000) % 100000 if rng is None else rng.randint(100000)
                    img_real = DiffAugment(img_real, dsa_strategy, seed=seed, param=dsa_param)
                    img_syn = DiffAugment(img_syn, dsa_strategy, seed=seed, param=dsa_param)

                def safe_process(net, images, requires_grad=False, batch_size=RoCoFed_params['train_batch_size']):
                    results = []
                    for i in range(0, len(images), batch_size):
                        batch = images[i:i + batch_size]
                        with torch.set_grad_enabled(requires_grad):
                            if hasattr(net, 'embed'):
                                result = net.embed(batch)
                            else:
                                result = net(batch)
                        results.append(result)
                    return torch.cat(results, dim=0)
                real_feature = safe_process(net, img_real, requires_grad=False).detach()
                synthetic_feature = safe_process(net, img_syn, requires_grad=True)
                real_logits = safe_process(net, img_real, requires_grad=False).detach()
                synthetic_logits = safe_process(net, img_syn, requires_grad=True)
                loss += torch.sum((torch.mean(real_feature, dim=0) - torch.mean(synthetic_feature, dim=0)) ** 2)
                loss += torch.sum((torch.mean(real_logits, dim=0) - torch.mean(synthetic_logits, dim=0)) ** 2)
            if loss:
                optimizer_img.zero_grad()
                loss.backward()
                optimizer_img.step()
        result = (copy.deepcopy(self.image_syn.detach()), copy.deepcopy(self.label_syn.detach()))
        result0_trim = torch.empty(0, dtype=torch.float32, device=common_params.device)
        result1_trim = torch.empty(0, dtype=torch.long, device=common_params.device)
        for c in self.trainable_classes:
            result0_tensor = result[0][c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']]
            result1_tensor = result[1][c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']]
            result0_trim = torch.cat((result0_trim, result0_tensor), dim=0)
            result1_trim = torch.cat((result1_trim, result1_tensor), dim=0)
        if not save_artifacts:
            return result0_trim, result1_trim
        saved_syn_dir = os.path.join(f'saved_results/', f'{dataset_related_params.dataset}_{common_params.MIN_SAMPLES_THRESHOLD}/', f'seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{self.server.current_round}/', f'syn_data')
        image_save_path = os.path.join(saved_syn_dir, f'client_{self._id}_images.pt')
        label_save_path = os.path.join(saved_syn_dir, f'client_{self._id}_labels.pt')
        meta_save_path = os.path.join(saved_syn_dir, f'client_{self._id}_meta.pkl')
        try:
            os.makedirs(saved_syn_dir, exist_ok=True)
            torch.save(result0_trim, image_save_path)
            torch.save(result1_trim, label_save_path)
            meta_data = {'client_id': self._id, 'round': self.server.current_round, 'seed': dataset_related_params.seed, 'dataset': dataset_related_params.dataset, 'trainable_classes': self.trainable_classes, 'data_shape': result0_trim.shape, 'timestamp': time.time()}
            meta_data['clean_synthesis'] = self._synthesis_identity(im_dim)
            with open(meta_save_path, 'wb') as f:
                pickle.dump(meta_data, f)
        except Exception as e:
            pass
        if RoCoFed_params['syn_visualization']:
            localtime = self.create_time
            if len(result0_trim):
                mean = []
                std = []
                if dataset_related_params.dataset.lower() == 'cifar10':
                    mean = [0.4914, 0.4822, 0.4465]
                    std = [0.2023, 0.1994, 0.201]
                elif dataset_related_params.dataset.lower() == 'cifar20':
                    mean = [0.5071, 0.4867, 0.4408]
                    std = [0.2675, 0.2565, 0.2761]
                elif dataset_related_params.dataset.lower() == 'cifar100':
                    mean = [0.5071, 0.4867, 0.4408]
                    std = [0.2675, 0.2565, 0.2761]
                elif dataset_related_params.dataset.lower() == 'tinyimagenet':
                    mean = [0.4802, 0.4481, 0.3975]
                    std = [0.2302, 0.2265, 0.2262]
                time_stamp = f'{localtime[1]:02}{localtime[2]:02}{localtime[3]:02}{localtime[4]:02}'
                saved_syn_dir = os.path.join(f'saved_results/{dataset_related_params.dataset}/seed {dataset_related_params.seed}/drcl_{dataset_related_params.dirichlet_alpha}/', f'round {self.server.current_round}/syn_images')
                if not os.path.exists(saved_syn_dir):
                    os.makedirs(saved_syn_dir)
                save_syn_name = os.path.join(saved_syn_dir, f'{self._id}.png')
                image_syn_vis = copy.deepcopy(result0_trim.detach().cpu())
                for ch in range(RoCoFed_params['color_ch']):
                    image_syn_vis[:, ch] = image_syn_vis[:, ch] * std[ch] + mean[ch]
                image_syn_vis[image_syn_vis < 0] = 0.0
                image_syn_vis[image_syn_vis > 1] = 1.0
                save_image(image_syn_vis, save_syn_name, nrow=RoCoFed_params['img_per_class'])
        clean_cuda_memory()
        return (result0_trim, result1_trim)

    def _synthesis_identity(self, im_dim):
        settings = ('img_per_class', 'color_ch', 'train_syn_epochs',
                    'train_syn_lr', 'train_syn_momentum', 'train_init', 'train_batch_size', 'dsa')
        indices = np.array(sorted(self.local_data), dtype='<i8')
        return {
            'version': 1,
            'partition': hashlib.sha256(indices.tobytes()).hexdigest(),
            'preprocessing': repr(self.server.syn_dataset.transform),
            'num_classes': dataset_related_params.num_classes,
            'dirichlet_alpha': dataset_related_params.dirichlet_alpha,
            'min_samples': common_params.MIN_SAMPLES_THRESHOLD,
            'settings': {'im_dim': tuple(im_dim), **{key: RoCoFed_params[key] for key in settings}},
        }

    def synthesize_private_proxy(self, seed):
        # Keep the Stage 2 client's state and the normal training RNG streams intact.
        worker = copy.copy(self)
        worker.indices_class = [[] for _ in range(dataset_related_params.num_classes)]
        worker.image_syn = worker.label_syn = None
        worker.__dict__.pop('net', None)
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            worker.prepare_synthesis()
            if not worker.trainable_classes:
                return torch.empty(0), torch.empty(0, dtype=torch.long)
            images, labels = worker.local_data_synthesis_formal(
                save_artifacts=False, rng=np.random.RandomState(seed % 2**32),
                im_dim=worker.images_all.shape[-2:],
            )
        return images.cpu(), labels.cpu()

    def local_data_synthesis_reuse(self, *, private_source=None):
        """
        Load previously saved synthetic data
        """
        saved_syn_dir = os.path.join(f'saved_results/', f'{dataset_related_params.dataset}_{common_params.MIN_SAMPLES_THRESHOLD}/', f'seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{self.server.current_round}/', f'syn_data')
        if private_source is not None:
            saved_syn_dir = private_source
        image_save_path = os.path.join(saved_syn_dir, f'client_{self._id}_images.pt')
        label_save_path = os.path.join(saved_syn_dir, f'client_{self._id}_labels.pt')
        meta_save_path = os.path.join(saved_syn_dir, f'client_{self._id}_meta.pkl')
        if not os.path.exists(image_save_path):
            raise FileNotFoundError(f'Synthetic image file not found: {image_save_path}')
        if not os.path.exists(label_save_path):
            raise FileNotFoundError(f'Synthetic label file not found: {label_save_path}')
        if not os.path.exists(meta_save_path):
            raise FileNotFoundError(f'Metadata file not found: {meta_save_path}')
        with open(meta_save_path, 'rb') as f:
            meta_data = pickle.load(f) if private_source is None else _PrivateProxyMetadata(f).load()
        errors = []
        if meta_data['client_id'] != self._id:
            errors.append(f"Client ID mismatch: saved {meta_data['client_id']} vs current {self._id}")
        if private_source is None and meta_data['round'] != self.server.current_round:
            errors.append(f"Round mismatch: saved {meta_data['round']} vs current {self.server.current_round}")
        if meta_data['seed'] != dataset_related_params.seed:
            errors.append(f"Seed mismatch: saved {meta_data['seed']} vs current {dataset_related_params.seed}")
        if meta_data['dataset'] != dataset_related_params.dataset:
            errors.append(f"Dataset mismatch: saved {meta_data['dataset']} vs current {dataset_related_params.dataset}")
        expected_classes = self.trainable_classes
        if private_source is not None:
            im_dim = DATASET_IMAGE_SIZES[dataset_related_params.dataset.lower()]
            expected_classes = [c for c, count in enumerate(self.local_dist)
                                if count >= common_params.MIN_SAMPLES_THRESHOLD]
            identity = meta_data.get('clean_synthesis')
            if identity is None:
                logging.warning('TAMP client=%s uses legacy proxy metadata in %s. '
                                'The source run must match the current split and preprocessing.',
                                self._id, saved_syn_dir)
            elif identity != self._synthesis_identity(im_dim):
                errors.append('Private proxy synthesis configuration or client partition differs.')
        if meta_data['trainable_classes'] != expected_classes:
            errors.append(f"Trainable classes mismatch: saved {meta_data['trainable_classes']} vs current {expected_classes}")
        if errors:
            error_msg = 'Synthetic data validation failed:\n' + '\n'.join(errors)
            raise ValueError(error_msg)
        device = 'cpu' if private_source is not None else common_params.device
        result0_trim = torch.load(image_save_path, map_location=device)
        result1_trim = torch.load(label_save_path, map_location=device)
        if result0_trim.shape != meta_data['data_shape']:
            raise ValueError(f"Data shape mismatch: saved {meta_data['data_shape']} vs loaded {result0_trim.shape}")
        if private_source is not None:
            expected_labels = torch.tensor(expected_classes, dtype=torch.long).repeat_interleave(
                RoCoFed_params['img_per_class']
            )
            image_shape = (len(expected_labels), RoCoFed_params['color_ch'], *im_dim)
            if (not torch.equal(result1_trim, expected_labels) or result1_trim.dtype != torch.long
                    or result0_trim.dtype != torch.float32 or not torch.isfinite(result0_trim).all()
                    or (len(expected_labels) and result0_trim.shape != image_shape)):
                raise ValueError(f'Invalid private proxy format for client {self._id} in {saved_syn_dir}')
        return (result0_trim, result1_trim)

    def local_data_synthesis(self):
        if common_params.reuse_synthetic_data == False:
            return self.local_data_synthesis_formal()
        else:
            return self.local_data_synthesis_reuse()

    def local_data_synthesis_to_debug(self):
        dsa_strategy = 'color_crop_cutout_flip_scale_rotate'
        dsa_param = ParamDiffAug()

        def get_images(c, n):
            idx_shuffle = np.random.permutation(self.indices_class[c])[:n].tolist()
            return self.images_all[idx_shuffle]
        print(f'Starting data condensation for client {self._id}')
        print(f'Trainable classes: {self.trainable_classes}')
        print(f'Local distribution: {self.local_dist}')
        for c in self.trainable_classes:
            available_samples = len(self.indices_class[c]) if c in self.indices_class else 0
            required_samples = self.local_dist[c]
            print(f'Class {c}: available samples={available_samples}, required samples={required_samples}')
        if self.image_syn is None or self.label_syn is None:
            print(f'Initializing synthetic images...')
            self.image_syn = torch.randn(size=(dataset_related_params.num_classes * RoCoFed_params['img_per_class'], RoCoFed_params['color_ch'], RoCoFed_params['im_dim'][0], RoCoFed_params['im_dim'][1]), dtype=torch.float, requires_grad=True, device=common_params.device)
            if RoCoFed_params['train_init']:
                for c in range(dataset_related_params.num_classes):
                    if len(self.indices_class[c]) >= RoCoFed_params['img_per_class']:
                        self.image_syn.data[c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']] = get_images(c, RoCoFed_params['img_per_class']).detach().data
                        print(f'Class {c} initialized with real data')
                    else:
                        print(f'Class {c} initialized with random data (insufficient samples)')
            self.label_syn = torch.tensor([(np.ones(RoCoFed_params['img_per_class']) * i).tolist() for i in range(dataset_related_params.num_classes)], dtype=torch.long, requires_grad=False, device=common_params.device).view(-1)
        optimizer_img = optim.SGD([self.image_syn], lr=RoCoFed_params['train_syn_lr'], momentum=RoCoFed_params['train_syn_momentum'])
        optimizer_img.zero_grad()
        print(f"Starting synthetic data training for {RoCoFed_params['train_syn_epochs']} epochs")
        for epoch in range(RoCoFed_params['train_syn_epochs']):
            if hasattr(self, 'net'):
                self.net.reset_weights()
                net = self.net
            else:
                self.net = syn_model_initialization()
                net = self.net
            net.train()
            for param in list(net.parameters()):
                param.requires_grad = False
            loss = torch.tensor(0.0).to(common_params.device)
            valid_classes_count = 0
            for c in range(dataset_related_params.num_classes):
                if c not in self.trainable_classes:
                    continue
                if len(self.indices_class[c]) < self.local_dist[c]:
                    print(f'Epoch {epoch}: Class {c} skipped - insufficient real data')
                    continue
                img_real = get_images(c, self.local_dist[c])
                img_syn = self.image_syn[c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']].reshape(RoCoFed_params['img_per_class'], RoCoFed_params['color_ch'], RoCoFed_params['im_dim'][0], RoCoFed_params['im_dim'][1])
                if torch.isnan(img_syn).any() or torch.isinf(img_syn).any():
                    continue
                if RoCoFed_params['dsa']:
                    seed = int(time.time() * 1000) % 100000
                    img_real = DiffAugment(img_real, dsa_strategy, seed=seed, param=dsa_param)
                    img_syn = DiffAugment(img_syn, dsa_strategy, seed=seed, param=dsa_param)
                output_real = net.embed(img_real).detach()
                output_syn = net.embed(img_syn)
                if torch.isnan(output_syn).any() or torch.isinf(output_syn).any():
                    continue
                loss += torch.sum((torch.mean(output_real, dim=0) - torch.mean(output_syn, dim=0)) ** 2)
                valid_classes_count += 1
            if epoch % 10 == 0:
                print(f'Epoch {epoch}: valid classes={valid_classes_count}, loss={(loss.item() if loss else 0):.6f}')
            if loss and valid_classes_count > 0:
                optimizer_img.zero_grad()
                loss.backward()
                if torch.isnan(self.image_syn.grad).any() or torch.isinf(self.image_syn.grad).any():
                    optimizer_img.zero_grad()
                else:
                    optimizer_img.step()
            else:
                print(f'Epoch {epoch}: no valid loss, skipping update')
        result = (copy.deepcopy(self.image_syn.detach()), copy.deepcopy(self.label_syn.detach()))
        result0_trim = torch.empty(0, dtype=torch.float32, device=common_params.device)
        result1_trim = torch.empty(0, dtype=torch.long, device=common_params.device)
        print(f'Trimming results for trainable classes: {self.trainable_classes}')
        trim_count = 0
        for c in self.trainable_classes:
            result0_tensor = result[0][c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']]
            result1_tensor = result[1][c * RoCoFed_params['img_per_class']:(c + 1) * RoCoFed_params['img_per_class']]
            if result0_tensor.numel() == 0:
                print(f'Class {c} trimming resulted in empty tensor')
                continue
            result0_trim = torch.cat((result0_trim, result0_tensor), dim=0)
            result1_trim = torch.cat((result1_trim, result1_tensor), dim=0)
            trim_count += 1
            print(f'Class {c} trimmed successfully, current total samples: {len(result0_trim)}')
        print(f'Trimming complete: processed {trim_count} classes, final sample count: {len(result0_trim)}')
        if result0_trim.numel() == 0:
            print(f'Warning: final dataset is empty!')
            print(f'Possible causes:')
            print(f'- trainable_classes is empty: {len(self.trainable_classes) == 0}')
            print(f'- all classes have insufficient data')
        else:
            print(f'Successfully generated synthetic data: {result0_trim.shape}')
        if RoCoFed_params['syn_visualization']:
            pass
        return (result0_trim, result1_trim)
