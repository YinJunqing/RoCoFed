import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import logging
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split
from attacks.adversary import Adversary
from param_managers.data_related_params import dataset_related_params
from param_managers.common_params import common_params
from param_managers.client_params import client_params

class AMAAdversary(Adversary):

    def __init__(self, adversary_list, adversary_id=None, attack_epoch=10):
        """"""
        super(AMAAdversary, self).__init__(adversary_list, adversary_id)
        self.local_model = None
        self.attack_epoch = attack_epoch
        self._init_hyperparams_by_dataset()
        self.features_hook = None
        self.logits = None

    def _init_hyperparams_by_dataset(self):
        dataset = dataset_related_params.dataset
        pass
        if dataset == 'purchase':
            self.attack_lr = 0.5
            self.lambda_reg = 1e-05
        elif dataset == 'cifar10':
            self.attack_lr = 0.01
            self.lambda_reg = 0.0001
        elif dataset == 'cifar100':
            self.attack_lr = 0.01
            self.lambda_reg = 0.0001
        elif dataset == 'tinyimagenet':
            self.attack_lr = 0.01
            self.lambda_reg = 0.0001
        pass

    def _hook_fn(self, module, input, output):
        self.logits = output

    def _setup_logits_hook(self, model):
        if self.features_hook is not None:
            self.features_hook.remove()
        linear_layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                linear_layers.append((name, module))
        if linear_layers:
            last_layer_name, last_layer = linear_layers[-1]
            pass
            self.features_hook = last_layer.register_forward_hook(self._hook_fn)
            return True
        else:
            logging.warning('AMA: ，hook')
            return False

    def modify_updates(self, updates, last_rnd_Mg_net, mal_merge_data, n_malicious, current_round):
        """"""
        self.local_model = copy.deepcopy(last_rnd_Mg_net)
        self.local_model.to(common_params.device)
        for param in self.local_model.parameters():
            param.requires_grad = True
        train_loader, val_loader = self._prepare_dataloaders(mal_merge_data, n_malicious)
        pass
        self._train_benign_model(train_loader, current_round)
        benign_ref_params = {k: v.detach().clone() for k, v in self.local_model.state_dict().items()}
        best_w, best_acc = self._generate_adversarial_param(train_loader, val_loader, benign_ref_params)
        original_global_params = last_rnd_Mg_net.state_dict()
        mal_update_vec_list = []
        benign_update_vec_list = []
        perturb_vec_list = []
        for k in original_global_params.keys():
            global_param_val = original_global_params[k].to(common_params.device)
            if k in best_w:
                w_prime_val = best_w[k]
                w_benign_val = benign_ref_params[k]
                diff_total = w_prime_val - global_param_val
                mal_update_vec_list.append(diff_total.float().flatten())
                diff_benign = w_benign_val - global_param_val
                benign_update_vec_list.append(diff_benign.float().flatten())
                diff_perturb = w_prime_val - w_benign_val
                perturb_vec_list.append(diff_perturb.float().flatten())
        mal_update_vec = torch.cat(mal_update_vec_list)
        benign_update_vec = torch.cat(benign_update_vec_list)
        perturb_vec = torch.cat(perturb_vec_list)
        norm_total = torch.norm(mal_update_vec).item()
        norm_benign = torch.norm(benign_update_vec).item()
        norm_perturb = torch.norm(perturb_vec).item()
        logging.info(f"AMA Update Breakdown: Total Norm ||w' - w_g||: {norm_total:.4f} | Benign Move ||w_b - w_g||: {norm_benign:.4f} | Attack Perturb ||w' - w_b||: {norm_perturb:.4f}")
        if torch.isnan(mal_update_vec).any():
            logging.error('!!! AMA  NaN ， !!!')
        mal_tensor_block = torch.stack([mal_update_vec] * n_malicious)
        if updates.dim() == 1:
            updates = updates.unsqueeze(0)
        mixed_updates = torch.cat([updates, mal_tensor_block], dim=0)
        pass
        return mixed_updates

    def _train_benign_model(self, train_loader, current_round):
        """"""
        self.local_model.train()
        epochs = client_params['epochs']
        lr = client_params['lr']
        momentum = client_params['momentum']
        weight_decay = client_params['weight_decay']
        if current_round > int(common_params.total_rounds * common_params.warmup_rounds):
            lr = lr * common_params.lr_decay ** (common_params.total_rounds - current_round)
        optimizer = optim.SGD(self.local_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        batches = 0
        for _ in range(epochs):
            for inputs, labels in train_loader:
                inputs, labels = (inputs.to(common_params.device), labels.to(common_params.device))
                optimizer.zero_grad()
                outputs = self.local_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                batches += 1
        avg_loss = total_loss / batches if batches > 0 else 0
        pass

    def _prepare_dataloaders(self, mal_data, n_malicious=1):
        if isinstance(mal_data, (tuple, list)) and len(mal_data) == 2:
            data_tensor, label_tensor = mal_data
            total_samples = len(data_tensor)
            single_client_samples = int(total_samples / n_malicious)
            logging.info(f'AMA Data Prep: Total Malicious Data={total_samples}, Simulating Single Client Data={single_client_samples}')
            dataset_full = TensorDataset(data_tensor, label_tensor)
            subset, _ = random_split(dataset_full, [single_client_samples, total_samples - single_client_samples], generator=torch.Generator().manual_seed(901 + dataset_related_params.seed))
            train_size = int(0.8 * len(subset))
            val_size = len(subset) - train_size
            train_set, val_set = random_split(subset, [train_size, val_size], generator=torch.Generator().manual_seed(dataset_related_params.seed))
            train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
            val_loader = DataLoader(val_set, batch_size=64, shuffle=False)
            return (train_loader, val_loader)
        raise ValueError('Error')

    def _get_model_logits(self, model, inputs, use_hook=True):
        model.eval()
        if hasattr(model, 'forward_logits'):
            return model.forward_logits(inputs)
        if use_hook and self.features_hook is not None:
            try:
                self.logits = None
                _ = model(inputs)
                if self.logits is not None:
                    return self.logits
            except Exception as e:
                logging.warning(f'Hook: {e}')
        outputs = model(inputs)
        row_sums = torch.sum(outputs, dim=1)
        is_probability = torch.allclose(row_sums, torch.ones_like(row_sums), rtol=0.001)
        if is_probability:
            logits = torch.log(outputs + 1e-08)
            return logits
        else:
            return outputs

    def _compute_f_wx(self, model, inputs, labels):
        try:
            logits = self._get_model_logits(model, inputs)
            batch_size = logits.size(0)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                raise ValueError('Invalid logits')
            batch_indices = torch.arange(batch_size, device=logits.device)
            correct_logits = logits[batch_indices, labels]
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[batch_indices, labels] = True
            masked_logits = logits.clone()
            masked_logits[mask] = -1000000000.0
            max_wrong_logits, _ = torch.max(masked_logits, dim=1)
            diff = correct_logits - max_wrong_logits
            softplus_val = F.softplus(diff)
            f_val = softplus_val - torch.tensor(np.log(2), device=logits.device)
            return f_val
        except Exception as e:
            with torch.no_grad():
                outputs = model(inputs)
                ce_loss = F.cross_entropy(outputs, labels, reduction='none')
                f_val = -ce_loss
            return f_val

    def _generate_adversarial_param(self, data_loader, val_loader, ref_params):
        """"""
        current_lambda = self.lambda_reg
        optimizer = optim.SGD(self.local_model.parameters(), lr=self.attack_lr)
        hook_success = self._setup_logits_hook(self.local_model)
        if not hook_success:
            logging.warning('AMA: logits hook，logits')
        acc_history = []
        best_acc = float('inf')
        best_w = {k: v.detach().clone() for k, v in self.local_model.state_dict().items()}
        acc_current = self._validate(self.local_model, val_loader)
        acc_history.append(acc_current)
        pass
        epoch = 0
        patience = 0
        while epoch < self.attack_epoch:
            self.local_model.train()
            total_loss = 0.0
            total_f_wx = 0.0
            total_dist = 0.0
            batch_count = 0
            for inputs, labels in data_loader:
                inputs, labels = (inputs.to(common_params.device), labels.to(common_params.device))
                optimizer.zero_grad()
                f_wx = self._compute_f_wx(self.local_model, inputs, labels)
                loss_task = f_wx.mean()
                dist_sq = torch.tensor(0.0).to(common_params.device)
                for name, param in self.local_model.named_parameters():
                    if name in ref_params:
                        v_ref = ref_params[name]
                        dist_sq += torch.sum((param - v_ref) ** 2)
                dist = torch.sqrt(dist_sq + 1e-09)
                loss = loss_task + current_lambda * dist
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), max_norm=10.0)
                optimizer.step()
                total_loss += loss.item()
                total_f_wx += loss_task.item()
                total_dist += dist.item()
                batch_count += 1
            acc_current = self._validate(self.local_model, val_loader)
            avg_loss = total_loss / batch_count if batch_count > 0 else 0
            avg_f_wx = total_f_wx / batch_count if batch_count > 0 else 0
            avg_dist = total_dist / batch_count if batch_count > 0 else 0
            if acc_current < best_acc:
                best_acc = acc_current
                best_w = {k: v.detach().clone() for k, v in self.local_model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            logging.info(f"AMA Epoch {epoch + 1}/{self.attack_epoch}: Loss={avg_loss:.4f}, f(w',x)={avg_f_wx:.4f}, Dist(w',w)={avg_dist:.4f}, Acc={acc_current:.4f}")
            if len(acc_history) > 0 and acc_current >= acc_history[-1]:
                with torch.no_grad():
                    diff_vecs = []
                    for k in ref_params.keys():
                        if k in best_w:
                            d = best_w[k] - ref_params[k]
                            diff_vecs.append(d.flatten())
                    if diff_vecs:
                        full_diff_vec = torch.cat(diff_vecs)
                        diff_norm = torch.norm(full_diff_vec).item()
                        logging.info(f'AMA Monitor: Early Stop Triggered. Best Attack Model Diff Norm (vs Benign): {diff_norm:.4f}')
                pass
                break
            acc_history.append(acc_current)
            if patience >= 3:
                break
            epoch += 1
        if self.features_hook is not None:
            self.features_hook.remove()
            self.features_hook = None
        pass
        return (best_w, best_acc)

    def _validate(self, model, val_loader):
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = (inputs.to(common_params.device), labels.to(common_params.device))
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total if total > 0 else 0
