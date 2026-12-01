import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from torch.utils.data import TensorDataset, DataLoader
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from param_managers.RoCoFed_params import RoCoFed_params
from rectification import clr
from utils.RoCoFed_utils import load_window_data, S_bar_to_pil_torchvision, train_syn_model, save_unrevise_data, save_model_and_data, eva_rectify_performance

class Client_Delivery:
    """"""

    def __init__(self, client_id, update, loss_vector, features, probs):
        self.client_id = client_id
        self.loss_vector = loss_vector.detach().cpu()
        self.avg_loss = self.loss_vector.mean().item()
        self.feature_distribution = features.detach().cpu()
        self.prediction_distribution = probs.detach().cpu()
        # Keep the original CPU norm reduction used by elite clipping.
        self.update_norm = torch.norm(update.detach().cpu()).item()
        self.raw_metrics = {'loss': self.avg_loss, 'feature_dist': 0.0, 'behavior_div': 0.0}
        self.trust_score = 0.0

class RoCoFed:

    def __init__(self, config):
        self.config = config
        self.device = common_params.device
        self.seed = dataset_related_params.seed
        self.sliding_window = []
        self.syn_delta = config['syn_delta']
        if common_params.stage_num == 2:
            if common_params.Ablation_type == 'w.NC-AGG':
                self.trusted_data = config['proxy_data'].tensors
            else:
                # Stage2 uses only the fixed per-class subset on the GPU.
                self.trusted_data = load_window_data(map_location='cpu')
        self.condensed_model_trained = None
        self.sample_per_class = 5
        self.client_deliveries = []
        self._pure_cache_key = None
        self._pure_cache = None
        self._class_masks_key = None
        self._class_masks = None
        self.hook_handle = None
        self.extracted_features = None
        self.sta_mask = config['sta_mask']
        self.num_elite = int(RoCoFed_params['ratio_elite'] * common_params.n_participants)
        self.num_candidate = int(RoCoFed_params['ratio_candidate'] * common_params.n_participants)
        self.alpha = RoCoFed_params['alpha']
        self.beta = RoCoFed_params['beta']
        self.gamma = RoCoFed_params['gamma']

    def AT_SYN(self, net, client_condensed_data, round):
        current_S = torch.cat([S for S, y, clean_y in client_condensed_data], dim=0).to(self.device)
        current_y = torch.cat([y for S, y, clean_y in client_condensed_data], dim=0).to(self.device)
        y_clean = torch.cat([clean_y for S, y, clean_y in client_condensed_data], dim=0).to(self.device)
        self.sliding_window.append((current_S, current_y, y_clean))
        if len(self.sliding_window) > self.syn_delta:
            self.sliding_window.pop(0)
        S_bar = torch.cat([S for S, y, clean_y in self.sliding_window], dim=0).to(self.device)
        y_bar_polluted = torch.cat([y for S, y, clean_y in self.sliding_window], dim=0).to(self.device)
        y_bar_clean = torch.cat([clean_y for S, y, clean_y in self.sliding_window], dim=0).to(self.device)
        M = S_bar.shape[0]
        if common_params.Ablation_type == 'unrevise':
            polluted_data = (S_bar, y_bar_polluted)
            if round >= 5:
                save_unrevise_data(polluted_data, round)
            return
        pil_images = S_bar_to_pil_torchvision(S_bar)
        cluster_labels = clr.contrastiveLearning(pil_images, y_bar_polluted, round, real_labels=None, info='')
        y_bar = cluster_labels.argmax(dim=1).to(self.device)
        y_bar = self.majority_vote(y_bar)
        trusted_data = (S_bar, y_bar)
        if common_params.data_attack_method in ['Static_LabFlp', 'Dynamic_LabFlp']:
            eva_rectify_performance(y_bar.to(self.device), y_bar_clean.to(self.device), y_bar_polluted.to(self.device))
        if common_params.data_attack_method == 'FADP':
            # Simulation-only diagnostic: never used by rectification or training.
            changed = y_bar_polluted != y_bar_clean
            n_changed = int(changed.sum().item())
            restored = int(((y_bar == y_bar_clean) & changed).sum().item())
            logging.info('FADP rectification round=%s changed=%s restored=%s rate=%s',
                         round, n_changed, restored,
                         f'{restored / n_changed:.6f}' if n_changed else 'N/A')
        if round < self.syn_delta:
            condensed_model_trained = net
        else:
            condensed_model_trained = train_syn_model(net, trusted_data, round - self.syn_delta + 1)
        if common_params.reuse_global_model == False:
            save_model_and_data(condensed_model_trained, trusted_data, round)
        return condensed_model_trained.state_dict()

    def majority_vote(self, y_bar):
        ipc = RoCoFed_params['img_per_class']
        if len(y_bar) % ipc != 0:
            return y_bar
        num_samples = len(y_bar)
        num_classes = num_samples // ipc
        y_bar_reshaped = y_bar.reshape(num_classes, ipc)
        mode_labels = torch.mode(y_bar_reshaped, dim=1).values
        y_bar_mode = mode_labels.repeat_interleave(ipc)
        y_bar_mode = y_bar_mode[:num_samples]
        return y_bar_mode

    def _extract_pure_dataset(self):
        S_trusted, y_trusted = self.trusted_data
        cache_key = (id(S_trusted), S_trusted._version, id(y_trusted),
                     y_trusted._version, self.seed, self.sample_per_class,
                     str(self.device))
        if cache_key == self._pure_cache_key:
            return self._pure_cache
        g_cpu = torch.Generator()
        g_cpu.manual_seed(self.seed + 123)
        indices_to_keep = []
        unique_labels = torch.unique(y_trusted)
        for c in unique_labels:
            c_indices = (y_trusted == c).nonzero(as_tuple=True)[0]
            n_samples = min(len(c_indices), self.sample_per_class)
            perm = torch.randperm(len(c_indices), generator=g_cpu)[:n_samples]
            indices_to_keep.append(c_indices[perm])
        final_indices = torch.cat(indices_to_keep)
        self._pure_cache = (S_trusted[final_indices].to(self.device),
                            y_trusted[final_indices].to(self.device))
        self._pure_cache_key = cache_key
        return self._pure_cache

    def _get_class_masks(self, y_pure):
        cache_key = (id(y_pure), y_pure._version, str(y_pure.device))
        if cache_key != self._class_masks_key:
            y_pure_cpu = y_pure.cpu()
            # Preserve class order, sample order and each original mean reduction.
            self._class_masks = [(label.item(), y_pure_cpu == label)
                                 for label in torch.unique(y_pure_cpu)]
            self._class_masks_key = cache_key
        return self._class_masks

    def _hook_fn(self, module, input, output):
        self.extracted_features = input[0]

    def _get_inference_metrics(self, model, S, y):
        model.eval()
        criterion = nn.CrossEntropyLoss(reduction='none')
        target_layer = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                target_layer = module
        if target_layer is None:
            target_layer = list(model.modules())[-1]
        handle = target_layer.register_forward_hook(self._hook_fn)
        with torch.no_grad():
            outputs = model(S)
            loss_vec = criterion(outputs, y)
            probs = F.softmax(outputs, dim=1)
            features = self.extracted_features
        handle.remove()
        self.extracted_features = None
        return (loss_vec, features, probs)

    @torch.no_grad()
    def _apply_update_tensor_to_model(self, model, update_tensor, base_state_dict=None):
        ptr = 0
        model_state = model.state_dict()
        for key, tensor in model_state.items():
            numel = tensor.numel()
            update_slice = update_tensor[ptr:ptr + numel].view(tensor.shape)
            if key in model_state:
                if tensor.is_floating_point():
                    model_state[key].add_(update_slice.to(self.device))
                else:
                    model_state[key].add_(update_slice.to(self.device).type_as(tensor))
                if 'running_var' in key:
                    model_state[key].clamp_(min=0)
            ptr += numel
        # state_dict tensors share parameter/buffer storage; the updates above
        # already changed this private work model. No self-copy is necessary.

    def _phase0_prepare(self, updates, global_model):
        S_pure, y_pure = self._extract_pure_dataset()
        S_pure = S_pure.to(self.device)
        y_pure = y_pure.to(self.device)
        logging.info(f'Pure Dataset constructed: {S_pure.shape}')
        temp_net = copy.deepcopy(global_model)
        temp_net.to(self.device)
        # The old reference backward fed only t2, which is not used by the
        # final t1/t3/t4 score. Do not train or accumulate gradients here.
        self.client_deliveries = []
        global_weights = global_model.state_dict()
        logging.info('Processing client updates...')
        for i, update_tensor in enumerate(updates):
            temp_net.load_state_dict(global_weights)
            self._apply_update_tensor_to_model(temp_net, update_tensor)
            loss_vec, feats, probs = self._get_inference_metrics(temp_net, S_pure, y_pure)
            delivery = Client_Delivery(i, update_tensor, loss_vec, feats, probs)
            self.client_deliveries.append(delivery)
        return (S_pure, y_pure, temp_net)

    def _phase1_prepare_temp_model(self, updates, global_model, S_pure, y_pure, temp_net=None):
        sorted_deliveries = sorted(self.client_deliveries, key=lambda x: x.avg_loss)
        n_clients = len(sorted_deliveries)
        top_k = self.num_elite
        if top_k < 1:
            top_k = 1
        elite_clients = sorted_deliveries[:top_k]
        elite_ids = [d.client_id for d in elite_clients]
        logging.info(f'Constructing Temp Model using Top {top_k}/{n_clients} clients. IDs: {elite_ids}')
        elite_norms = [d.update_norm for d in elite_clients]
        if len(elite_norms) > 0:
            clipping_threshold = max(elite_norms)
        else:
            clipping_threshold = 1000000000.0
            raise ValueError('Error')
        logging.info(f'Update Clipping Threshold (Max Elite Norm): {clipping_threshold:.4f}')
        elite_updates_stack = torch.stack([updates[cid] for cid in elite_ids])
        avg_update_tensor = elite_updates_stack.mean(dim=0)
        if temp_net is None:
            temp_net = copy.deepcopy(global_model).to(self.device)
        else:
            # Reuse the client-evaluation model, resetting every parameter and
            # BatchNorm buffer before applying the unchanged elite mean.
            temp_net.load_state_dict(global_model.state_dict())
        self._apply_update_tensor_to_model(temp_net, avg_update_tensor)
        _, temp_feats, temp_probs = self._get_inference_metrics(temp_net, S_pure, y_pure)
        return (temp_feats.detach().cpu(), temp_probs.detach().cpu(), clipping_threshold)

    def _phase2_calculate_raw_metrics(self, temp_feats, temp_probs, y_pure):
        class_masks = self._get_class_masks(y_pure)
        temp_centroids = {}
        for label, mask in class_masks:
            if mask.sum() > 0:
                temp_centroids[label] = temp_feats[mask].mean(dim=0)
            else:
                temp_centroids[label] = torch.zeros(temp_feats.shape[1])
        for i, delivery in enumerate(self.client_deliveries):
            class_dists = []
            for l_item, mask in class_masks:
                if mask.sum() > 0:
                    client_centroid = delivery.feature_distribution[mask].mean(dim=0)
                    target_centroid = temp_centroids[l_item]
                    d_c = torch.norm(client_centroid - target_centroid).item()
                    class_dists.append(d_c)
            if len(class_dists) > 0:
                final_feat_dist = sum(class_dists) / len(class_dists)
            else:
                final_feat_dist = 1000000000.0
            delivery.raw_metrics['feature_dist'] = final_feat_dist
            kl = F.kl_div((delivery.prediction_distribution + 1e-08).log(), temp_probs, reduction='batchmean').item()
            delivery.raw_metrics['behavior_div'] = kl

    def _phase3_score_and_aggregate(self, updates, clipping_threshold):
        losses = np.array([d.raw_metrics['loss'] for d in self.client_deliveries])
        feature_dists = np.array([d.raw_metrics['feature_dist'] for d in self.client_deliveries])
        behavior_divs = np.array([d.raw_metrics['behavior_div'] for d in self.client_deliveries])
        logging.info('=' * 115)
        logging.info('RAW METRICS (Before Normalization):')
        logging.info(f"{'Client':<6} {'Loss':<12} {'FeatDist':<12} {'KL_Div':<12}")
        for i in range(min(50, len(self.client_deliveries))):
            logging.info(f'{i:<6} {losses[i]:<12.4f} {feature_dists[i]:<12.4f} {behavior_divs[i]:<12.4f}')
        logging.info('=' * 115)
        try:
            losses_clamped = np.clip(losses, -100, 100)
            sigma_inv = 1.0 / (1.0 + np.exp(losses_clamped))
            exp_s1 = np.exp(sigma_inv)
            t1 = exp_s1 / (np.sum(exp_s1) + 1e-09)
        except Exception as e:
            logging.error(f'Error in T1 calculation: {e}')
            t1 = np.ones_like(losses) / len(losses)
        try:
            scaled_dist = -self.alpha * feature_dists
            scaled_dist_stable = scaled_dist - np.max(scaled_dist)
            exp_s3 = np.exp(scaled_dist_stable)
            t3 = exp_s3 / (np.sum(exp_s3) + 1e-09)
        except Exception as e:
            logging.error(f'Error in T3 calculation: {e}')
            t3 = np.ones_like(feature_dists) / len(feature_dists)
        try:
            scaled_kl = -self.beta * behavior_divs
            scaled_kl_stable = scaled_kl - np.max(scaled_kl)
            exp_s4 = np.exp(scaled_kl_stable)
            t4 = exp_s4 / (np.sum(exp_s4) + 1e-09)
        except Exception as e:
            logging.error(f'Error in T4 calculation: {e}')
            t4 = np.ones_like(behavior_divs) / len(behavior_divs)
        t_sum = (RoCoFed_params['weight1'] * t1 + RoCoFed_params['weight2'] * t3 + RoCoFed_params['weight3'] * t4) / (RoCoFed_params['weight1'] + RoCoFed_params['weight2'] + RoCoFed_params['weight3'])
        final_weights = t_sum / (np.sum(t_sum) + 1e-09)
        for i in range(len(self.client_deliveries)):
            self.client_deliveries[i].trust_score = final_weights[i]
        logging.info('-' * 125)
        logging.info('NORMALIZED SCORES (Contribution Weights):')
        logging.info(f"{'Client':<6} {'Loss':<10} {'Feat':<10} {'KL':<10} | {'FINAL':<10}")
        for i in range(min(50, len(final_weights))):
            logging.info(f'{i:<6} {t1[i]:<10.4f} {t3[i]:<10.4f} {t4[i]:<10.4f} | {final_weights[i]:<10.4f}')
        logging.info('-' * 125)
        aggregated_update = torch.zeros_like(updates[0]).float().to(self.device)
        top_k = min(self.num_candidate, len(final_weights))
        top_indices = torch.topk(torch.tensor(final_weights), top_k).indices.tolist()
        top_weights = [final_weights[idx] for idx in top_indices]
        total_weight = sum(top_weights)
        if total_weight > 0:
            normalized_weights = [w / total_weight for w in top_weights]
        else:
            normalized_weights = [1.0 / top_k] * top_k
        logging.info(f'Selected top {top_k} clients for aggregation. Total weight: {total_weight:.4f}')
        for idx, norm_weight in zip(top_indices, normalized_weights):
            client_id = self.client_deliveries[idx].client_id
            client_upd = updates[client_id].to(self.device)
            current_norm = self.client_deliveries[idx].update_norm
            if current_norm > clipping_threshold:
                scale = clipping_threshold / (current_norm + 1e-09)
                client_upd = client_upd * scale
            aggregated_update += client_upd * norm_weight
        logging.info(f'Aggregation finished with {top_k} clients.')
        return aggregated_update

    def _validate_acc(self, net):
        net.eval()
        correct = 0
        total = 0
        val_features, val_labels = self.trusted_data
        val_dataset = TensorDataset(val_features, val_labels)
        batch_size = min(32, len(val_features)) if len(val_features) > 0 else 1
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            print('Validation DataLoader:', len(val_loader.dataset), 'samples')
            for x, y in val_loader:
                x, y = (x.to(self.device), y.to(self.device))
                outputs = net(x)
                _, predicted = torch.max(outputs.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        acc = 100.0 * correct / total
        print('global model acc on self.trusted_data:', acc)

    def TE_AGG(self, updates, global_model, round):
        if torch.isnan(updates).any() or torch.isinf(updates).any():
            logging.error(f'!!! [CRITICAL] Round {round}: Input updates contain NaN/Inf!')
            raise ValueError(f'Round {round}: TE_AGG received NaN/Inf in updates!')
        logging.info('Starting TE_AGG Phase...')
        S_pure, y_pure, temp_net = self._phase0_prepare(updates, global_model)
        temp_feats, temp_probs, clipping_threshold = self._phase1_prepare_temp_model(updates, global_model, S_pure, y_pure, temp_net=temp_net)
        del temp_net
        self._phase2_calculate_raw_metrics(temp_feats, temp_probs, y_pure)
        aggregated_update = self._phase3_score_and_aggregate(updates, clipping_threshold)
        return aggregated_update
