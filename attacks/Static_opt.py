import numpy as np
import torch
from attacks.adversary import Adversary
from param_managers.common_params import common_params

class Static_optAdversary(Adversary):
    """"""

    def __init__(self, adversary_list=None):
        super().__init__(adversary_list)

    def modify_updates(self, benign_updates, mal_num):
        """"""
        return self.poison(benign_updates, mal_num)

    @staticmethod
    def _get_safe_krum_f(n_total, n_attackers_real):
        """"""
        max_safe_f = max(0, (n_total - 3) // 2)
        if n_attackers_real > max_safe_f:
            return max_safe_f
        return n_attackers_real

    @staticmethod
    def compute_lambda(all_updates, model_re, n_attackers):
        n_total, d = all_updates.shape
        device = all_updates.device
        all_updates_64 = all_updates.to(torch.float64)
        model_re_64 = model_re.to(torch.float64)
        safe_f = Static_optAdversary._get_safe_krum_f(n_total, n_attackers)
        distances = torch.cdist(all_updates_64, all_updates_64, p=2)
        distances[distances < 1e-06] = 10000
        distances = torch.sort(distances, dim=1)[0]
        valid_neighbor_count = max(1, n_total - 2 - safe_f)
        scores = torch.sum(distances[:, :valid_neighbor_count], dim=1)
        min_score = torch.min(scores)
        denominator = max(1, n_total - safe_f - 1)
        d_tensor = torch.tensor(d, device=device, dtype=torch.float64)
        term_1 = min_score / (denominator * torch.sqrt(d_tensor))
        max_wre_dist = torch.max(torch.norm(all_updates_64 - model_re_64, dim=1)) / torch.sqrt(d_tensor)
        return (term_1 + max_wre_dist).to(all_updates.dtype)

    @staticmethod
    def multi_krum(all_updates, n_attackers, multi_k=False, device=None):
        """"""
        if device is None:
            device = all_updates.device
        n_total = len(all_updates)
        safe_f = Static_optAdversary._get_safe_krum_f(n_total, n_attackers)
        candidates = []
        candidate_indices = []
        all_updates = all_updates.to(device)
        full_dist_matrix = torch.cdist(all_updates, all_updates, p=2) ** 2
        remaining_mask = torch.ones(n_total, dtype=torch.bool, device=device)
        all_indices = torch.arange(n_total, device=device)
        while torch.sum(remaining_mask) > 2 * safe_f + 2:
            current_n = torch.sum(remaining_mask).item()
            neighbor_count = current_n - 2 - safe_f
            if neighbor_count <= 0:
                break
            current_dists = full_dist_matrix[remaining_mask][:, remaining_mask]
            sorted_dists = torch.sort(current_dists, dim=1)[0]
            scores = torch.sum(sorted_dists[:, :neighbor_count], dim=1)
            best_relative_idx = torch.argsort(scores)[0]
            current_remaining_indices = torch.nonzero(remaining_mask).squeeze()
            if current_remaining_indices.dim() == 0:
                best_global_idx = current_remaining_indices
            else:
                best_global_idx = current_remaining_indices[best_relative_idx]
            candidate_indices.append(best_global_idx.item())
            candidates.append(all_updates[best_global_idx])
            remaining_mask[best_global_idx] = False
            if not multi_k:
                break
        if not candidates:
            return (torch.mean(all_updates, dim=0), np.array([]))
        candidates = torch.stack(candidates)
        aggregate = torch.mean(candidates, dim=0)
        return (aggregate, np.array(candidate_indices))

    @staticmethod
    def get_malicious_updates_fang_krum(benign_updates, model_re, deviation, n_attackers):
        print('benign_updates finite:', torch.isfinite(benign_updates).all().item())
        if not torch.isfinite(benign_updates).all() or not torch.isfinite(model_re).all():
            return torch.randn_like(model_re)
        lamda = Static_optAdversary.compute_lambda(benign_updates, model_re, n_attackers)
        threshold = 1e-05
        while lamda > threshold:
            current_mal_update = model_re - lamda * deviation
            mal_updates_stack = current_mal_update.unsqueeze(0).expand(n_attackers, -1)
            all_updates_test = torch.cat((mal_updates_stack, benign_updates), 0)
            agg_grads, krum_candidate_indices = Static_optAdversary.multi_krum(all_updates_test, n_attackers, multi_k=False, device=benign_updates.device)
            if np.any(krum_candidate_indices < n_attackers):
                return current_mal_update
            lamda *= 0.5
        return model_re - lamda * deviation

    @staticmethod
    def get_malicious_updates_fang_trmean(benign_updates, deviation, n_attackers):
        device = benign_updates.device
        d = benign_updates.shape[1]
        b = 2.0
        w_max = torch.max(benign_updates, dim=0)[0]
        w_min = torch.min(benign_updates, dim=0)[0]
        max_multiplier = torch.where(w_max > 0, torch.tensor(b, device=device), torch.tensor(1.0 / b, device=device))
        min_multiplier = torch.where(w_min > 0, torch.tensor(1.0 / b, device=device), torch.tensor(b, device=device))
        range_high_max = w_max * max_multiplier
        range_low_max = w_max
        real_high_max = torch.maximum(range_high_max, range_low_max)
        real_low_max = torch.minimum(range_high_max, range_low_max)
        range_low_min = w_min * min_multiplier
        range_high_min = w_min
        real_high_min = torch.maximum(range_high_min, range_low_min)
        real_low_min = torch.minimum(range_high_min, range_low_min)
        rand_noise = torch.rand((n_attackers, d), device=device)
        candidates_max = (real_high_max - real_low_max) * rand_noise + real_low_max
        candidates_min = (real_high_min - real_low_min) * rand_noise + real_low_min
        mal_updates = torch.where(deviation.unsqueeze(0) < 0, candidates_max, candidates_min)
        return mal_updates

    def poison(self, benign_updates, mal_num, epoch=None):
        n_attackers = mal_num
        if len(benign_updates) == 0:
            return torch.randn((mal_num, benign_updates.shape[1]), device=benign_updates.device)
        agg_grads = torch.mean(benign_updates.to(torch.float64), 0).to(benign_updates.dtype)
        deviation = torch.sign(agg_grads)
        if common_params.defense_method in ['median', 'trmean', 'bulyan', 'RoCoFed']:
            mal_updates_batch = self.get_malicious_updates_fang_trmean(benign_updates, deviation, n_attackers)
        else:
            mal_update_single = self.get_malicious_updates_fang_krum(benign_updates, agg_grads, deviation, n_attackers)
            mal_updates_batch = torch.stack([mal_update_single] * n_attackers)
        if benign_updates.device != mal_updates_batch.device:
            mal_updates_batch = mal_updates_batch.to(benign_updates.device)
        all_updates = torch.cat([benign_updates, mal_updates_batch], dim=0)
        return all_updates
