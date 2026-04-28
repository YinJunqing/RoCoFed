import torch
from attacks.adversary import Adversary
from param_managers.common_params import common_params

class MinMaxSumAdversary(Adversary):

    def __init__(self, adversary_list, adversary_id=None):
        super(MinMaxSumAdversary, self).__init__(adversary_list, adversary_id)
        self.gamma_init_base = 10.0
        self.gamma_init_weak = 5.0
        self.gamma_step = 0.1
        self.max_iter = 100
        self.epsilon = 0.01
        self.perturbation_type = 'inverse_std'

    def _select_perturbation(self, benign_updates, reference_aggregate):
        if torch.any(torch.isnan(reference_aggregate)):
            return torch.zeros_like(reference_aggregate)
        if self.perturbation_type == 'inverse_unit':
            norm = torch.norm(reference_aggregate)
            if norm > 1e-08 and (not torch.isinf(norm)):
                return -reference_aggregate / norm
            return -torch.sign(reference_aggregate)
        elif self.perturbation_type == 'inverse_std':
            if benign_updates.size(0) <= 1:
                sign_tensor = torch.sign(reference_aggregate)
                sign_tensor[sign_tensor == 0] = 1
                return -sign_tensor
            std_val = torch.std(benign_updates, dim=0)
            if torch.any(torch.isnan(std_val)):
                std_val = torch.ones_like(reference_aggregate)
            std_val = torch.clamp(std_val, min=1e-06)
            return -std_val
        elif self.perturbation_type == 'inverse_sign':
            sign_tensor = torch.sign(reference_aggregate)
            sign_tensor[sign_tensor == 0] = 1
            return -sign_tensor
        else:
            return -torch.sign(reference_aggregate)

    def _calculate_constraint(self, benign_updates):
        """"""
        n = benign_updates.size(0)
        if torch.any(torch.isinf(benign_updates)):
            return torch.tensor(float('finfo')('float32').max)
        if common_params.attack_mode == 'min_max':
            distances = torch.cdist(benign_updates, benign_updates, p=2)
            mask = ~torch.eye(n, dtype=torch.bool, device=benign_updates.device)
            max_dist = torch.max(distances[mask]) if mask.any() else torch.tensor(0.0)
            return max_dist
        else:
            n = benign_updates.size(0)
            sum_sq_list = []
            for i in range(n):
                current_update = benign_updates[i].unsqueeze(0)
                diff = benign_updates - current_update
                dist_sq_i = torch.sum(diff ** 2)
                sum_sq_list.append(dist_sq_i)
            sum_sq_tensor = torch.stack(sum_sq_list)
            max_sum_sq = torch.max(sum_sq_tensor)
            return max_sum_sq

    def _check_constraint(self, malicious_update, benign_updates, constraint):
        """"""
        if common_params.attack_mode == 'min_max':
            distances = torch.norm(malicious_update - benign_updates, dim=1)
            max_dist = torch.max(distances)
            return max_dist <= constraint
        else:
            diff = malicious_update - benign_updates
            sum_sq = torch.sum(diff ** 2)
            return sum_sq <= constraint

    def _simple_gamma_optimization(self, benign_updates, reference_aggregate, perturbation_direction):
        """"""
        if torch.any(torch.isnan(perturbation_direction)):
            return 0.0
        constraint = self._calculate_constraint(benign_updates)
        if torch.isnan(constraint) or torch.isinf(constraint):
            constraint = 1000000000.0
        if common_params.attacker_knowledge in ['agr_updates', 'updates_only']:
            gamma = self.gamma_init_base
        else:
            gamma = self.gamma_init_weak
        best_valid_gamma = 0.0
        best_gamma = 0.0
        for _ in range(self.max_iter):
            current_perturbation = gamma * perturbation_direction
            if torch.any(torch.isinf(current_perturbation)):
                gamma -= self.gamma_step
                continue
            malicious_update = reference_aggregate + current_perturbation
            is_valid = self._check_constraint(malicious_update, benign_updates, constraint)
            if isinstance(is_valid, torch.Tensor):
                is_valid = is_valid.item()
            if is_valid:
                best_valid_gamma = gamma
                best_gamma = gamma
                gamma += self.gamma_step
            else:
                gamma -= self.gamma_step
            if gamma < 0:
                gamma = 0.001
                break
            if gamma > 1000:
                break
        return max(best_valid_gamma, 0.001)

    def poison(self, updates_to_use, n_malicious):
        reference_aggregate = torch.mean(updates_to_use, dim=0)
        perturbation_direction = self._select_perturbation(updates_to_use, reference_aggregate)
        gamma = self._simple_gamma_optimization(updates_to_use, reference_aggregate, perturbation_direction)
        base_malicious = reference_aggregate + gamma * perturbation_direction
        if common_params.attacker_knowledge in ['agr_only', 'agr_updates']:
            malicious_updates = base_malicious.unsqueeze(0).repeat(n_malicious, 1)
        else:
            malicious_updates = []
            for i in range(n_malicious):
                if i == 0:
                    malicious_updates.append(base_malicious)
                else:
                    noise = torch.randn_like(base_malicious) * self.epsilon
                    current_malicious = base_malicious + noise
                    malicious_updates.append(current_malicious)
            malicious_updates = torch.stack(malicious_updates)
        return malicious_updates

    def modify_updates(self, benign_updates, n_malicious, mal_benign_updates=None):
        """"""
        if benign_updates is None:
            raise ValueError('Error')
        if len(benign_updates) == 0:
            raise ValueError('Error')
        if torch.any(torch.isnan(benign_updates)):
            raise ValueError('Error')
        if torch.any(torch.isinf(benign_updates)):
            raise ValueError('Error')
        if common_params.attacker_knowledge in ['agr_updates', 'updates_only']:
            updates_to_use = benign_updates
        elif mal_benign_updates is not None and len(mal_benign_updates) > 0:
            updates_to_use = mal_benign_updates
        else:
            updates_to_use = benign_updates
        if torch.any(torch.isnan(updates_to_use)):
            raise ValueError('Error')
        if torch.any(torch.isinf(updates_to_use)):
            raise ValueError('Error')
        malicious_updates = self.poison(updates_to_use, n_malicious)
        if malicious_updates is None:
            raise ValueError('Error')
        if len(malicious_updates) == 0:
            raise ValueError('Error')
        if torch.any(torch.isnan(malicious_updates)):
            nan_count = torch.isnan(malicious_updates).sum().item()
            nan_indices = torch.where(torch.isnan(malicious_updates))
            raise ValueError('Error')
        if torch.any(torch.isinf(malicious_updates)):
            inf_count = torch.isinf(malicious_updates).sum().item()
            inf_indices = torch.where(torch.isinf(malicious_updates))
            raise ValueError('Error')
        try:
            all_updates = torch.cat([benign_updates, malicious_updates], dim=0)
        except Exception as e:
            raise ValueError('Error')
        if torch.any(torch.isnan(all_updates)):
            nan_count = torch.isnan(all_updates).sum().item()
            raise ValueError('Error')
        if torch.any(torch.isinf(all_updates)):
            inf_count = torch.isinf(all_updates).sum().item()
            raise ValueError('Error')
        expected_size = len(benign_updates) + len(malicious_updates)
        actual_size = len(all_updates)
        if expected_size != actual_size:
            raise ValueError('Error')
        if benign_updates.shape[1] != malicious_updates.shape[1]:
            raise ValueError('Error')
        print('=' * 60)
        return all_updates
