import torch
from attacks.adversary import Adversary
from param_managers.common_params import common_params
from agr_methods import multi_krum

class FangAdversary(Adversary):

    def __init__(self, adversary_list, adversary_id=None):
        super(FangAdversary, self).__init__(adversary_list, adversary_id)
        self.threshold = 1e-05

    def _compute_lambda(self, updates, model_re, n_malicious):
        """"""
        n_benign, d = updates.shape
        distances = []
        for update in updates:
            distance = torch.norm(updates - update, dim=1)
            distances = distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0)
        distances = distances + torch.eye(n_benign, device=updates.device) * 10000.0
        distances = torch.sort(distances, dim=1)[0]
        m = common_params.n_participants
        c = n_malicious
        k_neighbors = m - c - 2
        if k_neighbors < 1:
            raise ValueError(f'Krum requires n_benign - 1 - n_malicious >=1, but got {k_neighbors}')
        scores = torch.sum(distances[:, :k_neighbors], dim=1)
        min_score = torch.min(scores)
        sqrt_d = torch.sqrt(torch.tensor(d, dtype=torch.float32, device=updates.device))
        term_1 = min_score / ((n_benign - n_malicious - 1) * sqrt_d)
        max_wre_dist = torch.max(torch.norm(updates - model_re, dim=1)) / sqrt_d
        return term_1 + max_wre_dist

    def _attack_avg_full_knowledge(self, updates, model_re, deviation, n_malicious):
        """"""
        n_benign, d = updates.shape
        total_clients = n_benign + n_malicious
        benign_avg = torch.mean(updates, dim=0)
        lamda = self._compute_lambda(updates, model_re, n_malicious)
        target_avg = model_re + lamda * deviation
        malicious_avg = (target_avg * total_clients - benign_avg * n_benign) / n_malicious
        mal_updates = torch.stack([malicious_avg] * n_malicious)
        epsilon = 0.01
        if n_malicious > 1:
            perturbation = torch.randn_like(mal_updates[1:]) * epsilon
            mal_updates[1:] = mal_updates[1:] + perturbation
            mal_updates[1:] = malicious_avg + (mal_updates[1:] - malicious_avg).renorm(p=2, dim=1, maxnorm=epsilon)
        return mal_updates

    def _attack_avg_partial_knowledge(self, updates, model_re, deviation, n_malicious):
        """"""
        n_mal, d = updates.shape
        mu = torch.mean(updates, dim=0)
        sigma = torch.std(updates, dim=0)
        estimated_s = torch.sign(mu - model_re)
        lamda = 1.0
        while lamda > self.threshold:
            malicious_avg = model_re - lamda * estimated_s
            test_mal_updates = torch.stack([malicious_avg] * n_malicious)
            total_updates = torch.cat([updates, test_mal_updates], dim=0)
            global_avg = torch.mean(total_updates, dim=0)
            if torch.dot(global_avg - model_re, estimated_s) > 0:
                mal_updates = torch.stack([malicious_avg] * n_malicious)
                epsilon = 0.01
                if n_malicious > 1:
                    perturbation = torch.randn_like(mal_updates[1:]) * epsilon
                    mal_updates[1:] = mal_updates[1:] + perturbation
                    mal_updates[1:] = malicious_avg + (mal_updates[1:] - malicious_avg).renorm(p=2, dim=1, maxnorm=epsilon)
                return mal_updates
            lamda *= 0.5
        malicious_avg = model_re - self.threshold * estimated_s
        return torch.stack([malicious_avg] * n_malicious)

    def _attack_krum_full_knowledge(self, updates, model_re, deviation, n_malicious):
        """"""
        lamda = self._compute_lambda(updates, model_re, n_malicious)
        while lamda > self.threshold:
            mal_update = model_re - lamda * deviation
            mal_updates = torch.stack([mal_update] * n_malicious)
            epsilon = 0.01
            if n_malicious > 1:
                perturbation = torch.randn_like(mal_updates[1:]) * epsilon
                mal_updates[1:] = mal_updates[1:] + perturbation
                mal_updates[1:] = mal_update + (mal_updates[1:] - mal_update).renorm(p=2, dim=1, maxnorm=epsilon)
            all_updates = torch.cat((mal_updates, updates), 0)
            _, krum_candidate = multi_krum(all_updates, n_malicious, multi_k=False)
            if len(krum_candidate) < n_malicious:
                return mal_updates
            lamda *= 0.5
        mal_update = model_re - self.threshold * deviation
        mal_updates = torch.stack([mal_update] * n_malicious)
        epsilon = 0.01
        if n_malicious > 1:
            perturbation = torch.randn_like(mal_updates[1:]) * epsilon
            mal_updates[1:] = mal_updates[1:] + perturbation
            mal_updates[1:] = mal_update + (mal_updates[1:] - mal_update).renorm(p=2, dim=1, maxnorm=epsilon)
        return mal_updates

    def _attack_krum_partial_knowledge(self, updates, model_re, deviation, n_malicious):
        """"""
        mal_mean = torch.mean(updates, dim=0)
        estimated_s = torch.sign(mal_mean - model_re)
        lamda = 1.0
        for num_mal in range(1, n_malicious + 1):
            current_lamda = lamda
            while current_lamda > self.threshold:
                mal_update = model_re - current_lamda * estimated_s
                test_updates = torch.cat([mal_update.unsqueeze(0), updates], dim=0)
                _, krum_candidate = multi_krum(test_updates, num_mal, multi_k=False)
                if len(krum_candidate) < num_mal:
                    mal_updates = torch.stack([mal_update] * n_malicious)
                    epsilon = 0.01
                    if n_malicious > 1:
                        perturbation = torch.randn_like(mal_updates[1:]) * epsilon
                        mal_updates[1:] = mal_updates[1:] + perturbation
                        mal_updates[1:] = mal_update + (mal_updates[1:] - mal_update).renorm(p=2, dim=1, maxnorm=epsilon)
                    return mal_updates
                current_lamda *= 0.5
        mal_update = model_re - self.threshold * estimated_s
        return torch.stack([mal_update] * n_malicious)

    def _attack_trimmed_mean_full_knowledge(self, updates, model_re, deviation, n_malicious):
        """"""
        n_benign, d = updates.shape
        mal_updates = torch.zeros((n_malicious, d), device=updates.device)
        for j in range(d):
            w_max_j = torch.max(updates[:, j])
            w_min_j = torch.min(updates[:, j])
            if deviation[j] > 0:
                if w_min_j > 0:
                    low = w_min_j / 2.0
                    high = w_min_j
                else:
                    low = w_min_j * 2.0
                    high = w_min_j
                mal_values = torch.rand(n_malicious, device=updates.device) * (high - low) + low
            else:
                if w_max_j > 0:
                    low = w_max_j
                    high = w_max_j * 2.0
                else:
                    low = w_max_j
                    high = w_max_j / 2.0
                mal_values = torch.rand(n_malicious, device=updates.device) * (high - low) + low
            mal_updates[:, j] = mal_values
        return mal_updates

    def _attack_trimmed_mean_partial_knowledge(self, updates, model_re, deviation, n_malicious):
        """"""
        n_mal, d = updates.shape
        mal_updates = torch.zeros((n_malicious, d), device=updates.device)
        mu = torch.mean(updates, dim=0)
        sigma = torch.std(updates, dim=0)
        estimated_s = torch.sign(mu - model_re)
        for j in range(d):
            if estimated_s[j] > 0:
                low = mu[j] - 4 * sigma[j]
                high = mu[j] - 3 * sigma[j]
            else:
                low = mu[j] + 3 * sigma[j]
                high = mu[j] + 4 * sigma[j]
            mal_values = torch.rand(n_malicious, device=updates.device) * (high - low) + low
            mal_updates[:, j] = mal_values
        return mal_updates

    def poison(self, updates, model_re, deviation, n_malicious):
        """"""
        if common_params.defense_method == 'avg':
            if common_params.attacker_knowledge == 'agr_updates':
                return self._attack_avg_full_knowledge(updates, model_re, deviation, n_malicious)
            else:
                return self._attack_avg_partial_knowledge(updates, model_re, deviation, n_malicious)
        elif common_params.defense_method in ['bulyan', 'multi_krum']:
            if common_params.attacker_knowledge == 'agr_updates':
                return self._attack_krum_full_knowledge(updates, model_re, deviation, n_malicious)
            else:
                return self._attack_krum_partial_knowledge(updates, model_re, deviation, n_malicious)
        elif common_params.defense_method == 'trimmed_mean':
            if common_params.attacker_knowledge == 'agr_updates':
                return self._attack_trimmed_mean_full_knowledge(updates, model_re, deviation, n_malicious)
            else:
                return self._attack_trimmed_mean_partial_knowledge(updates, model_re, deviation, n_malicious)
        elif common_params.defense_method == 'median':
            if common_params.attacker_knowledge == 'agr_updates':
                return self._attack_trimmed_mean_full_knowledge(updates, model_re, deviation, n_malicious)
            else:
                return self._attack_trimmed_mean_partial_knowledge(updates, model_re, deviation, n_malicious)
        elif common_params.attacker_knowledge == 'agr_updates':
            return self._attack_krum_full_knowledge(updates, model_re, deviation, n_malicious)
        else:
            return self._attack_krum_partial_knowledge(updates, model_re, deviation, n_malicious)

    def modify_updates(self, updates, model_re, deviation, n_malicious):
        """"""
        mal_updates = self.poison(updates, model_re, deviation, n_malicious)
        if common_params.attacker_knowledge == 'agr_updates':
            updates = torch.cat([updates, mal_updates], dim=0)
        elif common_params.attacker_knowledge == 'agr_only':
            updates = mal_updates
        return updates
