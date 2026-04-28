import torch
from attacks.adversary import Adversary
from param_managers.common_params import common_params
from agr_methods import multi_krum

class FangAdversary(Adversary):

    def __init__(self, adversary_list, adversary_id=None):
        super(FangAdversary, self).__init__(adversary_list, adversary_id)
        self.threshold = 1e-05

    def _compute_lambda(self, updates, model_re, n_malicious):
        distances = []
        n_benign, d = updates.shape
        for update in updates:
            distance = torch.norm(updates - update, dim=1)
            distances = distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0)
        distances = distances + torch.eye(n_benign) * 10000.0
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

    def poison(self, updates, model_re, deviation, n_malicious):
        mal_update = None
        if common_params.attacker_knowledge == 'agr_only':
            mal_mean = torch.mean(updates, dim=0)
            deviation = torch.sign(mal_mean - model_re)
            model_std = torch.std(updates, 0)
            max_vector_low = model_re + 3 * model_std
            max_vector_hig = model_re + 4 * model_std
            min_vector_low = model_re - 4 * model_std
            min_vector_hig = model_re - 3 * model_std
            max_range = torch.cat((max_vector_low[:, None], max_vector_hig[:, None]), dim=1)
            min_range = torch.cat((min_vector_low[:, None], min_vector_hig[:, None]), dim=1)
            rand = torch.rand([len(deviation), n_malicious], dtype=torch.float32, device=common_params.device)
            deviation_pos = (deviation > 0).type(torch.FloatTensor).to(common_params.device)
            deviation_neg = 1 - deviation_pos
            max_rand = torch.stack([max_range[:, 0]] * rand.shape[1]).T + rand * torch.stack([max_range[:, 1] - max_range[:, 0]] * rand.shape[1]).T
            min_rand = torch.stack([min_range[:, 0]] * rand.shape[1]).T + rand * torch.stack([min_range[:, 1] - min_range[:, 0]] * rand.shape[1]).T
            mal_vec = (torch.stack([deviation_neg] * max_rand.shape[1]).T * max_rand + torch.stack([deviation_pos] * min_rand.shape[1]).T * min_rand).T
            return mal_vec
        if common_params.defense_method in ['bulyan', 'multi_krum']:
            lamda = self._compute_lambda(updates, model_re, n_malicious)
            mal_updates = None
            while lamda > self.lamda_threshold:
                mal_update = model_re - lamda * deviation
                mal_updates = torch.stack([mal_update] * n_malicious)
                epsilon = 0.01
                if n_malicious > 1:
                    perturbation = torch.randn_like(mal_updates[1:]) * epsilon
                    mal_updates[1:] = mal_updates[1:] + perturbation
                    mal_updates[1:] = mal_update + (mal_updates[1:] - mal_update).renorm(p=2, dim=1, maxnorm=epsilon)
                mal_updates = torch.cat((mal_updates, updates), 0)
                _, krum_candidate = multi_krum(mal_updates, n_malicious, multi_k=False)
                if len(krum_candidate) < n_malicious:
                    return mal_update
                lamda *= 0.5
            print(f'FANG ATTACK: the size of known updates: {updates.shape}, lamda: {lamda}, threshold: {threshold}')
            return mal_updates
        if common_params.defense_method == 'trimmed_mean':
            b = 2
            max_vector = torch.max(updates, 0)[0]
            min_vector = torch.min(updates, 0)[0]
            max_ = (max_vector > 0).type(torch.FloatTensor).to(common_params.device)
            min_ = (min_vector < 0).type(torch.FloatTensor).to(common_params.device)
            max_[max_ == 1] = b
            max_[max_ == 0] = 1 / b
            min_[min_ == 1] = b
            min_[min_ == 0] = 1 / b
            max_range = torch.cat((max_vector[:, None], (max_vector * max_)[:, None]), dim=1)
            min_range = torch.cat(((min_vector * min_)[:, None], min_vector[:, None]), dim=1)
            rand = torch.rand([len(deviation), n_malicious], dtype=torch.float32, device=common_params.device)
            deviation_pos = (deviation > 0).type(torch.FloatTensor).to(common_params.device)
            deviation_neg = 1 - deviation_pos
            max_rand = torch.stack([max_range[:, 0]] * rand.shape[1]).T + rand * torch.stack([max_range[:, 1] - max_range[:, 0]] * rand.shape[1]).T
            min_rand = torch.stack([min_range[:, 0]] * rand.shape[1]).T + rand * torch.stack([min_range[:, 1] - min_range[:, 0]] * rand.shape[1]).T
            mal_vec = (torch.stack([deviation_neg] * max_rand.shape[1]).T * max_rand + torch.stack([deviation_pos] * min_rand.shape[1]).T * min_rand).T
            return mal_vec
        else:
            raise ValueError(f'FANG ATTACK against Unknown Defense Method: {common_params.defense_method} !')

    def modify_updates(self, updates, model_re, deviation, n_malicious):
        mal_updates = self.poison(updates, model_re, deviation, n_malicious)
        if common_params.attacker_knowledge == 'agr_updates':
            updates = torch.cat([updates, mal_updates], dim=0)
        elif common_params.attacker_knowledge == 'agr_only':
            updates = mal_updates
        return updates
