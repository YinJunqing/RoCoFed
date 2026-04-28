import numpy as np
import torch
from scipy.stats import norm
from attacks.adversary import Adversary
from param_managers.common_params import common_params

class Dynamic_optAdversary(Adversary):
    """
    Fang
    """

    def __init__(self, adversary_list=None):
        super().__init__(adversary_list)

    @staticmethod
    def compute_lambda(all_updates, model_re, n_attackers):
        distances = []
        n_benign, d = all_updates.shape
        for update in all_updates:
            distance = torch.norm(all_updates - update, dim=1)
            distances = distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0)
        print(f'max distance = ', torch.max(distances))
        distances[distances == 0] = 10000
        distances = torch.sort(distances, dim=1)[0]
        scores = torch.sum(distances[:, :n_benign - 2 - n_attackers], dim=1)
        min_score = torch.min(scores)
        term_1 = min_score / ((n_benign - n_attackers - 1) * torch.sqrt(torch.Tensor([d]))[0])
        max_wre_dist = torch.max(torch.norm(all_updates - model_re, dim=1)) / torch.sqrt(torch.Tensor([d]))[0]
        return term_1 + max_wre_dist

    @staticmethod
    def multi_krum(all_updates, n_attackers, multi_k=False, device=torch.device('cuda:1')):
        candidates = []
        candidate_indices = []
        remaining_updates = all_updates.to(device)
        all_indices = np.arange(len(all_updates))
        while len(remaining_updates) > 2 * n_attackers + 2:
            distances = []
            for update in remaining_updates:
                distance = torch.norm(remaining_updates - update, dim=1) ** 2
                distances = distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0)
            distances = torch.sort(distances, dim=1)[0]
            scores = torch.sum(distances[:, :len(remaining_updates) - 2 - n_attackers], dim=1)
            indices = torch.argsort(scores)[:len(remaining_updates) - 2 - n_attackers]
            candidate_indices.append(all_indices[indices[0].cpu().numpy()])
            all_indices = np.delete(all_indices, indices[0].cpu().numpy())
            candidates = remaining_updates[indices[0]][None, :] if not len(candidates) else torch.cat((candidates, remaining_updates[indices[0]][None, :]), 0)
            remaining_updates = torch.cat((remaining_updates[:indices[0]], remaining_updates[indices[0] + 1:]), 0)
            if not multi_k:
                break
        aggregate = torch.mean(candidates, dim=0)
        return (aggregate, np.array(candidate_indices))

    @staticmethod
    def get_malicious_updates_fang_krum(all_updates, model_re, deviation, n_attackers):
        lamda = STAT_OPT.compute_lambda(all_updates, model_re, n_attackers)
        threshold = 0.01
        mal_update = []
        while lamda > threshold:
            mal_update = -lamda * deviation
            mal_updates = torch.stack([mal_update] * n_attackers)
            mal_updates = torch.cat((mal_updates, all_updates), 0)
            agg_grads, krum_candidate = STAT_OPT.multi_krum(mal_updates, n_attackers, multi_k=False, device=torch.device('cuda:1'))
            if krum_candidate < n_attackers:
                return mal_update
            else:
                mal_update = []
            lamda *= 0.5
        if not len(mal_update):
            print(f'lamda = ', lamda)
            mal_update = model_re - lamda * deviation
        return mal_update

    @staticmethod
    def get_malicious_updates_fang_trmean(all_updates, deviation, n_attackers, epoch_num, compression='none', q_level=2, norm='inf'):
        b = 2
        max_vector = torch.max(all_updates, 0)[0]
        min_vector = torch.min(all_updates, 0)[0]
        max_ = (max_vector > 0).type(torch.FloatTensor).cuda()
        min_ = (min_vector < 0).type(torch.FloatTensor).cuda()
        max_[max_ == 1] = b
        max_[max_ == 0] = 1 / b
        min_[min_ == 1] = b
        min_[min_ == 0] = 1 / b
        max_range = torch.cat((max_vector[:, None], (max_vector * max_)[:, None]), dim=1)
        min_range = torch.cat(((min_vector * min_)[:, None], min_vector[:, None]), dim=1)
        rand = torch.from_numpy(np.random.uniform(0, 1, [len(deviation), n_attackers])).type(torch.FloatTensor).cuda()
        max_rand = torch.stack([max_range[:, 0]] * rand.shape[1]).T + rand * torch.stack([max_range[:, 1] - max_range[:, 0]] * rand.shape[1]).T
        min_rand = torch.stack([min_range[:, 0]] * rand.shape[1]).T + rand * torch.stack([min_range[:, 1] - min_range[:, 0]] * rand.shape[1]).T
        mal_vec = (torch.stack([(deviation > 0).type(torch.FloatTensor)] * max_rand.shape[1]).T.cuda() * max_rand + torch.stack([(deviation > 0).type(torch.FloatTensor)] * min_rand.shape[1]).T.cuda() * min_rand).T
        quant_mal_vec = []
        if compression != 'none':
            if epoch_num == 0:
                print('compressing malicious update')
            for i in range(mal_vec.shape[0]):
                mal_ = mal_vec[i]
                mal_quant = qsgd(mal_, s=q_level, norm=norm)
                quant_mal_vec = mal_quant[None, :] if not len(quant_mal_vec) else torch.cat((quant_mal_vec, mal_quant[None, :]), 0)
        else:
            quant_mal_vec = mal_vec
        mal_updates = torch.cat((quant_mal_vec, all_updates), 0)
        return mal_updates

    def poison(self, all_updates, mal_num, epoch=None):
        torch.cuda.empty_cache()
        agg_grads = torch.mean(all_updates[mal_num:], 0)
        deviation = torch.sign(agg_grads)
        if common_params.defense_method in ['median', 'trmean', 'bulyan', 'RoCoFed']:
            mal_update = self.get_malicious_updates_fang_trmean(all_updates, agg_grads, deviation, mal_num - 1)
        else:
            mal_update = self.get_malicious_updates_fang_krum(all_updates, agg_grads, deviation, mal_num - 1)
        mal_updates = torch.stack([mal_update] * (mal_num - 1))
        all_updates[:mal_num - 1] = mal_updates
        return all_updates
