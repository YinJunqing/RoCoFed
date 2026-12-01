import torch
import math
import logging
from attacks.adversary import Adversary
from param_managers.common_params import common_params
from scipy.stats import norm

class LIEAdversary(Adversary):

    def __init__(self, adversary_list, adversary_id=None):
        super().__init__(adversary_list, adversary_id)

    def poison(self, updates):
        if torch.isnan(updates).any() or torch.isinf(updates).any():
            return torch.zeros_like(updates[0])
        avg = torch.mean(updates, dim=0)
        std = torch.std(updates, dim=0)
        n = common_params.n_participants
        m = int(common_params.n_participants * common_params.mal_ratio)
        s = math.floor(n / 2 + 1) - m
        s = max(1, s)
        target_prob = (n - m - s) / (n - m)
        target_prob = max(1e-06, min(1 - 1e-06, target_prob))
        z_max = norm.ppf(target_prob)
        malicious_update = avg - z_max * std
        if torch.isnan(malicious_update).any() or torch.isinf(malicious_update).any():
            safe_fallback = torch.randn_like(avg) * std.mean().item() * 0.1
            if torch.isnan(safe_fallback).any():
                safe_fallback = torch.zeros_like(avg)
            return safe_fallback
        return malicious_update

    def modify_updates(self, updates, n_malicious):
        if n_malicious <= 0:
            logging.warning(
                'LIE attack skipped because the current round has no malicious clients.'
            )
            return updates
        mal_update = self.poison(updates)
        mall_updates = torch.stack([mal_update] * n_malicious, dim=0)
        benign_mean = torch.mean(updates, dim=0)
        malicious_mean = torch.mean(mall_updates, dim=0)
        cos_sim = torch.nn.functional.cosine_similarity(benign_mean.unsqueeze(0), malicious_mean.unsqueeze(0)).item()
        logging.info(f'LIE Attack - Benign vs Malicious cosine similarity: {cos_sim:.6f}')
        updates = torch.cat([updates, mall_updates], dim=0)
        return updates
