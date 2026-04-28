import torch
import logging
import numpy as np
from param_managers.common_params import common_params
from param_managers.client_params import client_params

class DP_BREM:

    def __init__(self, config=None):
        self.device = common_params.device
        self.beta = 0.5
        self.R0_grad = 200.0
        self.C0_grad = 30.0
        self.sigma = 0.0
        self.total_rounds = common_params.total_rounds
        self.base_lr = client_params.get('lr', 0.02)
        self.lr_decay = getattr(common_params, 'lr_decay', 1.0)
        self.warmup_rounds_threshold = int(common_params.total_rounds * getattr(common_params, 'warmup_rounds', 0))
        self.global_momentum = None
        self.client_momentums = {}
        print(f'[DP_BREM SETUP] Momentum=Server-side, Beta={self.beta}, Sigma={self.sigma}')
        print(f'[DP_BREM SETUP] Thresholds: Input_R={self.R0_grad}, Center_C={self.C0_grad}')

    def aggregate(self, updates, client_ids, current_round):
        num_updates = len(updates)
        if num_updates == 0:
            return None
        progress = min(current_round / self.total_rounds, 1.0)
        linear_decay = -0.7 * progress + 1.0
        current_R = self.R0_grad * linear_decay
        current_C = self.C0_grad * linear_decay
        if self.global_momentum is None:
            self.global_momentum = torch.zeros_like(updates[0]).to(self.device)
        stats = {'benign_force': [], 'mal_force': [], 'benign_raw': [], 'mal_raw': []}
        current_round_client_momentums = []
        for i in range(num_updates):
            cid = client_ids[i]
            is_malicious = i >= 25
            g_i = updates[i].to(self.device).clone().detach()
            if torch.isnan(g_i).any():
                g_i = torch.zeros_like(g_i)
            if is_malicious:
                stats['mal_raw'].append(torch.norm(g_i).item())
            else:
                stats['benign_raw'].append(torch.norm(g_i).item())
            g_norm = torch.norm(g_i)
            if current_R > 0 and g_norm > current_R:
                scale = current_R / (g_norm + 1e-06)
                g_i = g_i * scale
            if cid not in self.client_momentums:
                self.client_momentums[cid] = g_i
            else:
                self.client_momentums[cid] = (1 - self.beta) * g_i + self.beta * self.client_momentums[cid]
            current_round_client_momentums.append(self.client_momentums[cid])
        clipped_sum = torch.zeros_like(self.global_momentum)
        for idx, m_i in enumerate(current_round_client_momentums):
            is_malicious = idx >= 25
            diff = m_i - self.global_momentum
            diff_norm = torch.norm(diff)
            if current_C > 0 and diff_norm > current_C:
                scale = current_C / (diff_norm + 1e-06)
                clipped_diff = diff * scale
            else:
                clipped_diff = diff
            force = torch.norm(clipped_diff).item()
            if is_malicious:
                stats['mal_force'].append(force)
            else:
                stats['benign_force'].append(force)
            clipped_sum += clipped_diff
        if self.sigma > 0 and current_R > 0:
            noise_std = self.sigma * current_R
            noise = torch.normal(0, noise_std, size=clipped_sum.shape).to(self.device)
            clipped_sum += noise
        avg_update = clipped_sum / num_updates
        self.global_momentum += avg_update
        if current_round % 10 == 0:
            logging.info(f'========= [Round {current_round} Analysis (C={current_C:.1f})] =========')

            def avg(l):
                return np.mean(l) if l else 0.0
            b_raw = avg(stats['benign_raw'])
            m_raw = avg(stats['mal_raw'])
            b_force = avg(stats['benign_force'])
            m_force = avg(stats['mal_force'])
            logging.info(f'1. Input Norms (Raw):')
            logging.info(f'   Benign: {b_raw:.1f} | Malicious: {m_raw:.1f}')
            logging.info(f'2. Final Force (After C-Clip):')
            logging.info(f'   Benign: {b_force:.1f} | Malicious: {m_force:.1f}')
            if m_force > b_force:
                logging.info(f'   ❌ WARNING: Malicious force is still stronger! ({m_force:.1f} > {b_force:.1f})')
            elif m_force >= current_C - 0.1:
                logging.info(f'   ⚠️ Malicious clipped at bound. Benign force is {b_force:.1f}.')
            else:
                logging.info(f'   ✅ OK: Benign force dominates or equals malicious.')
        return self.global_momentum.clone()

    def reset(self):
        self.global_momentum = None
        self.client_momentums = {}
