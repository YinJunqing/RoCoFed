import torch

def trimmed_mean(updates, n_attackers):
    if 2 * n_attackers >= len(updates):
        raise ValueError('Error')
    sorted_updates = torch.sort(updates, 0)[0]
    out = torch.mean(sorted_updates[n_attackers:-n_attackers], 0) if n_attackers else torch.mean(sorted_updates, 0)
    return out
