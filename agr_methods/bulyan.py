import torch

def bulyan(updates, n_attackers):
    nusers = updates.shape[0]
    if nusers < 4 * n_attackers + 3:
        raise ValueError('Bulyan requires n >= 4mal + 3')
    sq_norms = (updates ** 2).sum(dim=1)
    dot_product = torch.mm(updates, updates.t())
    all_distances = sq_norms.unsqueeze(1) + sq_norms.unsqueeze(0) - 2 * dot_product
    all_distances = torch.clamp(all_distances, min=0.0)
    selected_indices = []
    current_indices = torch.arange(nusers).to(updates.device)
    theta = nusers - 2 * n_attackers
    while len(selected_indices) < theta:
        current_n = len(current_indices)
        curr_dist = all_distances[current_indices][:, current_indices]
        sorted_dist, _ = torch.sort(curr_dist, dim=1)
        k = current_n - n_attackers - 2
        if k < 0:
            k = 0
        scores = torch.sum(sorted_dist[:, 1:k + 1], dim=1)
        best_rel_idx = torch.argmin(scores)
        best_global_idx = current_indices[best_rel_idx]
        selected_indices.append(best_global_idx)
        mask = torch.ones(current_n, dtype=torch.bool).to(updates.device)
        mask[best_rel_idx] = False
        current_indices = current_indices[mask]
    selected_updates = updates[torch.stack(selected_indices)]
    n_selected, d = selected_updates.shape
    param_med = torch.median(selected_updates, dim=0)[0]
    dist_to_med = torch.abs(selected_updates - param_med)
    sort_idx = torch.argsort(dist_to_med, dim=0)
    beta = n_selected - 2 * n_attackers
    sorted_params = torch.gather(selected_updates, 0, sort_idx)
    return torch.mean(sorted_params[:beta], dim=0)
