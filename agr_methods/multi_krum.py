import torch

def multi_krum(updates, n_attackers, multi_k=False):
    """
    Args:
        updates: List of tensors or a stacked tensor of shape (n_workers, d).
        n_attackers: Number of Byzantine workers (f).
        multi_k: Boolean, if True select n - f candidates (Multi-Krum), else 1 (Krum).
    """
    if isinstance(updates, list):
        updates = torch.stack(updates)
    n_workers = updates.shape[0]
    f = n_attackers
    k = n_workers - f - 2
    if n_workers <= 2 * f + 2:
        raise ValueError('Error')
        k = max(1, n_workers - 2)
    dists = torch.cdist(updates, updates, p=2) ** 2
    sorted_dists, _ = torch.sort(dists, dim=1)
    scores = torch.sum(sorted_dists[:, 1:k + 1], dim=1)
    if multi_k:
        num_to_select = n_workers - f
    else:
        num_to_select = 1
    top_k_scores, top_k_indices = torch.topk(scores, k=num_to_select, largest=False)
    candidate_indices = top_k_indices.cpu().numpy()
    candidates = updates[top_k_indices]
    aggregate = torch.mean(candidates, dim=0)
    return (aggregate, candidate_indices)
