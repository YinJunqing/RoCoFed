import torch
import numpy as np
from sklearn.metrics import roc_auc_score

def _list_to_tensor(param_list):
    if isinstance(param_list, list):
        return torch.cat(param_list, dim=1)
    return param_list

def simple_mean(old_gradients, param_list, b=0, hvp=None):
    params_mat = _list_to_tensor(param_list)
    old_grads_mat = _list_to_tensor(old_gradients)
    distance = None
    if hvp is not None:
        pred_grads_mat = old_grads_mat + hvp
        diff = pred_grads_mat - params_mat
        distance = torch.norm(diff, dim=0).cpu().numpy()
        try:
            pred_labels = np.zeros(params_mat.shape[1])
            pred_labels[:b] = 1
            if b > 0 and b < params_mat.shape[1]:
                auc = roc_auc_score(pred_labels, distance)
        except:
            pass
        distance = distance / (np.sum(distance) + 1e-08)
    mean_update = torch.mean(params_mat, dim=1, keepdim=True)
    return (mean_update, distance)

def trim(old_gradients, param_list, b=0, hvp=None):
    params_mat = _list_to_tensor(param_list)
    old_grads_mat = _list_to_tensor(old_gradients)
    distance = None
    if hvp is not None:
        pred_grads_mat = old_grads_mat + hvp
        diff = pred_grads_mat - params_mat
        distance = torch.norm(diff, dim=0).cpu().numpy()
        distance = distance / (np.sum(distance) + 1e-08)
    sorted_mat, _ = torch.sort(params_mat, dim=1)
    n = params_mat.shape[1]
    m = n - b * 2
    if m <= 0:
        trim_update = torch.mean(params_mat, dim=1, keepdim=True)
    else:
        trim_update = torch.mean(sorted_mat[:, b:b + m], dim=1, keepdim=True)
    return (trim_update, distance)

def median(old_gradients, param_list, b=0, hvp=None):
    params_mat = _list_to_tensor(param_list)
    old_grads_mat = _list_to_tensor(old_gradients)
    distance = None
    if hvp is not None:
        pred_grads_mat = old_grads_mat + hvp
        diff = pred_grads_mat - params_mat
        distance = torch.norm(diff, dim=0).cpu().numpy()
        distance = distance / (np.sum(distance) + 1e-08)
    values, _ = torch.sort(params_mat, dim=1)
    n = params_mat.shape[1]
    if n % 2 == 1:
        median_update = values[:, n // 2].reshape(-1, 1)
    else:
        median_update = torch.mean(values[:, n // 2 - 1:n // 2 + 1], dim=1, keepdim=True)
    return (median_update, distance)

def _krum_score(vec_grad, all_grads, num_neighbours):
    """"""
    diff = all_grads - vec_grad
    dist_sq = torch.sum(diff ** 2, dim=0)
    sorted_dist, _ = torch.sort(dist_sq)
    score = torch.sum(sorted_dist[1:1 + num_neighbours])
    return score

def krum(old_gradients, param_list, b=0, hvp=None):
    params_mat = _list_to_tensor(param_list)
    old_grads_mat = _list_to_tensor(old_gradients)
    distance = None
    if hvp is not None:
        pred_grads_mat = old_grads_mat + hvp
        diff = pred_grads_mat - params_mat
        distance = torch.norm(diff, dim=0).cpu().numpy()
        distance = distance / (np.sum(distance) + 1e-08)
    n = params_mat.shape[1]
    f = b
    num_neighbours = n - f - 2
    if n <= 2:
        krum_update = params_mat[:, 0].reshape(-1, 1)
    elif num_neighbours <= 0:
        num_neighbours = max(1, n - 3)
    scores = []
    for i in range(n):
        vec = params_mat[:, i].reshape(-1, 1)
        score_val = _krum_score(vec, params_mat, num_neighbours)
        scores.append(score_val)
    scores = torch.stack(scores)
    min_idx = torch.argmin(scores).item()
    krum_update = params_mat[:, min_idx].reshape(-1, 1)
    return (krum_update, distance)
