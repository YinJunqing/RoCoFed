import torch
import numpy as np
from param_managers.data_related_params import dataset_related_params

def generate_init_mask(global_model):
    mask = {}
    for key in global_model.keys():
        if len(global_model[key].size()) == 4 or len(global_model[key].size()) == 2:
            mask[key] = torch.ones_like(global_model[key], dtype=torch.float32, requires_grad=False)
            if torch.cuda.is_available():
                mask[key] = mask[key].cuda()
    return mask

def update_mask(model, mask, sparsity):
    if sparsity == 0.0:
        for key in model.keys():
            if key not in mask:
                continue
            else:
                mask[key] = torch.ones_like(mask[key]).float()
        return mask
    weight_abs = []
    for key in model.keys():
        if key not in mask:
            continue
        else:
            weight_abs.append(torch.abs(model[key]))
    all_scores = torch.cat([torch.flatten(x) for x in weight_abs])
    num_params_to_keep = int(len(all_scores) * (1 - sparsity))
    threshold, _ = torch.topk(all_scores, num_params_to_keep, sorted=True)
    acceptable_score = threshold[-1]
    for key in model.keys():
        if key not in mask:
            continue
        else:
            mask[key] = (torch.abs(model[key]) > acceptable_score).float()
    return mask

def apply_mask(model, mask):
    for key in model.keys():
        if key in mask:
            model[key].data = model[key].data * mask[key]
    return model

def parameters_dict_to_vector_flt(net_dict) -> torch.Tensor:
    vec = []
    for key, param in net_dict.items():
        vec.append(param.view(-1))
    return torch.cat(vec)

def vector_to_net_dict(vec: torch.Tensor, net_dict) -> dict:
    import copy
    new_net_dict = copy.deepcopy(net_dict)
    pointer = 0
    for param in new_net_dict.values():
        num_param = param.numel()
        param.data = vec[pointer:pointer + num_param].view_as(param).data
        pointer += num_param
    return new_net_dict

class LasaArgs:

    def __init__(self, n_users):
        self.dim = 0
        self.com_p = 0.0
        self.num_selected_users = n_users
        self.sparsity = 0.3
        self.lambda_s = 1.0
        if dataset_related_params.dataset in ['cifar10', 'cifar100']:
            self.lambda_n = 1.0
        else:
            self.lambda_n = 2.0
        print(f'[LASA Config] Dataset: {dataset_related_params.dataset} | Sparsity: {self.sparsity} | Lambda_n: {self.lambda_n} | Lambda_s: {self.lambda_s}')

def lasa(local_updates, global_model, args=None):
    if args is None:
        args = LasaArgs(len(local_updates))
    clean_updates = []
    for i in range(len(local_updates)):
        vector = parameters_dict_to_vector_flt(local_updates[i])
        if vector.isnan().any() or vector.isinf().any():
            continue
        clean_updates.append(local_updates[i])
    if len(clean_updates) == 0:
        return global_model
    local_updates = clean_updates
    flat_local_updates = []
    for i in range(len(local_updates)):
        vector = parameters_dict_to_vector_flt(local_updates[i])
        flat_local_updates.append(vector)
    flat_all_grads = torch.stack(flat_local_updates, dim=0)
    grad_norm = torch.norm(flat_all_grads, dim=1).reshape((-1, 1))
    norm_clip = grad_norm.median(dim=0)[0].item()
    eps = 1e-08
    grad_norm_clipped = torch.clamp(grad_norm, 0, norm_clip, out=None)
    grads_clip = flat_all_grads / (grad_norm + eps) * grad_norm_clipped
    del grad_norm, norm_clip, grad_norm_clipped, flat_all_grads
    for i in range(len(local_updates)):
        local_updates[i] = vector_to_net_dict(grads_clip[i], local_updates[i])
    for i in range(len(local_updates)):
        global_mask = generate_init_mask(local_updates[i])
        global_mask = update_mask(local_updates[i], global_mask, args.sparsity)
        local_updates[i] = apply_mask(local_updates[i], global_mask)
    key_mean_weight = {}
    keys = list(local_updates[0].keys())
    for key in keys:
        if 'num_batches_tracked' in key:
            continue
        key_flat_para = []
        all_set = set([i for i in range(len(local_updates))])
        for param in local_updates:
            flat_param = param[key].flatten()
            key_flat_para.append(flat_param)
        grads = torch.stack(key_flat_para, dim=0)
        grad_l2norm = torch.norm(grads.float(), dim=1).cpu().numpy()
        norm_med = np.median(grad_l2norm)
        norm_std = np.std(grad_l2norm)
        eps = 1e-08
        for i in range(len(grad_l2norm)):
            grad_l2norm[i] = np.abs((grad_l2norm[i] - norm_med) / (norm_std + eps))
        benign_idx1 = all_set.copy()
        benign_idx1 = benign_idx1.intersection(set(np.where(grad_l2norm < args.lambda_n)[0].tolist()))
        layer_sign = []
        for i in range(len(local_updates)):
            sign_val = torch.sign(local_updates[i][key])
            sum_sign = torch.sum(sign_val)
            sum_abs_sign = torch.sum(torch.abs(sign_val))
            if sum_abs_sign.item() == 0:
                pdp_score = 0.5
            else:
                pdp_score = 0.5 * (1 + sum_sign / sum_abs_sign * (1 - args.sparsity))
            layer_sign.append(pdp_score.item() if isinstance(pdp_score, torch.Tensor) else pdp_score)
        benign_idx2 = all_set.copy()
        if len(layer_sign) > 0:
            median = np.median(layer_sign)
            std = np.std(layer_sign)
            for i in range(len(layer_sign)):
                layer_sign[i] = np.abs((layer_sign[i] - median) / (std + eps))
            benign_idx2 = benign_idx2.intersection(set(np.where(np.array(layer_sign) < args.lambda_s)[0].tolist()))
        benign_idx = list(benign_idx2.intersection(benign_idx1))
        if len(benign_idx) == 0:
            continue
        subset_updates = torch.stack([local_updates[i][key] for i in benign_idx], dim=0)
        if subset_updates.shape[0] > 0:
            key_mean_weight[key] = torch.mean(subset_updates, dim=0)
        else:
            continue
    for key in key_mean_weight.keys():
        if 'num_batches_tracked' in key:
            continue
        global_model[key].data += key_mean_weight[key].data
    global_model_vector = flatten_param(global_model)
    large_value_threshold = 100.0
    if global_model_vector.isnan().any() or global_model_vector.isinf().any():
        print(f'\n[LASA ERROR] Model exploded! Max val: {global_model_vector.abs().max().item()}')
        raise ValueError('Global model instability detected!')
    return global_model

def flatten_param(model):
    if isinstance(model, dict):
        vec = []
        for key in model.keys():
            vec.append(model[key].view(-1))
        return torch.cat(vec)
    return torch.cat([param.data.view(-1) for param in model.parameters()])
