import torch
from param_managers.common_params import common_params

def flatten_param(_update: dict):
    param_grad = torch.tensor([], device=common_params.device)
    for name, param in _update.items():
        param_grad = torch.Tensor(param.view(-1)) if not len(param_grad) else torch.cat((param_grad, param.view(-1)))
    return param_grad
