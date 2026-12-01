import os
import torch
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from param_managers.RoCoFed_params import RoCoFed_params
from torch.nn.utils import parameters_to_vector

def load_global_net(net):
    if dataset_related_params.dataset == 'cifar10':
        round = 24
    if dataset_related_params.dataset == 'cifar100':
        round = 19
    if dataset_related_params.dataset == 'tinyimagenet':
        round = 22
    saved_dir = os.path.join('saved_results/', f'{dataset_related_params.dataset}/', f'epoch{RoCoFed_params["train_syn_epochs"]}/', f'{common_params.data_attack_method}/', f'FedIDM/seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{round}/')
    model_dir = os.path.join(saved_dir, f'global_model/global_model_round_{round}.pt')
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f'Global model file does not exist: {model_dir}')
    else:
        state_dict = torch.load(model_dir, map_location='cpu')
        net.load_state_dict(state_dict)
        if common_params.model_attack_method == 'tamp':
            # I/O provenance only: not a parameter/buffer or an attack input.
            net._tamp_stage1_checkpoint = os.path.realpath(model_dir)
    return net

def create_statistics_mask(net_state_dict):
    """"""
    mask = []
    for name, param in net_state_dict.items():
        if 'running' in name or 'tracked' in name:
            mask.extend([0.0] * param.numel())
        else:
            mask.extend([1.0] * param.numel())
    return torch.tensor(mask, dtype=torch.float32)

def flatten_param(_update: dict):
    if not _update:
        return torch.tensor([], device=common_params.device)
    return torch.cat([param.view(-1) for param in _update.values()])

def calculate_update(trained_net, current_net):
    local_update = dict()
    for (name, updated_params), pre_params in zip(trained_net.state_dict().items(), current_net.state_dict().values()):
        local_update[name] = updated_params - pre_params
    return local_update

def calculate_update_wo_stats(trained_net, current_net):
    return (parameters_to_vector(trained_net.parameters()) - parameters_to_vector(current_net.parameters())).detach().cpu()
