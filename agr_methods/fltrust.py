import copy
import torch
import torch.optim as optim
import torch.nn.functional as F
from param_managers.client_params import client_params
from param_managers.common_params import common_params
from roles.role_utils import flatten_param, calculate_update

def fltrust(net, pub_loader, updates, current_round, mask_sta):
    device = common_params.device
    before_net = copy.deepcopy(net)
    device = common_params.device
    epochs = client_params['epochs']
    lr = client_params['lr']
    momentum = client_params['momentum']
    weight_decay = client_params['weight_decay']
    if current_round > int(common_params.total_rounds * common_params.warmup_rounds):
        lr = lr * common_params.lr_decay ** (common_params.total_rounds - current_round)
    _optimizer = optim.SGD(net.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for inputs, labels in pub_loader:
            inputs, labels = (inputs.to(device), labels.to(device))
            _optimizer.zero_grad()
            loss = criterion(net(inputs), labels)
            loss.backward()
            _optimizer.step()
    base_update = calculate_update(net, before_net)
    base_update = flatten_param(base_update)
    base_norm = torch.norm(base_update)
    base_update_wo_stats = base_update * mask_sta.to(common_params.device)
    updates_wo_stats = updates * mask_sta.to(common_params.device)
    updates_wo_stats = F.normalize(updates_wo_stats, dim=1)
    base_update_wo_stats = F.normalize(base_update_wo_stats, dim=0)
    updates_wo_stats = updates_wo_stats.to(device)
    base_update_wo_stats = base_update_wo_stats.to(device)
    cos_sims = torch.matmul(updates_wo_stats, base_update_wo_stats)
    cos_sims = F.relu(cos_sims)
    cos_sims = cos_sims / cos_sims.sum()
    updates_norms = torch.norm(updates, dim=1, keepdim=True)
    scaling_factors = torch.clamp(base_norm / updates_norms, max=1.0)
    clipped_updates = updates * scaling_factors
    if cos_sims.device != clipped_updates.device:
        cos_sims = cos_sims.to(clipped_updates.device)
    return torch.matmul(cos_sims.unsqueeze(0), clipped_updates).view(-1)
