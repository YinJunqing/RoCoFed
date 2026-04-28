import torch
from attacks.adversary import Adversary
from roles.role_utils import flatten_param, calculate_update_wo_stats

class MPAFAdversary(Adversary):

    def __init__(self, adversary_list, base_net, adversary_id=None, scale_factor=1):
        super().__init__(adversary_list, adversary_id)
        self.scale_factor = scale_factor
        self.base_net = base_net

    def poison(self, net, wo_stats=False):
        """"""
        mal_update = {}
        base_params = self.base_net.state_dict()
        global_params = net.state_dict()
        for param_name in base_params:
            if param_name not in global_params:
                raise KeyError(f"：'{param_name}'，")
            w_prime = base_params[param_name]
            w_t = global_params[param_name]
            mal_update[param_name] = (w_prime - w_t) * self.scale_factor
        if wo_stats:
            mal_update_wo_stats = calculate_update_wo_stats(self.base_net, net) * self.scale_factor
            return (mal_update, mal_update_wo_stats)
        else:
            return mal_update

    def modify_updates(self, updates, net, mal_list, updates_wo_stats=None, wo_stats=False):
        """"""
        if wo_stats:
            mal_update, mal_update_wo_stats = self.poison(net, wo_stats=wo_stats)
        else:
            mal_update = self.poison(net)
        device = updates.device
        num_malicious = len(mal_list)
        mal_grad = flatten_param(mal_update).to(device)
        malicious_updates = mal_grad.repeat(num_malicious, 1)
        modified_updates = torch.cat([updates, malicious_updates], dim=0)
        if wo_stats:
            mal_grad_wo_stats = mal_update_wo_stats.to(device)
            malicious_updates_wo_stats = mal_grad_wo_stats.repeat(num_malicious, 1)
            updates_wo_stats = updates_wo_stats.to(device)
            modified_updates_wo_stats = torch.cat([updates_wo_stats, malicious_updates_wo_stats], dim=0)
            return (modified_updates.detach(), modified_updates_wo_stats.detach())
        else:
            return modified_updates.detach()
