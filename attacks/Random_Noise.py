import torch
from attacks.adversary import Adversary
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from param_managers.RoCoFed_params import RoCoFed_params

class RandomNoiseAdversary(Adversary):

    def __init__(self, adversary_list=None):
        super().__init__(adversary_list)

    def generate_imgs_on_cls(self, current_class):
        device = common_params.device
        syn_img_size = (RoCoFed_params['img_per_class'], RoCoFed_params['color_ch'], RoCoFed_params['im_dim'][0], RoCoFed_params['im_dim'][1])
        if dataset_related_params.dataset.lower() == 'cifar10':
            mean = (0.4914, 0.4822, 0.4465)
            std = (0.2023, 0.1994, 0.201)
        elif dataset_related_params.dataset.lower() == 'cifar100':
            mean = (0.5071, 0.4867, 0.4408)
            std = (0.2675, 0.2565, 0.2761)
        elif dataset_related_params.dataset.lower() == 'tinyimagenet':
            mean = (0.4802, 0.4481, 0.3975)
            std = (0.277, 0.2691, 0.2821)
        else:
            raise ValueError('Unknown dataset')
        noise = torch.randn(syn_img_size, device=device)
        std_tensor = torch.tensor(std, device=device).view(1, len(std), 1, 1)
        mean_tensor = torch.tensor(mean, device=device).view(1, len(mean), 1, 1)
        syn_imgs = noise * std_tensor + mean_tensor
        syn_imgs = torch.clamp(syn_imgs, 0.0, 1.0)
        syn_labs = torch.tensor([current_class] * syn_img_size[0], device=device, dtype=torch.long)
        return (syn_imgs, syn_labs)
