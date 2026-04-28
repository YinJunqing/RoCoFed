import torch
from attacks.adversary import Adversary
from param_managers.common_params import common_params
from param_managers.RoCoFed_params import RoCoFed_params

class DynamicLabFlpAdversary(Adversary):

    def __init__(self, adversary_list=None, adversary_id=None):
        super().__init__(adversary_list, adversary_id)
        self.crafted_model = None
        self.ipc = RoCoFed_params['img_per_class']

    def mod_data_classic(self, data, label, num_of_adv_imgs=0):
        data = data.to(common_params.device)
        label = label.to(common_params.device)
        crafted_model = self.crafted_model
        data_to_device = data[:num_of_adv_imgs].to(common_params.device)
        label[:num_of_adv_imgs] = crafted_model(data_to_device).argmin(dim=1)
        return (data, label)

    def mod_data(self, data, label, num_of_adv_imgs=0):
        """"""
        data = data.to(common_params.device)
        label = label.to(common_params.device)
        crafted_model = self.crafted_model
        if num_of_adv_imgs <= 0:
            return (data, label)
        batch_size = min(num_of_adv_imgs, 32)
        crafted_model.eval()
        with torch.no_grad():
            for start_idx in range(0, num_of_adv_imgs, batch_size):
                end_idx = min(start_idx + batch_size, num_of_adv_imgs)
                batch_data = data[start_idx:end_idx]
                outputs = crafted_model(batch_data)
                batch_pred = outputs.argmin(dim=1)
                label[start_idx:end_idx] = batch_pred
                del batch_data, outputs, batch_pred
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return (data, label)
