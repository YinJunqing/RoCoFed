from attacks.adversary import Adversary
from param_managers.data_related_params import dataset_related_params

class StaticLabFlpAdversary(Adversary):

    def __init__(self, adversary_list=None, adversary_id=None):
        super().__init__(adversary_list, adversary_id)

    def mod_data(self, image, label, num_of_adv_imgs):
        if num_of_adv_imgs <= 0:
            raise ValueError('num_of_adv_imgs must be greater than 0 for StaticLabFlpAdversary')
        num_classes = dataset_related_params.num_classes
        label[:num_of_adv_imgs] = num_classes - 1 - label[:num_of_adv_imgs]
        return (image, label)
