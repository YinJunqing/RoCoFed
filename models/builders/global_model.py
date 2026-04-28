from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params

from models.backbones.resnet_cifar import ResNet18, ResNet34
from models.backbones.resnet_tinyimagenet import ResNet18_Tiny

def net_initialization():
    if dataset_related_params.dataset.lower() == 'cifar10':
        net = ResNet18(num_classes=dataset_related_params.num_classes)
    elif dataset_related_params.dataset.lower() == 'cifar100':
        net = ResNet34(num_classes=dataset_related_params.num_classes)
    elif dataset_related_params.dataset.lower() == 'tinyimagenet':
        net = ResNet18_Tiny(num_classes=dataset_related_params.num_classes)
    else:
        raise ValueError('Unrecognized Dataset !')
    net = net.to(common_params.device)
    return net
