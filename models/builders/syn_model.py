from param_managers.RoCoFed_params import RoCoFed_params
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params

from models.backbones.syn_convnet import ConvNet


DEFAULT_CONVNET_CONFIG = {
    'net_width': 128,
    'net_depth': 3,
    'net_act': 'relu',
    'net_norm': 'instancenorm',
    'net_pooling': 'avgpooling',
}


DATASET_IMAGE_SIZES = {
    'cifar10': (32, 32),
    'cifar20': (32, 32),
    'cifar100': (32, 32),
    'tinyimagenet': (64, 64),
}


def _get_image_size(dataset_name):
    try:
        return DATASET_IMAGE_SIZES[dataset_name.lower()]
    except KeyError:
        raise ValueError('Unrecognized dataset')


def syn_model_initialization():
    model = ConvNet(
        channel=RoCoFed_params['color_ch'],
        num_classes=dataset_related_params.num_classes,
        im_size=_get_image_size(dataset_related_params.dataset),
        **DEFAULT_CONVNET_CONFIG,
    )
    return model.to(common_params.device)
