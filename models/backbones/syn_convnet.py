import torch.nn as nn


class ConvNet(nn.Module):
    def __init__(
        self,
        channel,
        num_classes,
        net_width,
        net_depth,
        net_act,
        net_norm,
        net_pooling,
        im_size=(32, 32),
    ):
        super().__init__()
        self.features, feature_shape = self._make_layers(
            channel=channel,
            net_width=net_width,
            net_depth=net_depth,
            net_norm=net_norm,
            net_act=net_act,
            net_pooling=net_pooling,
            im_size=im_size,
        )
        self.classifier = nn.Linear(self._num_features(feature_shape), num_classes)

    def reset_weights(self):
        for module in self.modules():
            reset_parameters = getattr(module, 'reset_parameters', None)
            if reset_parameters is not None:
                reset_parameters()

    def _flatten_features(self, x):
        features = self.features(x)
        return features.view(features.size(0), -1)

    def forward(self, x):
        features = self.embed(x)
        return self.classifier(features)

    def embed(self, x):
        return self._flatten_features(x)

    def _get_activation(self, net_act):
        builders = {
            'sigmoid': nn.Sigmoid,
            'relu': lambda: nn.ReLU(inplace=True),
            'leakyrelu': lambda: nn.LeakyReLU(negative_slope=0.01),
        }
        return self._build_component(builders, net_act, 'activation function')

    def _get_pooling(self, net_pooling):
        builders = {
            'maxpooling': lambda: nn.MaxPool2d(kernel_size=2, stride=2),
            'avgpooling': lambda: nn.AvgPool2d(kernel_size=2, stride=2),
            'none': lambda: None,
        }
        return self._build_component(builders, net_pooling, 'net_pooling')

    def _get_normlayer(self, net_norm, shape_feat):
        builders = {
            'batchnorm': lambda: nn.BatchNorm2d(shape_feat[0], affine=True),
            'layernorm': lambda: nn.LayerNorm(shape_feat, elementwise_affine=True),
            'instancenorm': lambda: nn.GroupNorm(shape_feat[0], shape_feat[0], affine=True),
            'groupnorm': lambda: nn.GroupNorm(4, shape_feat[0], affine=True),
            'none': lambda: None,
        }
        return self._build_component(builders, net_norm, 'net_norm')

    def _make_layers(
        self,
        channel,
        net_width,
        net_depth,
        net_norm,
        net_act,
        net_pooling,
        im_size,
    ):
        normalized_size = self._normalize_image_size(im_size)
        shape_feat = [channel, normalized_size[0], normalized_size[1]]
        layers = []
        in_channels = channel

        for depth_idx in range(net_depth):
            layers.append(
                nn.Conv2d(
                    in_channels,
                    net_width,
                    kernel_size=3,
                    padding=3 if channel == 1 and depth_idx == 0 else 1,
                )
            )
            shape_feat[0] = net_width

            norm_layer = self._get_normlayer(net_norm, shape_feat)
            if norm_layer is not None:
                layers.append(norm_layer)

            layers.append(self._get_activation(net_act))
            in_channels = net_width

            pooling_layer = self._get_pooling(net_pooling)
            if pooling_layer is not None:
                layers.append(pooling_layer)
                shape_feat[1] //= 2
                shape_feat[2] //= 2

        return nn.Sequential(*layers), shape_feat

    @staticmethod
    def _build_component(builders, option, component_name):
        try:
            return builders[option]()
        except KeyError:
            raise SystemExit(f'unknown {component_name}: {option}')

    @staticmethod
    def _normalize_image_size(im_size):
        if im_size[0] == 28:
            return (32, 32)
        return im_size

    @staticmethod
    def _num_features(shape_feat):
        return shape_feat[0] * shape_feat[1] * shape_feat[2]
