"""
VGG
"""
import numpy as np
from torch import nn

from utils.nn import init_weights_

# ## Models implementation
def get_number_of_parameters(model):
    parameters_n = 0
    for parameter in model.parameters():
        parameters_n += np.prod(parameter.shape).item()

    return parameters_n


class VGG_A(nn.Module):
    """VGG_A model

    size of Linear layers is smaller since input assumed to be 32x32x3, instead of
    224x224x3
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True):
        super().__init__()

        self.features = nn.Sequential(
            # stage 1
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 4
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage5
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes))

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class VGG_A_Light(nn.Module):
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=inp_ch, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        '''
        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        '''
        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        # x = self.stage3(x)
        # x = self.stage4(x)
        # x = self.stage5(x)
        x = self.classifier(x.view(-1, 32 * 8 * 8))
        return x


class VGG_A_Dropout(nn.Module):
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x


class VGG_A_BatchNorm(nn.Module):
    """VGG_A model with Batch Normalization

    BN layers are added after each convolutional layer, before ReLU activation.
    size of Linear layers is smaller since input assumed to be 32x32x3, instead of
    224x224x3
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True):
        super().__init__()

        self.features = nn.Sequential(
            # stage 1
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 4
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 5
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes))

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


def get_activation(act_name):
    """Get activation function by name.

    Args:
        act_name: 'relu', 'leaky_relu', 'gelu', 'silu', 'tanh', 'sigmoid'

    Returns:
        nn.Module activation
    """
    act_map = {
        'relu': nn.ReLU,
        'leaky_relu': nn.LeakyReLU,
        'gelu': nn.GELU,
        'silu': nn.SiLU,
        'tanh': nn.Tanh,
        'sigmoid': nn.Sigmoid,
    }
    if act_name.lower() not in act_map:
        raise ValueError(f"Unknown activation: {act_name}. Choose from {list(act_map.keys())}")
    if act_name.lower() == 'leaky_relu':
        return act_map[act_name.lower()](negative_slope=0.1, inplace=True)
    elif act_name.lower() in ('relu',):
        return act_map[act_name.lower()](inplace=True)
    else:
        return act_map[act_name.lower()]()


class VGG_A_Configurable(nn.Module):
    """Configurable VGG_A model for architecture experiments.

    Args:
        inp_ch: input channels (3 for RGB)
        num_classes: number of output classes (10 for CIFAR-10)
        channel_mult: multiplier for channel sizes (0.5=small, 1.0=standard, 2.0=large)
        activation: activation function name ('relu', 'leaky_relu', 'gelu', 'silu')
        use_bn: whether to add BatchNorm after each Conv2d
        use_dropout: whether to add Dropout in classifier
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True,
                 channel_mult=1.0, activation='relu', use_bn=False,
                 use_dropout=False):
        super().__init__()

        ch = lambda c: max(1, int(c * channel_mult))
        act = get_activation(activation)
        # We need separate ReLU/activation instances for Sequential,
        # so make fresh ones each time
        def act_fn():
            return get_activation(activation)

        layers = []
        # stage 1: 3 -> 64
        layers.append(nn.Conv2d(inp_ch, ch(64), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(64)))
        layers.append(act_fn())
        layers.append(nn.MaxPool2d(2, 2))

        # stage 2: 64 -> 128
        layers.append(nn.Conv2d(ch(64), ch(128), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(128)))
        layers.append(act_fn())
        layers.append(nn.MaxPool2d(2, 2))

        # stage 3: 128 -> 256 -> 256
        layers.append(nn.Conv2d(ch(128), ch(256), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(256)))
        layers.append(act_fn())
        layers.append(nn.Conv2d(ch(256), ch(256), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(256)))
        layers.append(act_fn())
        layers.append(nn.MaxPool2d(2, 2))

        # stage 4: 256 -> 512 -> 512
        layers.append(nn.Conv2d(ch(256), ch(512), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(512)))
        layers.append(act_fn())
        layers.append(nn.Conv2d(ch(512), ch(512), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(512)))
        layers.append(act_fn())
        layers.append(nn.MaxPool2d(2, 2))

        # stage 5: 512 -> 512 -> 512
        layers.append(nn.Conv2d(ch(512), ch(512), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(512)))
        layers.append(act_fn())
        layers.append(nn.Conv2d(ch(512), ch(512), 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm2d(ch(512)))
        layers.append(act_fn())
        layers.append(nn.MaxPool2d(2, 2))

        self.features = nn.Sequential(*layers)

        classifier_layers = []
        if use_dropout: classifier_layers.append(nn.Dropout(0.5))
        classifier_layers.extend([
            nn.Linear(ch(512) * 1 * 1, 512),
            act_fn(),
        ])
        if use_dropout: classifier_layers.append(nn.Dropout(0.5))
        classifier_layers.extend([
            nn.Linear(512, 512),
            act_fn(),
            nn.Linear(512, num_classes),
        ])
        self.classifier = nn.Sequential(*classifier_layers)

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(x.size(0), -1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


if __name__ == '__main__':
    print("VGG_A:", get_number_of_parameters(VGG_A()))
    print("VGG_A_Light:", get_number_of_parameters(VGG_A_Light()))
    print("VGG_A_Dropout:", get_number_of_parameters(VGG_A_Dropout()))
    print("VGG_A_BatchNorm:", get_number_of_parameters(VGG_A_BatchNorm()))
    print()
    print("Configurable variants:")
    for mult in [0.5, 1.0, 2.0]:
        m = VGG_A_Configurable(channel_mult=mult)
        print(f"  channel_mult={mult}: {get_number_of_parameters(m):,} params")
    for act in ['relu', 'leaky_relu', 'gelu']:
        m = VGG_A_Configurable(activation=act)
        print(f"  activation={act}: {get_number_of_parameters(m):,} params")