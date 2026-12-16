# curriculum/backbones/__init__.py

import torch.nn as nn
from .convnet import *
from .resnet import *
from .convnet_4 import *

# number of classes per dataset
CLASSES = {
    'rvl': 16,
}

# name aliases (--net dit-finetuning / --net dit are also accepted)
ALIASES = {
    'dit': 'dit-rvlcdip',
    'dit-finetuning': 'dit-rvlcdip',
    'dit_rvlcdip': 'dit-rvlcdip',
}

def _stub_dit(num_classes: int):
    # minimal stub; the training script replaces it with the real DiT backbone
    return nn.Sequential(
        nn.Conv2d(3, 1, kernel_size=1, bias=False),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(1, num_classes),
    )

NETS = {
    'convnet':   ConvNet,
    'convnet4': ConvNet4,
    'resnet18':  ResNet18,
    'resnet34':  ResNet34,
    'resnet50':  ResNet50,
    'dit-rvlcdip': _stub_dit,
}

def get_net(net_name: str, data_name: str):
    # resolve aliases
    net_name = ALIASES.get(net_name, net_name)
    assert net_name in NETS, f"Assert Error: net_name should be in {list(NETS.keys())}"
    assert data_name in CLASSES, f"Unknown data_name: {data_name}"
    return NETS[net_name](num_classes=CLASSES[data_name])
