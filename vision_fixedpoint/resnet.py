"""torchvision ResNet-50 を整数推論用に変換する。"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .format import FixedFormat
from .layers import FixedConv2d, FixedLinear, fixed_add, fixed_global_average


def fused_conv(conv, bn, fmt):
    return FixedConv2d(fuse_conv_bn_eval(conv, bn), fmt)


class FixedBottleneck(nn.Module):
    def __init__(self, source, fmt):
        super().__init__()
        self.fmt = fmt
        self.conv1 = fused_conv(source.conv1, source.bn1, fmt)
        self.conv2 = fused_conv(source.conv2, source.bn2, fmt)
        self.conv3 = fused_conv(source.conv3, source.bn3, fmt)
        self.downsample = None
        if source.downsample is not None:
            self.downsample = fused_conv(source.downsample[0], source.downsample[1], fmt)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x).clamp_min(0)
        out = self.conv2(out).clamp_min(0)
        out = self.conv3(out)
        return fixed_add(out, identity, self.fmt).clamp_min(0)


class FixedResNet50(nn.Module):
    """入力・出力は CPU int64 の固定小数点値。変換時のみ浮動小数点を使用する。"""

    def __init__(self, source, fmt=FixedFormat()):
        super().__init__()
        from torchvision.models.resnet import Bottleneck, ResNet

        if not isinstance(source, ResNet):
            raise ValueError("expected torchvision ResNet")
        if [len(source.layer1), len(source.layer2), len(source.layer3), len(source.layer4)] != [3, 4, 6, 3]:
            raise ValueError("expected torchvision ResNet-50")
        if not all(isinstance(block, Bottleneck) for layer in
                   (source.layer1, source.layer2, source.layer3, source.layer4) for block in layer):
            raise ValueError("expected Bottleneck blocks")
        source = copy.deepcopy(source).cpu().eval()
        self.fmt = fmt
        self.conv1 = fused_conv(source.conv1, source.bn1, fmt)
        for name in ("layer1", "layer2", "layer3", "layer4"):
            setattr(self, name, nn.Sequential(*(FixedBottleneck(block, fmt) for block in getattr(source, name))))
        self.fc = FixedLinear(source.fc, fmt)

    def forward(self, x):
        if x.dtype != torch.int64 or x.device.type != "cpu":
            raise ValueError("input must be a CPU int64 fixed-point tensor")
        if torch.any(x < self.fmt.minimum) or torch.any(x > self.fmt.maximum):
            raise ValueError("input outside fixed-point range")
        x = self.conv1(x).clamp_min(0)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = fixed_global_average(x, self.fmt).flatten(1)
        return self.fc(x)
