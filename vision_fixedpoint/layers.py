"""CPU int64 を使った固定小数点演算の参照実装。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .format import FixedFormat, round_divide


def quantize_bias(bias, fmt):
    if bias is None:
        return None
    scaled = torch.round(bias.detach().cpu().double() * (fmt.scale ** 2))
    if not torch.isfinite(scaled).all() or scaled.abs().max().item() >= 2 ** 62:
        raise OverflowError("bias exceeds safe int64 range")
    return scaled.to(torch.int64)


def check_accumulator(x, weight, terms, bias):
    """int64 の内部積和があふれない保守的な上限を検査する。"""
    bound = int(x.abs().max()) * int(weight.abs().max()) * terms
    if bias is not None:
        bound += int(bias.abs().max())
    if bound > (1 << 63) - 1:
        raise OverflowError("int64 accumulator bound exceeded")


class FixedConv2d(nn.Module):
    def __init__(self, source: nn.Conv2d, fmt: FixedFormat):
        super().__init__()
        if source.padding_mode != "zeros":
            raise ValueError("only zero padding is supported")
        self.fmt = fmt
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = source.groups
        self.terms = source.weight[0].numel()
        self.register_buffer("weight", fmt.quantize(source.weight.detach()))
        self.register_buffer("bias", quantize_bias(source.bias, fmt))

    def forward(self, x):
        check_accumulator(x, self.weight, self.terms, self.bias)
        acc = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.fmt.requantize(acc)


class FixedLinear(nn.Module):
    def __init__(self, source: nn.Linear, fmt: FixedFormat):
        super().__init__()
        self.fmt = fmt
        self.register_buffer("weight", fmt.quantize(source.weight.detach()))
        self.register_buffer("bias", quantize_bias(source.bias, fmt))

    def forward(self, x):
        check_accumulator(x, self.weight, self.weight.shape[1], self.bias)
        return self.fmt.requantize(F.linear(x, self.weight, self.bias))


def fixed_add(x, identity, fmt):
    return fmt.saturate(x + identity)


def fixed_global_average(x, fmt):
    count = x.shape[-2] * x.shape[-1]
    if int(x.abs().max()) * count > (1 << 63) - 1:
        raise OverflowError("pool accumulator bound exceeded")
    return fmt.saturate(round_divide(x.sum(dim=(-2, -1), keepdim=True), count))
