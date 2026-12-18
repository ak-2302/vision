import pytest
import torch
import torch.nn as nn
from torchvision.models import resnet50

from vision_fixedpoint import FixedConv2d, FixedFormat, FixedLinear, FixedResNet50, fixed_add, round_divide


def test_rounding_and_saturation():
    values = torch.tensor([-7, -5, -3, -1, 1, 3, 5, 7], dtype=torch.int64)
    assert round_divide(values, 2).tolist() == [-4, -2, -2, 0, 0, 2, 2, 4]
    assert round_divide(torch.tensor([-5, -4, -2, 2, 4, 5]), 3).tolist() == [-2, -1, -1, 1, 1, 2]
    fmt = FixedFormat(8, 4)
    assert fmt.quantize([-20, -1.5, 0.03125, 1.5, 20]).tolist() == [-128, -24, 0, 24, 127]
    assert fixed_add(torch.tensor([120, -120]), torch.tensor([20, -20]), fmt).tolist() == [127, -128]
    with pytest.raises(ValueError):
        fmt.quantize([float("nan")])


def test_conv_and_linear_exact():
    fmt = FixedFormat(16, 8)
    conv = nn.Conv2d(1, 1, 2)
    with torch.no_grad():
        conv.weight.fill_(0.5)
        conv.bias.fill_(0.25)
    x = torch.tensor([[[[1., 2.], [3., 4.]]]])
    actual = fmt.dequantize(FixedConv2d(conv, fmt)(fmt.quantize(x)))
    torch.testing.assert_close(actual, conv(x).double())
    linear = nn.Linear(4, 2)
    with torch.no_grad():
        linear.weight.fill_(0.5)
        linear.bias.fill_(0.25)
    actual = fmt.dequantize(FixedLinear(linear, fmt)(fmt.quantize(x.flatten(1))))
    torch.testing.assert_close(actual, linear(x.flatten(1)).double())


def test_resnet_integer_forward():
    model = FixedResNet50(resnet50(weights=None).eval(), FixedFormat())
    out = model(torch.zeros(1, 3, 32, 32, dtype=torch.int64))
    assert out.shape == (1, 1000)
    assert out.dtype == torch.int64
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 32, 32))


def test_accumulator_saturation():
    fmt = FixedFormat(8, 2, accumulator_bits=5)
    assert fmt.requantize(torch.tensor([-100, -8, 8, 100])).tolist() == [-4, -2, 2, 4]
    with pytest.raises(ValueError):
        FixedFormat(accumulator_bits=65)
