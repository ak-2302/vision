"""符号付き固定小数点の整数表現と丸め。"""

from dataclasses import dataclass

import torch


def round_divide(value: torch.Tensor, divisor: int) -> torch.Tensor:
    """整数除算を最近接偶数丸めする。入力は int64。"""
    if divisor < 1:
        raise ValueError("divisor must be positive")
    quotient = torch.div(value, divisor, rounding_mode="floor")
    remainder = torch.remainder(value, divisor)
    increment = (remainder > divisor // 2) if divisor % 2 else (
        (remainder > divisor // 2) | ((remainder == divisor // 2) & (quotient.remainder(2) != 0))
    )
    return quotient + increment.to(torch.int64)


@dataclass(frozen=True)
class FixedFormat:
    """bits は符号を含む幅。実数値は整数値 / 2**fractional_bits。"""

    bits: int = 16
    fractional_bits: int = 10
    accumulator_bits: int = 64

    def __post_init__(self):
        if not 2 <= self.bits <= 24 or not 0 <= self.fractional_bits < self.bits:
            raise ValueError("bits must be 2..24 and fractional_bits must be 0..bits-1")
        if not 2 <= self.accumulator_bits <= 64:
            raise ValueError("accumulator_bits must be 2..64")

    @property
    def scale(self):
        return 1 << self.fractional_bits

    @property
    def minimum(self):
        return -(1 << (self.bits - 1))

    @property
    def maximum(self):
        return (1 << (self.bits - 1)) - 1

    def saturate(self, value):
        return value.clamp(self.minimum, self.maximum)

    def quantize(self, value):
        """変換境界で浮動小数点値を最近接偶数丸めして飽和する。"""
        value = torch.as_tensor(value, dtype=torch.float64, device="cpu")
        if not torch.isfinite(value).all():
            raise ValueError("non-finite value")
        return torch.round(value * self.scale).clamp(self.minimum, self.maximum).to(torch.int64)

    def dequantize(self, value):
        """表示・誤差評価用の浮動小数点変換。"""
        return value.to(torch.float64) / self.scale

    def requantize(self, accumulator):
        """積のスケールから元のスケールへ戻す。"""
        if self.accumulator_bits < 64:
            limit = 1 << (self.accumulator_bits - 1)
            accumulator = accumulator.clamp(-limit, limit - 1)
        return self.saturate(round_divide(accumulator, self.scale))
