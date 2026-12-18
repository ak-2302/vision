# 固定小数点 ResNet-50

CPU の PyTorch 整数テンソルを使う推論用参照実装です。学習済み torchvision
ResNet-50 を変換し、畳み込み・残差・プーリング・全結合を整数で計算します。
重みの変換と入力の量子化、出力の表示時には浮動小数点を使用します。

## 実行

リポジトリのルートで仮想環境を有効にします。

```zsh
source .venv/bin/activate
python -m pytest -q tests_fixedpoint
python -m benchmarks.fixedpoint_compare --limit 10 --output fixed-result.json
python -m benchmarks.fixedpoint_compare --bits 24 --fractional-bits 16 \\
  --accumulator-bits 64 --limit 10 --output fixed-24.json
```

データが未取得なら `python assets/datasets/prepare.py` を実行してください。
比較には torchvision の V2 重みを使用します。初回にダウンロードが必要です。
`--limit 0` は全画像を評価します。CPU の整数畳み込みは低速です。
部分評価は `--seed` で固定した無作為抽出で、同じ画像を FP32 と固定小数点に入力します。

## API

```python
import torch
from torchvision.models import ResNet50_Weights, resnet50
from vision_fixedpoint import FixedFormat, FixedResNet50

fmt = FixedFormat(bits=16, fractional_bits=10, accumulator_bits=64)
source = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval()
model = FixedResNet50(source, fmt).eval()
x = torch.randn(1, 3, 224, 224)
with torch.inference_mode():
    integer_logits = model(fmt.quantize(x))
    logits = fmt.dequantize(integer_logits)
```

## 数値仕様

- `bits` は符号を含む幅、`fractional_bits` は小数部の幅です。実数値は整数値を
  `2**fractional_bits` で割った値です。重みと活性値に共通の形式を使います。
- 変換は最近接偶数丸めと符号付き範囲への飽和です。推論時の各 Conv / Linear は
  入出力と重みを同じ形式で保持し、積とバイアスをスケールの二乗で累積します。
- BatchNorm は変換時に eval 統計量を使って Conv に融合します。ReLU は整数の
  0 下限、残差加算は飽和、平均プーリングは整数除算と最近接偶数丸めです。
- 積和は int64 で計算します。指定した累積幅への飽和は内積全体の計算後に行い、
  途中の各 MAC で飽和する回路の動作は再現していません。int64 の安全上限を
  超える可能性がある入力では例外を送出します。
- 各 Conv の出力で丸めと飽和を行います。Bottleneck の最終 Conv も残差加算前に
  同じ処理を行います。

CPU 参照実装です。専用 RTL、GPU 整数カーネル、学習、層別スケールの自動校正は
含みません。回路の面積や電力はこの実装から直接は測定できません。
