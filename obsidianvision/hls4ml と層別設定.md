---
title: hls4ml と層別設定
tags:
  - hls
  - quantization
---

# hls4ml と層別設定

`granularity="name"` は hls4ml が認識した演算ノードごとに設定を生成します。PyTorch の階層名と変換後の名前は照合が必要です。

## 確認したこと

hls4ml 1.3.1、Vitis バックエンド指定、未学習の torchvision ResNet-50 で検証しました。入力は 3×224×224 です。

元の `AdaptiveAvgPool2d` は設定生成時に unsupported エラーになりました。最終特徴マップが 7×7 の条件で `AvgPool2d(7)` に置き換えると、176 エントリの設定生成と内部グラフ変換が成功しました。

| ノード | 設定した重み型 | 変換後の型 |
|---|---|---|
| layer1_0_conv1 | ap_fixed<12,4> | ap_fixed<12,4> |
| layer1_1_conv1 | ap_fixed<8,4> | ap_fixed<8,4> |

`ap_fixed<W,I>` の小数部幅は $W-I$ です。符号は整数部に含まれます。

## 設定手順

1. `config_from_pytorch_model` に `granularity="name"` を指定します。
2. `LayerName` の実際のキーを確認します。
3. 対象ノードの `Precision` の weight、bias、result、accum を変更します。
4. 変換後のグラフで型を確認します。

> [!warning] 未検証
> 確認したのは内部グラフの型です。RTL 合成、ビット一致、精度一致、FPGA に収まるかは未検証です。hls4ml 1.3.1 は `requirements-hls.txt` で導入できます。再検証は `python benchmarks/hls4ml_config_check.py` を実行します。

[設定資料](https://github.com/fastmachinelearning/hls4ml/blob/main/docs/api/configuration.rst) と [PyTorch 対応資料](https://fastmachinelearning.org/hls4ml/frontend/pytorch.html) を参照してください。

## 設定ファイル

`configs/hls4ml/resnet50.json` に176エントリの初期設定を保存しました。
Conv ごとに weight、bias、result、accum を編集できます。
初期値は重み・出力16bit／小数10bit、累積40bit／小数20bitです。
全54個の Conv / Linear の重み型が内部グラフに反映されることを確認しました。
設定の数値精度・資源量は未検証です。

## FP32 基準設定

`configs/hls4ml/resnet50_fp32.json` は hls4ml の数値型を `float` に指定します。
176エントリの変換と54個の重み型の反映を確認しました。
PyTorch との数値一致、C++ シミュレーション、RTL 合成は未検証です。

## Bottleneck ブロック別の精度設定

`configs/hls4ml/resnet50_blockwise/` に16個の JSON を用意した。
ResNet-50 の4ステージから順に3、4、6、3個の Bottleneck を取り出し、1ファイルにつき1ブロックの精度を変更する。ファイル名のブロック番号はステージ内で0から数える。

| ステージ | 設定ファイルの範囲 | 残差加算ノード |
|---|---|---|
| layer1 | `layer1_0.json` 〜 `layer1_2.json` | `add` 〜 `add_2` |
| layer2 | `layer2_0.json` 〜 `layer2_3.json` | `add_3` 〜 `add_6` |
| layer3 | `layer3_0.json` 〜 `layer3_5.json` | `add_7` 〜 `add_12` |
| layer4 | `layer4_0.json` 〜 `layer4_2.json` | `add_13` 〜 `add_15` |

基準となる `resnet50_fixed_high.json` の `ap_fixed<40,8,AP_RND_CONV,AP_SAT>` を、対象ブロック内で `ap_fixed<16,8,AP_RND_CONV,AP_SAT>` に変更する。整数部を符号込み8ビットに固定したため、小数部が32ビットから8ビットに減る。初回比較の幅として全ブロックに同じ値を適用する。

変更対象は畳み込みの重み、バッチ正規化の scale と bias、各演算の出力。残差加算と、各ステージの先頭ブロックにある downsample 分岐も含む。畳み込みの累積器は96ビット、バイアスは80ビットの基準設定を使う。

hls4ml 1.3.1 の Vitis バックエンドで16設定すべてを変換し、対象の168ノードの変更後の型を確認した。JSON の差分も照合し、各ファイルの対象外の設定が基準と一致することを確認した。

GPU3t では `benchmarks/run_hls4ml.py` の `--config` に対象の JSON を指定する。FP32 比較モデルの実行先は `--torch-device` で指定できる。[[GPU3t 実験環境]] を参照。保存先と実行手順は [[exp/exp1_resnet50_blockwise/exp1_resnet50_blockwise|実験1]] に記録した。
