---
title: ResNet-50 の演算構造
tags:
  - resnet
  - architecture
---

# ResNet-50 の演算構造

torchvision の `torchvision/models/resnet.py` を参照します。Bottleneck は layer1 から layer4 に 3、4、6、3 個あります。各ブロックに Conv 1×1、3×3、1×1 と残差加算があり、必要な箇所に射影 Conv が入ります。

入力 1×3×224×224 の推論で Conv は 53 回、Linear は 1 回実行されました。Conv と Linear の理論 MAC 数は合計 4,089,184,256 です。1 MAC を 2 FLOPs と数えると約 8.18 GFLOPs です。BN、活性化、プーリングはこの値に含めていません。

層の識別例は `layer1.0.conv1` と `layer1.1.conv1` です。同じ stage 内の別ブロックに属します。

[[固定小数点の数値仕様]] では BN を Conv に融合します。
