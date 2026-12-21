---
title: ResNet-50 の Bottleneck 別固定小数点実験
type: experiment
tags:
  - research/experiment
  - hls
---

# ResNet-50 の Bottleneck 別固定小数点実験

ResNet-50 の16個の Bottleneck を1個ずつ低精度化し、どのブロックで予測精度や logit の変化が大きいかを調べる。各条件の設定とブロックの対応は [[hls4ml と層別設定#Bottleneck ブロック別の精度設定]] を参照。

## 保存先

各測定が完了すると、対象ブロックのサブフォルダに同じ名前の JSON と Markdown が作成される。ファイル名には実行開始時刻（UTC）が入るため、再測定した結果も残る。

- JSON には実行環境、設定とデータのハッシュ、集計値、画像別の予測・誤差・所要時間を記録する。
- Markdown には測定条件、Top-1/Top-5、NLL、KL divergence、Logit RMSE、Margin 変化と CSV へのリンクを記録する。
- `*.images.csv` は画像 ID・正解ラベル・両モデルの全1000 logit・画像別指標・推論時間（秒）を保存する。
- `*.metadata.csv` は設定全体、実行条件、集計値を保存する。JSON の結果も併せて保存する。
- KL は FP32 から固定小数点への KL、Margin は各モデルの上位2 logit の差。Δ は固定小数点から FP32 を引いた値とする。
- 過去の JSON には全 logit がないため、新しい指標には再推論が必要。

仮説、測定条件、結果、考察を手作業で追記するときは [[exp/exp1_resnet50_blockwise/実験記録テンプレート|実験記録テンプレート]] を使う。

## 実行方法

GPU3t の `~/vision` で、対象ブロックの設定を指定する。

```sh
.venv/bin/python benchmarks/run_hls4ml.py \
  --config configs/hls4ml/resnet50_blockwise/layer1_0.json \
  --torch-device cuda --dataset matched-frequency --limit 10 --seed 0
```

既定ではこの実験フォルダに保存される。別の場所へ保存する場合は `--output` に JSON のパスを指定する。GPU3t の環境は [[GPU3t 実験環境]] を参照。

共通の比較条件と保存手順は [[固定小数点実験ルール]] を参照。
