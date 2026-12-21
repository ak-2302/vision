---
title: GPU3t 実験環境
date: 2026-12-21
tags:
  - research/environment
  - hls
---

# GPU3t 実験環境

## 構成

- SSH の接続名は `GPU3t`。作業ディレクトリは `~/vision`。
- Ubuntu 22.04、Python 3.12、GCC 11、hls4ml 1.3.1。
- PyTorch 2.6.0+cu118 / torchvision 0.21.0+cu118 を専用の `.venv` に導入。
- ImageNetV2 の 3 種類を固定リビジョンから取得し、各 10,000 枚と展開後の SHA-256 を確認した。出典は `assets/datasets/registry.json`。
- ResNet-50 の IMAGENET1K_V2 重みを torchvision の公式 URL から取得し、ハッシュを確認した。
- 既存の他プロジェクトの仮想環境は変更していない。

## 再構築

専用の Python と依存パッケージを導入する。CUDA 版はドライバー 535 系で動作確認した cu118 を使用する。

```sh
python3 -m pip install --target "$HOME/.cache/vision-bootstrap" uv
uv="$HOME/.cache/vision-bootstrap/bin/uv"
"$uv" python install 3.12
"$uv" venv --python 3.12 .venv
"$uv" pip install --python .venv/bin/python "torch==2.6.0+cu118" "torchvision==0.21.0+cu118" \
  --index-url https://download.pytorch.org/whl/cu118
"$uv" pip install --python .venv/bin/python -r requirements-hls.txt
```

データは `assets/datasets/registry.json` の固定リビジョンから取得する。GPU3t では `curl` がなかったため、先に `wget` でアーカイブを取得した。取得後に展開とハッシュ検証を行う。

```sh
mkdir -p assets/datasets/data
base=https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240be2538720e83103a0e1178d24aca8b12c
for archive in imagenetv2-matched-frequency.tar.gz imagenetv2-threshold0.7.tar.gz imagenetv2-top-images.tar.gz; do
  wget -c -O "assets/datasets/data/$archive" "$base/$archive"
done
.venv/bin/python assets/datasets/prepare.py
```

## 実行

GPU3t の `~/vision` で実行する。

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python benchmarks/run_hls4ml.py \
  --limit 10 --seed 0 --torch-device cuda --output benchmarks/results/hls4ml/gpu3t-fixed-high.json
```

起動スクリプトはインストール済み torchvision を先に読み込む。リポジトリ内の torchvision ソースによる wheel の隠蔽を防ぐためである。

## GPU の状態

初回接続時の `nvidia-smi` は `Unknown Error` を返した。ホスト再起動後に RTX 4090（24 GiB）、ドライバー 535.309.01 を認識し、PyTorch の CUDA テンソル演算を確認した。

`--torch-device cuda` は FP32 比較モデルを GPU で実行する。TF32 は無効化する。hls4ml C++ シミュレーションは CPU で実行する。

## 検証

固定データのハッシュ確認、重み取得、Python の import と CLI 起動を確認した。GPU3t で 1 枚のエンドツーエンド実験が成功した。

- FP32 比較モデルは CUDA、固定小数点モデルは CPU で実行した。
- Top-1 一致、logit 平均絶対誤差 4.68×10⁻⁷、最大絶対誤差 3.34×10⁻⁶。
- コード生成・コンパイルに 60.50 秒。詳細は [結果 JSON](../benchmarks/results/hls4ml/2026-12-21-gpu3t-smoke.json)。
- 1 枚は動作確認用であり、全体の精度評価は未実施。

関連ノートは [[固定小数点 hls4ml 実験 2026-12-21]]、[[固定評価データ]]。
