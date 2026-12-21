"""hls4ml の測定結果から Obsidian 用レポートを作る。"""

import os
from urllib.parse import quote


def render_report(block, result, result_path, report_path):
    """測定条件と集計値を画像別データへのリンク付きで返す。"""
    title = f"ResNet-50 {block} の固定小数点評価"
    result_link = quote(os.path.relpath(result_path.resolve(), report_path.parent.resolve()))
    comparison = result["metrics"]["torch"]
    fixed = result["metrics"]["hls"]
    rows = []
    for label, key, digits in (
        ("Top-1 正解率 (%)", "top1_percent", 2),
        ("Top-5 正解率 (%)", "top5_percent", 2),
        ("交差エントロピー", "cross_entropy", 8),
    ):
        original, simulated = comparison[key], fixed[key]
        rows.append(
            f"| {label} | {original:.{digits}f} | {simulated:.{digits}f} | "
            f"{simulated - original:+.{digits}f} |"
        )
    table = "\n".join(rows)
    return f"""---
title: "{title}"
date: {result["finished_at"][:10]}
type: experiment-report
status: completed
tags:
  - research/experiment
  - hls
---

# {title}

## 目的

Bottleneck ブロック別の固定小数点設定で ResNet-50 を評価し、同じ画像で PyTorch FP32 と比較する。

## 条件

- 設定ファイルは `{result["config"]}`。SHA-256 は `{result["config_sha256"]}`。
- 学習済み重みは `{result["weights"]}`。
- 評価セットは ImageNetV2 `{result["dataset"]}` の {result["images"]} 枚。seed は {result["seed"]}。
- 評価セットのツリー SHA-256 は `{result["dataset_tree_sha256"]}`。
- 実行期間は {result["started_at"]} から {result["finished_at"]}。
- 実行環境は `{result["platform"]}`。PyTorch {result["torch_version"]}、hls4ml {result["hls4ml_version"]}。
- FP32 は `{result["torch_device"]}`、固定小数点は {result["backend"]} バックエンドの C++ シミュレーションを使用。
- コード生成とコンパイルの合計は {result["compile_seconds"]:.2f} 秒。

## 結果

| 指標 | PyTorch FP32 | hls4ml 固定小数点 | 固定小数点 − FP32 |
|---|---:|---:|---:|
{table}

Top-1 予測の一致率は {result["top1_agreement_percent"]:.2f}%。
logit の平均絶対誤差は {result["logit_mae"]:.6g}、最大絶対誤差は {result["logit_max_abs"]:.6g}。

[測定結果 JSON と画像別データ]({result_link})

## 適用範囲

集計値は記録した評価画像に対する値。ブロック単独のビット幅変更による差は、データと実行条件をそろえた高精度固定小数点の測定値と比較する。FPGA の資源使用量は合成で評価する。

関連ノートは [[hls4ml と層別設定]]、[[固定評価データ]]。
"""
