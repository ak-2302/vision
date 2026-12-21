"""hls4ml の測定結果から Obsidian 用レポートを作る。"""

import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
BLOCKS = [f"layer{stage}_{index}" for stage, count in enumerate((3, 4, 6, 3), 1) for index in range(count)]


def parameter_section(block, result):
    """測定時のハッシュと照合した設定から対象ノードの型を表示する。"""
    path = ROOT / result["config"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != result["config_sha256"]:
        raise ValueError(f"測定時の設定と SHA-256 が一致しません: {path}")
    config = json.loads(data)
    index = BLOCKS.index(block)
    add = "add" if index == 0 else f"add_{index}"
    rows = []
    widths = set()
    for name, layer in config["LayerName"].items():
        if name.startswith(block + "_") or name == add:
            precision = layer.get("Precision", {})
            fields = []
            for role in ("weight", "scale", "bias", "accum", "result"):
                if role in precision:
                    fields.append(f"{role} `{precision[role]}`")
                    match = re.match(r"ap_fixed<(\d+),(\d+),", precision[role])
                    if match:
                        widths.add((int(match[1]), int(match[2])))
            rows.append(f"| `{name}` | {'、'.join(fields)} |")
    width_rows = "\n".join(f"| {w} | {i} | {w - i} |" for w, i in sorted(widths))
    return """## 固定小数点パラメータ

対象ブロックの設定値を記載する。W は全ビット幅、I は符号を含む整数部幅、小数部は W−I ビット。

| 全ビット幅 W | 整数部 I | 小数部 W−I |
|---:|---:|---:|
""" + width_rows + """

各ノードの型と役割

| hls4ml ノード | Precision |
|---|---|
""" + "\n".join(rows) + "\n"


def render_report(block, result, result_path, report_path, *, is_block=True):
    """測定条件と集計値を画像別データへのリンク付きで返す。"""
    title = f"ResNet-50 {block} の固定小数点評価"
    config_name = Path(result["config"]).stem
    if config_name.startswith(block + "_w"):
        title += f" ({config_name[len(block) + 2:]} bit)"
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
    parameters = parameter_section(block, result) if is_block else ""
    extra = ""
    if "kl_divergence" in result:
        extra = f"""
## 出力分布と数値誤差

| 指標 | 値 |
|---|---:|
| KL divergence (FP32 → 固定小数点、画像平均、nat) | {result["kl_divergence"]:.10g} |
| Logit RMSE (全画像・全クラス) | {result["logit_rmse"]:.10g} |
| Centered Logit RMSE (画像平均) | {result["centered_logit_rmse"]:.10g} |
| ΔNLL (固定小数点 − FP32、画像平均) | {result["delta_nll"]:+.10g} |
| Margin (FP32 / 固定小数点、画像平均) | {result["torch_margin"]:.10g} / {result["hls_margin"]:.10g} |
| ΔMargin (固定小数点 − FP32、画像平均) | {result["delta_margin"]:+.10g} |
| 絶対 ΔMargin (画像平均) | {result["abs_delta_margin"]:.10g} |

Margin は各モデルの上位 1 位と 2 位の logit 差。NLL と KL は自然対数を使用する。
画像別の全 logit・指標は [{result["images_csv"]}]({quote(result["images_csv"])})、
実行条件・設定・集計値は [{result["metadata_csv"]}]({quote(result["metadata_csv"])}) を参照。
"""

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

{parameters}
## 結果

| 指標 | PyTorch FP32 | hls4ml 固定小数点 | 固定小数点 − FP32 |
|---|---:|---:|---:|
{table}

Top-1 予測の一致率は {result["top1_agreement_percent"]:.2f}%。
logit の平均絶対誤差は {result["logit_mae"]:.6g}、最大絶対誤差は {result["logit_max_abs"]:.6g}。

{extra}
[測定結果 JSON と画像別データ]({result_link})

## 適用範囲

集計値は記録した評価画像に対する値。ブロック単独のビット幅変更による差は、データと実行条件をそろえた高精度固定小数点の測定値と比較する。FPGA の資源使用量は合成で評価する。

関連ノートは [[hls4ml と層別設定]]、[[固定評価データ]]。
"""
