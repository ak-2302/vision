"""画像ごとの logit 比較と CSV 保存に使用する評価関数。"""

import csv
import json
import math
from pathlib import Path

import numpy as np


def log_softmax(values):
    """最後の軸に対して安定な float64 log-softmax を計算する。"""
    values = np.asarray(values, dtype=np.float64)
    shifted = values - np.max(values)
    return shifted - np.log(np.exp(shifted).sum())


def image_metrics(reference, fixed, target):
    """同じ画像の logit から指標を計算する。KL は reference || fixed。"""
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    fixed = np.asarray(fixed, dtype=np.float64).reshape(-1)
    if reference.shape != fixed.shape or reference.size < 2:
        raise ValueError("logit の形状が不正です")
    if not np.isfinite(reference).all() or not np.isfinite(fixed).all():
        raise ValueError("logit に非有限値があります")
    if not 0 <= target < reference.size:
        raise ValueError("正解ラベルが範囲外です")
    ref_logp = log_softmax(reference)
    fixed_logp = log_softmax(fixed)
    difference = fixed - reference
    centered = difference - difference.mean()
    ref_top = np.argsort(-reference, kind="stable")[:5]
    fixed_top = np.argsort(-fixed, kind="stable")[:5]
    ref_margin = float(reference[ref_top[0]] - reference[ref_top[1]])
    fixed_margin = float(fixed[fixed_top[0]] - fixed[fixed_top[1]])
    ref_nll = float(-ref_logp[target])
    fixed_nll = float(-fixed_logp[target])
    return {
        "torch_top5": ref_top.tolist(),
        "hls_top5": fixed_top.tolist(),
        "torch_cross_entropy": ref_nll,
        "hls_cross_entropy": fixed_nll,
        "delta_nll": fixed_nll - ref_nll,
        "kl_divergence": max(0.0, float(np.sum(np.exp(ref_logp) * (ref_logp - fixed_logp)))),
        "logit_mse": float(np.mean(difference ** 2)),
        "logit_rmse": float(np.sqrt(np.mean(difference ** 2))),
        "centered_logit_rmse": float(np.sqrt(np.mean(centered ** 2))),
        "logit_mae": float(np.mean(np.abs(difference))),
        "logit_max_abs": float(np.max(np.abs(difference))),
        "torch_margin": ref_margin,
        "hls_margin": fixed_margin,
        "delta_margin": fixed_margin - ref_margin,
        "abs_delta_margin": abs(fixed_margin - ref_margin),
        "torch_top1_correct": int(ref_top[0] == target),
        "hls_top1_correct": int(fixed_top[0] == target),
        "torch_top5_correct": int(target in ref_top),
        "hls_top5_correct": int(target in fixed_top),
        "top1_agreement": int(ref_top[0] == fixed_top[0]),
    }


def summarize(rows):
    """画像平均と全 logit の RMSE を集計する。"""
    if not rows:
        raise ValueError("評価画像がありません")
    count = len(rows)
    keys = (
        "delta_nll", "kl_divergence", "centered_logit_rmse", "logit_mae",
        "torch_margin", "hls_margin", "delta_margin", "abs_delta_margin",
    )
    result = {key: sum(row[key] for row in rows) / count for key in keys}
    result["logit_rmse"] = math.sqrt(sum(row["logit_mse"] for row in rows) / count)
    result["logit_max_abs"] = max(row["logit_max_abs"] for row in rows)
    result["top1_agreement_percent"] = 100 * sum(row["top1_agreement"] for row in rows) / count
    result["metrics"] = {}
    for name in ("torch", "hls"):
        result["metrics"][name] = {
            "top1_percent": 100 * sum(row[f"{name}_top1_correct"] for row in rows) / count,
            "top5_percent": 100 * sum(row[f"{name}_top5_correct"] for row in rows) / count,
            "cross_entropy": sum(row[f"{name}_cross_entropy"] for row in rows) / count,
        }
    return result


def write_image_header(stream, classes):
    """画像別 CSV のヘッダーを出力し、行を書き込む writer を返す。"""
    fields = [
        "dataset_index", "image_path", "target", "torch_top5", "hls_top5",
        "torch_cross_entropy", "hls_cross_entropy", "delta_nll", "kl_divergence",
        "logit_mse", "logit_rmse", "centered_logit_rmse", "logit_mae", "logit_max_abs",
        "torch_margin", "hls_margin", "delta_margin", "abs_delta_margin",
        "torch_top1_correct", "hls_top1_correct", "torch_top5_correct", "hls_top5_correct",
        "top1_agreement", "torch_predict_seconds", "hls_predict_seconds",
    ]
    fields.extend(f"torch_logit_{index:04d}" for index in range(classes))
    fields.extend(f"hls_logit_{index:04d}" for index in range(classes))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer


def write_image_row(writer, row, reference, fixed):
    """画像の指標と両モデルの全 logit を同じ行に保存する。"""
    data = dict(row)
    for name in ("torch_top5", "hls_top5"):
        data[name] = json.dumps(data[name])
    for name, values in (("torch", reference), ("hls", fixed)):
        for index, value in enumerate(np.asarray(values).reshape(-1)):
            data[f"{name}_logit_{index:04d}"] = float(value)
    writer.writerow(data)


def write_metadata_csv(path, result, config):
    """実行条件と集計値、設定全体を CSV に保存する。"""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("key", "value_json"))
        for key, value in result.items():
            if key != "per_image":
                writer.writerow((key, json.dumps(value, ensure_ascii=False, allow_nan=False)))
        writer.writerow(("hls_config", json.dumps(config, ensure_ascii=False, allow_nan=False)))
