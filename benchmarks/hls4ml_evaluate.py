"""hls4ml C++ 数値シミュレーションを PyTorch FP32 と比較する。"""

import argparse
import hashlib
import json
import platform
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import hls4ml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50

from assets.datasets.prepare import DATA, ROOT as ASSET_ROOT, verify_tree
from benchmarks.hls4ml_report import render_report
from benchmarks.hls4ml_sim_compat import prepare_simulation

ROOT = Path(__file__).resolve().parents[1]
BLOCK_CONFIG_DIR = ROOT / "configs/hls4ml/resnet50_blockwise"
BLOCK_EXPERIMENT_DIR = ROOT / "obsidianvision/exp/exp1_resnet50_blockwise"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hls4ml/resnet50_fixed_high.json")
    parser.add_argument("--dataset", default="matched-frequency")
    parser.add_argument("--limit", type=int, default=10, help="0 は全画像")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torch-device", choices=("cpu", "cuda"), default="cpu", help="FP32 比較モデルの実行先")
    parser.add_argument("--output", type=Path, help="ブロック別設定では既定の保存先を使用できます")
    args = parser.parse_args()
    started_at = datetime.now(timezone.utc)
    is_block = args.config.resolve().parent == BLOCK_CONFIG_DIR
    block = args.config.stem
    if args.output is None:
        if not is_block:
            parser.error("ブロック別設定以外では --output を指定してください")
        stamp = started_at.strftime("%Y-%m-%d-%H-%M-%S-%f")
        args.output = BLOCK_EXPERIMENT_DIR / block / f"{stamp}-result.json"
    if is_block:
        report_path = args.output.with_suffix(".md")
        if args.output.resolve() == report_path.resolve():
            parser.error("結果のファイル名には .md 以外の拡張子を使用してください")
    registry = json.loads((ASSET_ROOT / "registry.json").read_text(encoding="utf-8"))
    if args.dataset not in registry["datasets"] or args.limit < 0:
        parser.error("dataset または limit が不正です")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    precisions = [config["Model"]["Precision"]["default"]]
    for layer in config["LayerName"].values():
        for name, precision in layer.get("Precision", {}).items():
            if name in ("result", "weight", "bias", "scale", "accum"):
                precisions.append(precision)
    if any(not isinstance(value, str) or not value.startswith("ap_fixed<") for value in precisions):
        parser.error("この評価には全演算の ap_fixed 設定を指定してください")
    verify_tree(args.dataset, registry)
    config["InputShape"] = tuple(config["InputShape"])
    if config["InputShape"] != (3, 224, 224):
        parser.error("入力形状は 3×224×224 にしてください")

    weights = ResNet50_Weights.IMAGENET1K_V2
    dataset = ImageFolder(DATA / args.dataset, transform=weights.transforms())
    labels = [int(name) for name in dataset.classes]
    if set(labels) != set(range(1000)):
        raise ValueError("ImageNet クラス番号が不正です")
    indices = list(range(len(dataset)))
    if args.limit:
        indices = random.Random(args.seed).sample(indices, min(args.limit, len(indices)))
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False)
    if args.torch_device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA が利用できません")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    baseline = resnet50(weights=weights).eval().to(args.torch_device)
    source = resnet50(weights=weights).eval()
    source.avgpool = torch.nn.AvgPool2d(7)

    with tempfile.TemporaryDirectory(prefix="vision-hls4ml-") as directory:
        print("hls4ml グラフ変換", flush=True)
        graph = hls4ml.converters.convert_from_pytorch_model(
            source, output_dir=directory, backend="Vitis", hls_config=config
        )
        print("C++ コンパイル開始", flush=True)
        start = time.perf_counter()
        graph.write()
        prepare_simulation(directory)
        # [AI] compile() は再生成するため、hls4ml 1.3.1 のコンパイル段階を直接実行する。
        graph._compile()
        compile_seconds = time.perf_counter() - start
        print(f"C++ コンパイル完了 {compile_seconds:.2f}s", flush=True)
        rows = []
        with torch.inference_mode():
            for index, (images, folders) in zip(indices, loader):
                target = torch.tensor([labels[folders.item()]])
                fp = baseline(images.to(args.torch_device)).cpu()
                start = time.perf_counter()
                prediction = graph.predict(np.ascontiguousarray(images.numpy(), dtype=np.float32))
                predict_seconds = time.perf_counter() - start
                hls = torch.from_numpy(np.asarray(prediction).reshape(1, 1000)).double()
                if not torch.isfinite(hls).all():
                    raise ValueError("hls4ml 出力に非有限値があります")
                diff = (fp.double() - hls).abs()
                fp_top = fp.topk(5, dim=1).indices[0].tolist()
                hls_top = hls.topk(5, dim=1).indices[0].tolist()
                rows.append({
                    "dataset_index": index, "target": target.item(),
                    "torch_top5": fp_top, "hls_top5": hls_top,
                    "torch_cross_entropy": F.cross_entropy(fp.double(), target).item(),
                    "hls_cross_entropy": F.cross_entropy(hls, target).item(),
                    "logit_mae": diff.mean().item(), "logit_max_abs": diff.max().item(),
                    "hls_predict_seconds": predict_seconds,
                })
                print(f"評価済み {len(rows)}/{len(indices)}", flush=True)

    if not rows:
        raise ValueError("評価画像がありません")
    count = len(rows)
    metrics = {}
    for name in ("torch", "hls"):
        metrics[name] = {
            "top1_percent": 100 * sum(r[f"{name}_top5"][0] == r["target"] for r in rows) / count,
            "top5_percent": 100 * sum(r["target"] in r[f"{name}_top5"] for r in rows) / count,
            "cross_entropy": sum(r[f"{name}_cross_entropy"] for r in rows) / count,
        }
    try:
        config_path = str(args.config.resolve().relative_to(ROOT))
    except ValueError:
        config_path = str(args.config)
    result = {
        "experiment": "hls4ml_cpp_simulation", "config": config_path,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256(args.config), "weights": weights.name,
        "dataset": args.dataset, "dataset_tree_sha256": registry["datasets"][args.dataset]["tree_sha256"],
        "seed": args.seed, "images": count, "platform": platform.platform(),
        "torch_version": torch.__version__, "hls4ml_version": hls4ml.__version__,
        "torch_device": args.torch_device,
        "backend": "Vitis", "simulation_compatibility_patch": True, "cpp_optimization": "-O2",
        "compile_seconds": compile_seconds, "metrics": metrics,
        "top1_agreement_percent": 100 * sum(r["torch_top5"][0] == r["hls_top5"][0] for r in rows) / count,
        "logit_mae": sum(r["logit_mae"] for r in rows) / count,
        "logit_max_abs": max(r["logit_max_abs"] for r in rows),
        "per_image": rows,
    }
    if is_block:
        report = render_report(block, result, args.output, report_path)
        args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if is_block:
        report_path.write_text(report, encoding="utf-8")
        print(f"レポートを保存しました {report_path}")
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
