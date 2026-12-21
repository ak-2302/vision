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
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50

from assets.datasets.prepare import DATA, ROOT as ASSET_ROOT, verify_tree
from benchmarks.hls4ml_report import render_report
from benchmarks.logit_metrics import (image_metrics, summarize, write_image_header,
                                     write_image_row, write_metadata_csv)
from benchmarks.hls4ml_sim_compat import prepare_simulation
from benchmarks.prepare_bitwidth_sweep import OUTPUT as SWEEP_CONFIG_DIR, BLOCKS as SWEEP_BLOCKS, WIDTHS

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
    is_sweep = args.config.resolve().parent == SWEEP_CONFIG_DIR
    if is_sweep:
        block, separator, width = args.config.stem.rpartition("_w")
        if not separator or block not in SWEEP_BLOCKS or width not in {str(w) for w in WIDTHS}:
            parser.error("ビット幅設定のファイル名が不正です")
        is_block = True
    if args.output is None:
        if not is_block:
            parser.error("ブロック別設定以外では --output を指定してください")
        stamp = started_at.strftime("%Y-%m-%d-%H-%M-%S-%f")
        if is_sweep:
            args.output = ROOT / "obsidianvision/exp/exp2_resnet50_bitwidth_sweep" / block / f"w{width}" / f"{stamp}-result.json"
        else:
            args.output = BLOCK_EXPERIMENT_DIR / block / f"{stamp}-result.json"
    if args.output.suffix != ".json":
        parser.error("結果のファイル名には .json を指定してください")
    report_path = args.output.with_suffix(".md")
    images_path = args.output.with_suffix(".images.csv")
    metadata_path = args.output.with_suffix(".metadata.csv")
    temporary_csv = images_path.with_suffix(".csv.tmp")
    if any(path.exists() for path in (args.output, report_path, images_path, metadata_path, temporary_csv)):
        parser.error("出力先に既存の結果があります。新しいファイル名を指定してください")
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
        with torch.inference_mode(), temporary_csv.open("x", encoding="utf-8", newline="") as stream:
            writer = write_image_header(stream, 1000)
            for index, (images, folders) in zip(indices, loader):
                target = labels[folders.item()]
                if args.torch_device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                fp = baseline(images.to(args.torch_device)).cpu()
                torch_seconds = time.perf_counter() - start
                start = time.perf_counter()
                prediction = graph.predict(np.ascontiguousarray(images.numpy(), dtype=np.float32))
                predict_seconds = time.perf_counter() - start
                reference = fp.numpy().reshape(1000)
                fixed = np.asarray(prediction).reshape(1000)
                row = image_metrics(reference, fixed, target)
                row.update(dataset_index=index, image_path=str(Path(dataset.samples[index][0]).relative_to(DATA)),
                           target=target, torch_predict_seconds=torch_seconds,
                           hls_predict_seconds=predict_seconds)
                write_image_row(writer, row, reference, fixed)
                rows.append(row)
                print(f"評価済み {len(rows)}/{len(indices)}", flush=True)
        temporary_csv.replace(images_path)

    if not rows:
        raise ValueError("評価画像がありません")
    count = len(rows)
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
        "compile_seconds": compile_seconds,
        **summarize(rows),
        "images_csv": images_path.name, "metadata_csv": metadata_path.name,
        "per_image": rows,
    }
    report = render_report(block, result, args.output, report_path, is_block=is_block)
    write_metadata_csv(metadata_path, result, config)
    report_path.write_text(report, encoding="utf-8")

    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"レポートを保存しました {report_path}")
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
