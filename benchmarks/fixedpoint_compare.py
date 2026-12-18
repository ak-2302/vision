"""固定小数点 ResNet-50 と FP32 を同じ画像で比較する。"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50

from assets.datasets.prepare import ROOT as ASSET_ROOT, DATA, verify_tree
from vision_fixedpoint import FixedFormat, FixedResNet50


def main():
    registry = json.loads((ASSET_ROOT / "registry.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(registry["datasets"]), default="matched-frequency")
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--fractional-bits", type=int, default=10)
    parser.add_argument("--accumulator-bits", type=int, default=64)
    parser.add_argument("--limit", type=int, default=10, help="0 は全画像")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    fmt = FixedFormat(args.bits, args.fractional_bits, args.accumulator_bits)
    verify_tree(args.dataset, registry)
    weights = ResNet50_Weights.IMAGENET1K_V2
    dataset = ImageFolder(DATA / args.dataset, transform=weights.transforms())
    labels = [int(name) for name in dataset.classes]
    if set(labels) != set(range(1000)):
        raise ValueError("expected numeric ImageNet class folders")
    if args.limit:
        indices = random.Random(args.seed).sample(range(len(dataset)), min(args.limit, len(dataset)))
        dataset = Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    baseline = resnet50(weights=weights).eval()
    fixed = FixedResNet50(baseline, fmt).eval()
    totals = {"fp32": [0, 0, 0.0], "fixed": [0, 0, 0.0]}
    agreement = 0
    error_sum = 0.0
    error_max = 0.0
    count = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for images, folder_ids in loader:
            targets = torch.tensor([labels[i] for i in folder_ids.tolist()])
            fp = baseline(images)
            fx = fmt.dequantize(fixed(fmt.quantize(images)))
            for name, logits in (("fp32", fp), ("fixed", fx)):
                top = logits.topk(5, dim=1).indices
                totals[name][0] += int(top[:, 0].eq(targets).sum())
                totals[name][1] += int(top.eq(targets[:, None]).any(dim=1).sum())
                totals[name][2] += F.cross_entropy(logits, targets, reduction="sum").item()
            agreement += int(fp.argmax(1).eq(fx.argmax(1)).sum())
            error = (fp - fx).abs()
            error_sum += error.sum().item()
            error_max = max(error_max, error.max().item())
            count += len(targets)
            print(f"評価済み {count}/{len(dataset)}", flush=True)
    result = {
        "dataset": args.dataset,
        "dataset_tree_sha256": registry["datasets"][args.dataset]["tree_sha256"],
        "weights": weights.name,
        "bits": fmt.bits,
        "fractional_bits": fmt.fractional_bits,
        "accumulator_bits": fmt.accumulator_bits,
        "rounding": "nearest_even",
        "overflow": "saturate_after_dot_product_and_at_layer_output; int64 intermediate",
        "seed": args.seed,
        "images": count,
        "device": "cpu",
        "torch_version": torch.__version__,
        "metrics": {
            name: {"top1_percent": 100 * v[0] / count, "top5_percent": 100 * v[1] / count,
                   "cross_entropy": v[2] / count}
            for name, v in totals.items()
        },
        "top1_agreement_percent": 100 * agreement / count,
        "logit_mae": error_sum / (count * 1000),
        "logit_max_abs_error": error_max,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
