"""ResNet-50 の推論時間と分類結果を測定する。"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="入力画像。省略時は固定乱数を使用")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--random-weights", action="store_true", help="重みのダウンロードを省略")
    parser.add_argument("--output", type=Path, help="測定結果の JSON 保存先")
    args = parser.parse_args()
    if args.batch_size < 1 or args.warmup < 0 or args.runs < 1:
        parser.error("batch-size と runs は 1 以上、warmup は 0 以上にしてください")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA を利用できません")
    if device_name == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS を利用できません")
    device = torch.device(device_name)
    torch.manual_seed(0)
    preset = ResNet50_Weights.DEFAULT
    weights = None if args.random_weights else preset
    model = resnet50(weights=weights).eval().to(device)
    if args.image:
        with Image.open(args.image) as image:
            sample = preset.transforms()(image.convert("RGB"))
        inputs = sample.unsqueeze(0).repeat(args.batch_size, 1, 1, 1)
    else:
        inputs = torch.randn(args.batch_size, 3, 224, 224)
    inputs = inputs.to(device)
    times = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(inputs)
        synchronize(device)
        for _ in range(args.runs):
            start = time.perf_counter()
            logits = model(inputs)
            synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
        probabilities, indices = logits[0].softmax(0).topk(5)
        top5 = [
            {"class": preset.meta["categories"][index], "probability": probability}
            for index, probability in zip(indices.cpu().tolist(), probabilities.cpu().tolist())
        ]

    result = {
        "model": "resnet50",
        "weights": "random" if weights is None else weights.name,
        "device": device_name,
        "torch_version": torch.__version__,
        "input": str(args.image) if args.image else "seeded_random",
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "runs": args.runs,
        "latency_ms": {
            "mean": statistics.mean(times),
            "median": statistics.median(times),
            "min": min(times),
            "max": max(times),
        },
        "top5_first_image": top5,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
