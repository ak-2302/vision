"""正解ラベル付き画像で ResNet-50 の分類精度を評価する。"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50


def load_class_indices(path):
    """folder -> index または ImageNet の index -> [wnid, name] を読む。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("クラス対応表は空でない JSON オブジェクトにしてください")
    if all(isinstance(value, int) and not isinstance(value, bool) for value in data.values()):
        mapping = data
    else:
        mapping = {}
        for index, entry in data.items():
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str):
                raise ValueError("対応表は folder -> index または index -> [wnid, name] が必要です")
            if entry[0] in mapping:
                raise ValueError("重複したクラス ID があります")
            mapping[entry[0]] = int(index)
    if any(not 0 <= value < 1000 for value in mapping.values()) or len(set(mapping.values())) != len(mapping):
        raise ValueError("クラス番号は 0〜999 の重複しない整数にしてください")
    return mapping


def evaluate(model, loader, device, class_indices):
    counts = torch.zeros(1000, dtype=torch.int64)
    correct = torch.zeros(1000, dtype=torch.int64)
    correct5 = 0
    loss_sum = 0.0
    lookup = torch.tensor(class_indices, dtype=torch.long, device=device)
    with torch.inference_mode():
        for images, folder_targets in loader:
            targets = lookup[folder_targets.to(device)]
            logits = model(images.to(device))
            if logits.ndim != 2 or logits.shape[1] != 1000:
                raise ValueError("モデル出力は N×1000 を想定しています")
            loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
            top5 = logits.topk(5, dim=1).indices
            hits = top5[:, 0].eq(targets)
            correct5 += top5.eq(targets[:, None]).any(dim=1).sum().item()
            targets_cpu = targets.cpu()
            counts += torch.bincount(targets_cpu, minlength=1000)
            correct += torch.bincount(targets_cpu[hits.cpu()], minlength=1000)
    total = counts.sum().item()
    if not total:
        raise ValueError("評価画像がありません")
    top1 = 100 * correct.sum().item() / total
    top5 = 100 * correct5 / total
    per_class = [
        {"index": i, "count": counts[i].item(), "correct": correct[i].item(),
         "accuracy_percent": 100 * correct[i].item() / counts[i].item()}
        for i in range(1000) if counts[i]
    ]
    return {
        "images": total,
        "top1_accuracy_percent": top1,
        "top5_accuracy_percent": top5,
        "top1_error_percent": 100 - top1,
        "top5_error_percent": 100 - top5,
        "cross_entropy": loss_sum / total,
        "macro_accuracy_percent": sum(item["accuracy_percent"] for item in per_class) / len(per_class),
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="クラス別サブフォルダを持つ画像ディレクトリ")
    parser.add_argument("--class-index", type=Path, required=True, help="クラスフォルダと ImageNet 番号の対応 JSON")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--weights", choices=["V1", "V2"], default="V2")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path, help="独自の ResNet-50 state_dict")
    group.add_argument("--random-weights", action="store_true", help="動作確認用の未学習モデル")
    parser.add_argument("--output", type=Path, help="結果 JSON の保存先")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size は 1 以上、workers は 0 以上にしてください")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available() or device == "mps" and not torch.backends.mps.is_available():
        parser.error(f"{device} を利用できません")
    weights = ResNet50_Weights.IMAGENET1K_V1 if args.weights == "V1" else ResNet50_Weights.IMAGENET1K_V2
    try:
        mapping = load_class_indices(args.class_index)
        dataset = ImageFolder(args.data, transform=weights.transforms())
        missing = set(dataset.classes) - set(mapping)
        if missing:
            raise ValueError(f"対応表にないフォルダがあります: {sorted(missing)[:10]}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    indices = [mapping[name] for name in dataset.classes]
    model = resnet50(weights=None if args.checkpoint or args.random_weights else weights)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False)
    result = evaluate(model, loader, device, indices)
    result.update({
        "model": "resnet50",
        "weights": str(args.checkpoint) if args.checkpoint else "random" if args.random_weights else weights.name,
        "preprocessing": weights.name,
        "device": device,
        "data": str(args.data),
        "class_index": str(args.class_index),
    })
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_class"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
