"""指標に割り当てた固定データで ResNet-50 を評価する。"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "datasets"


def main():
    registry = json.loads((ASSETS / "registry.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=["all", *registry["metrics"]], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights", choices=["V1", "V2"], default="V2")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = registry["metrics"] if args.metric == "all" else {args.metric: registry["metrics"][args.metric]}
    results = {}
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        mapping = temporary / "class_index.json"
        mapping.write_text(json.dumps({str(i): i for i in range(1000)}), encoding="utf-8")
        for name in dict.fromkeys(metrics.values()):
            subprocess.run(
                [sys.executable, str(ASSETS / "prepare.py"), "--verify-only", "--dataset", name], check=True
            )
            output = temporary / "result.json"
            command = [
                sys.executable, str(ROOT / "benchmarks" / "resnet50_accuracy.py"),
                "--data", str(ASSETS / "data" / name), "--class-index", str(mapping),
                "--device", args.device, "--batch-size", str(args.batch_size),
                "--weights", args.weights, "--output", str(output),
            ]
            if args.checkpoint:
                command.extend(["--checkpoint", str(args.checkpoint.resolve())])
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            evaluation = json.loads(output.read_text(encoding="utf-8"))
            entry = registry["datasets"][name]
            provenance = {
                "dataset": name,
                "revision": registry["revision"],
                "source": f"{registry['repository']}/resolve/{registry['revision']}/{entry['archive']}",
                "archive_sha256": entry["sha256"],
                "tree_sha256": entry["tree_sha256"],
                "images": evaluation["images"],
                "weights": evaluation["weights"],
                "preprocessing": evaluation["preprocessing"],
                "device": evaluation["device"],
            }
            for metric, dataset in metrics.items():
                if dataset == name:
                    keys = {
                        "top1": ["top1_accuracy_percent", "top1_error_percent"],
                        "top5": ["top5_accuracy_percent", "top5_error_percent"],
                        "cross_entropy": ["cross_entropy"],
                        "per_class": ["per_class", "macro_accuracy_percent"],
                    }[metric]
                    results[metric] = {"provenance": provenance, "values": {key: evaluation[key] for key in keys}}
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"保存先: {args.output}")


if __name__ == "__main__":
    main()
