"""16個の Bottleneck 設定を順番に評価し、進捗と実行時間を保存する。"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/hls4ml/resnet50_blockwise"
EXPERIMENT_DIR = ROOT / "obsidianvision/exp/exp1_resnet50_blockwise"
BLOCKS = [f"layer{stage}_{index}" for stage, count in enumerate((3, 4, 6, 3), 1) for index in range(count)]


def write_status(path, status):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torch-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit は0以上を指定してください")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = run_dir / "status.json"
        settings = {"limit": args.limit, "seed": args.seed, "torch_device": args.torch_device}
        status = {"settings": settings, "pid": os.getpid(), "blocks": {}, "state": "running"}
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status["settings"] != settings:
                parser.error("既存の実行条件と一致しません")
            status.update(pid=os.getpid(), state="running")
        write_status(status_path, status)
        for block in BLOCKS:
            if status["blocks"].get(block, {}).get("state") == "completed":
                continue
            started = datetime.now(timezone.utc).isoformat()
            start = time.monotonic()
            output = EXPERIMENT_DIR / block / f"{datetime.now(timezone.utc):%Y-%m-%d-%H-%M-%S-%f}-result.json"
            entry = {"state": "running", "started_at": started, "output": str(output.relative_to(ROOT))}
            status["blocks"][block] = entry
            write_status(status_path, status)
            print(f"開始 {block} {started}", flush=True)
            command = [
                sys.executable, str(ROOT / "benchmarks/run_hls4ml.py"),
                "--config", str(CONFIG_DIR / f"{block}.json"), "--limit", str(args.limit),
                "--seed", str(args.seed), "--torch-device", args.torch_device, "--output", str(output),
            ]
            environment = os.environ.copy()
            environment.setdefault("OMP_NUM_THREADS", "4")
            environment.setdefault("MKL_NUM_THREADS", "4")
            with (run_dir / f"{block}.log").open("a", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            entry.update(elapsed_seconds=time.monotonic() - start, exit_code=result.returncode,
                         finished_at=datetime.now(timezone.utc).isoformat())
            if result.returncode or not output.is_file() or not output.with_suffix(".md").is_file():
                entry["state"] = "failed"
                status["state"] = "failed"
                write_status(status_path, status)
                print(f"失敗 {block}", flush=True)
                return 1
            entry["state"] = "completed"
            write_status(status_path, status)
            print(f"完了 {block} {entry['elapsed_seconds']:.2f}s", flush=True)
        status["state"] = "completed"
        write_status(status_path, status)
        print("全16条件の評価が完了しました", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
