"""16個の Bottleneck 設定を順番に評価し、進捗と実行時間を保存する。"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
import subprocess
import sys
import threading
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
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torch-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > len(BLOCKS):
        parser.error("workers は1〜16を指定してください")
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
        status_lock = threading.Lock()

        def evaluate_block(block, output, entry):
            with status_lock:
                entry.update(state="running", started_at=datetime.now(timezone.utc).isoformat())
                write_status(status_path, status)
            command = [
                sys.executable, str(ROOT / "benchmarks/run_hls4ml.py"),
                "--config", str(CONFIG_DIR / f"{block}.json"), "--limit", str(args.limit),
                "--seed", str(args.seed), "--torch-device", args.torch_device, "--output", str(output),
            ]
            environment = os.environ.copy()
            environment["OMP_NUM_THREADS"] = "1"
            environment["MKL_NUM_THREADS"] = "1"
            environment["VISION_HLS_BUILD_JOBS"] = "1"
            start = time.monotonic()
            with (run_dir / f"{block}.log").open("a", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            return result.returncode, time.monotonic() - start

        status["workers"] = args.workers
        failed = False
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for block in BLOCKS:
                if status["blocks"].get(block, {}).get("state") == "completed":
                    continue
                output = EXPERIMENT_DIR / block / f"{datetime.now(timezone.utc):%Y-%m-%d-%H-%M-%S-%f}-result.json"
                entry = {"state": "queued", "output": str(output.relative_to(ROOT))}
                status["blocks"][block] = entry
                futures[block] = (output, entry)
            futures = {
                pool.submit(evaluate_block, block, output, entry): (block, output, entry)
                for block, (output, entry) in futures.items()
            }
            for future in as_completed(futures):
                block, output, entry = futures[future]
                code, elapsed = future.result()
                entry.update(elapsed_seconds=elapsed, exit_code=code,
                             finished_at=datetime.now(timezone.utc).isoformat())
                if code or not all(path.is_file() for path in (
                    output, output.with_suffix(".md"), output.with_suffix(".images.csv"),
                    output.with_suffix(".metadata.csv"))):
                    entry["state"] = "failed"
                    failed = True
                else:
                    entry["state"] = "completed"
                with status_lock:
                    write_status(status_path, status)
                print(f"{entry['state']} {block} {elapsed:.2f}s", flush=True)
        if failed:
            status["state"] = "failed"
            write_status(status_path, status)
            return 1
        status["state"] = "completed"
        write_status(status_path, status)
        print("全16条件の評価が完了しました", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
