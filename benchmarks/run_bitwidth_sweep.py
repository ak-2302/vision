"""ResNet-50 の160条件を実行し、進捗・ログ・所要時間を保存する。"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.prepare_bitwidth_sweep import ROOT, OUTPUT, BLOCKS, WIDTHS

EXPERIMENT = ROOT / "obsidianvision/exp/exp2_resnet50_bitwidth_sweep"


def stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M-%S-%f")


def write_status(path, status):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def complete_files(output):
    return all(path.is_file() for path in (
        output, output.with_suffix(".md"), output.with_suffix(".images.csv"),
        output.with_suffix(".metadata.csv"),
    ))


def load_plan():
    """設定ハッシュと全160条件を検査する。"""
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    expected = {(block, width) for block in BLOCKS for width in WIDTHS}
    if len(manifest) != len(expected) or {(r["block"], r["width"]) for r in manifest} != expected:
        raise ValueError("manifest の条件が不足または重複しています")
    for row in manifest:
        path = ROOT / row["config"]
        if path != OUTPUT / f'{row["block"]}_w{row["width"]}.json':
            raise ValueError("設定パスが不正です")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"設定ハッシュが一致しません {path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="同時実行数（1〜16）")
    parser.add_argument("--limit", type=int, default=10, help="画像数、0 は全画像")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="matched-frequency")
    parser.add_argument("--torch-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--run-dir", type=Path, help="既存ディレクトリを指定すると同条件で再開する")
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=BLOCKS)
    parser.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    parser.add_argument("--dry-run", action="store_true", help="実行せず条件とハッシュを確認する")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or args.limit < 0:
        parser.error("workers は1〜16、limit は0以上を指定してください")
    if len(set(args.blocks)) != len(args.blocks) or len(set(args.widths)) != len(args.widths):
        parser.error("ブロックとビット幅の重複は指定できません")
    plan = [row for row in load_plan() if row["block"] in args.blocks and row["width"] in args.widths]
    if args.dry_run:
        print(f"{len(plan)} 条件の設定ハッシュを確認しました")
        return 0

    run_dir = args.run_dir.resolve() if args.run_dir else EXPERIMENT / stamp()
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"limit": args.limit, "seed": args.seed, "dataset": args.dataset,
                "torch_device": args.torch_device, "plan": [
                    {"block": row["block"], "width": row["width"], "sha256": row["sha256"]}
                    for row in plan]}
    with (run_dir / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = run_dir / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status["settings"] != settings:
                parser.error("再開時の実験条件が一致しません")
        else:
            status = {"settings": settings, "conditions": {}}
        status.update(state="running", pid=os.getpid(), workers=args.workers)
        mutex = threading.Lock()

        def evaluate(row):
            key = f'{row["block"]}_w{row["width"]}'
            with mutex:
                entry = status["conditions"].setdefault(key, {})
                if entry.get("state") == "completed" and complete_files(Path(entry["output"])):
                    return True
                output = run_dir / row["block"] / f'w{row["width"]}' / f"{stamp()}-result.json"
                output.parent.mkdir(parents=True, exist_ok=True)
                entry.update(state="running", output=str(output), started_at=stamp())
                write_status(status_path, status)
            command = [
                sys.executable, str(ROOT / "benchmarks/run_hls4ml.py"),
                "--config", str(ROOT / row["config"]), "--output", str(output),
                "--limit", str(args.limit), "--seed", str(args.seed),
                "--dataset", args.dataset, "--torch-device", args.torch_device,
            ]
            environment = os.environ.copy()
            environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VISION_HLS_BUILD_JOBS="1")
            start = time.monotonic()
            try:
                with output.with_suffix(".log").open("w") as log:
                    process = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                             stderr=subprocess.STDOUT)
                code = process.returncode
            except OSError as exc:
                code = -1
                with mutex:
                    entry["error"] = str(exc)
            success = code == 0 and complete_files(output)
            with mutex:
                entry.update(state="completed" if success else "failed", exit_code=code,
                             elapsed_seconds=time.monotonic() - start, finished_at=stamp())
                write_status(status_path, status)
                print(f'{key} {entry["state"]} {entry["elapsed_seconds"]:.2f}s', flush=True)
            return success

        write_status(status_path, status)
        print(f"実行先 {run_dir}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate, row) for row in plan]
            results = [future.result() for future in as_completed(futures)]
        status["state"] = "completed" if all(results) else "failed"
        write_status(status_path, status)
        return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
