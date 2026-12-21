"""インストール済み torchvision を読み込んで固定小数点実験を起動する。"""

import importlib
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    # [AI] リポジトリ直下の torchvision が wheel を隠すことを防ぐ。
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != ROOT]
    importlib.import_module("torchvision")
    sys.path.insert(0, str(ROOT))
    runpy.run_module("benchmarks.hls4ml_evaluate", run_name="__main__")


if __name__ == "__main__":
    main()
