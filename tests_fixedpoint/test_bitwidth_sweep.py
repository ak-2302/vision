"""ビット幅掃引の設定と再開処理を検証する。"""

import json
from pathlib import Path
import sys

from benchmarks import prepare_bitwidth_sweep as prepare
from benchmarks import run_bitwidth_sweep as runner


def test_all_configs_match_original_scope():
    plan = runner.load_plan()
    assert len(plan) == 160
    for block in prepare.BLOCKS:
        template = json.loads((prepare.TEMPLATES / f"{block}.json").read_text())
        for width in prepare.WIDTHS:
            config, fields = prepare.build_config(block, width)
            stored = json.loads((prepare.OUTPUT / f"{block}_w{width}.json").read_text())
            assert config == stored
            if width == 16:
                assert config == template
            for field in fields:
                name, role = field.rsplit(".", 1)
                assert config["LayerName"][name]["Precision"][role] == (
                    f"ap_fixed<{width},{min(8, width)},AP_RND_CONV,AP_SAT>"
                )
    baseline = json.loads(prepare.BASE.read_text())
    for block in prepare.BLOCKS:
        assert prepare.build_config(block, 40)[0] == baseline


def test_runner_resume(tmp_path, monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        for suffix in (".json", ".md", ".images.csv", ".metadata.csv"):
            output.with_suffix(suffix).write_text("test")

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", [
        "runner", "--run-dir", str(tmp_path), "--blocks", "layer1_0", "--widths", "16", "8",
        "--torch-device", "cpu",
    ])
    assert runner.main() == 0
    assert len(calls) == 2
    assert runner.main() == 0
    assert len(calls) == 2
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "completed"
