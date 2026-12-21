"""HLS 評価の保存経路を小さな代替モデルで検証する。"""

import csv
import json
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("hls4ml")
from benchmarks import hls4ml_evaluate as evaluate


def test_evaluation_writes_report_and_csv(tmp_path, monkeypatch):
    class Dataset:
        classes = [str(i) for i in range(1000)]
        samples = [(str(evaluate.DATA / "matched-frequency/0/example.jpg"), 0)]

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return torch.zeros(3, 224, 224), 0

    class Model(torch.nn.Module):
        def forward(self, images):
            return torch.arange(1000, dtype=torch.float32).reshape(1, 1000)

    class Graph:
        def write(self):
            pass

        def _compile(self):
            pass

        def predict(self, images):
            return np.arange(1000, dtype=np.float32).reshape(1, 1000) + 1

    monkeypatch.setattr(evaluate, "ImageFolder", lambda *args, **kwargs: Dataset())
    monkeypatch.setattr(evaluate, "resnet50", lambda **kwargs: Model())
    monkeypatch.setattr(evaluate, "verify_tree", lambda *args: None)
    monkeypatch.setattr(evaluate, "prepare_simulation", lambda *args: None)
    monkeypatch.setattr(evaluate.hls4ml.converters, "convert_from_pytorch_model", lambda *args, **kwargs: Graph())
    output = tmp_path / "result.json"
    config = evaluate.BLOCK_CONFIG_DIR / "layer1_0.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--config", str(config), "--limit", "1", "--output", str(output)])
    evaluate.main()
    result = json.loads(output.read_text())
    assert result["kl_divergence"] == pytest.approx(0, abs=1e-12)
    assert result["logit_rmse"] == 1
    with (tmp_path / result["images_csv"]).open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["hls_logit_0999"]) == 1000
    assert "KL divergence" in output.with_suffix(".md").read_text()
    assert (tmp_path / result["metadata_csv"]).is_file()
