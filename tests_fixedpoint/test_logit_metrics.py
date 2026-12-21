"""logit 指標と CSV 出力を検証する。"""

import csv
import io
import json

import numpy as np
import pytest

from benchmarks.logit_metrics import (
    image_metrics, summarize, write_image_header, write_image_row, write_metadata_csv,
)


def test_identical_and_shifted_logits():
    reference = np.array([3., 2., 1., 0., -1., -2.])
    same = image_metrics(reference, reference, 0)
    assert same["kl_divergence"] == pytest.approx(0)
    assert same["logit_rmse"] == 0
    assert same["delta_nll"] == 0
    shifted = image_metrics(reference, reference + 7, 0)
    assert shifted["kl_divergence"] == pytest.approx(0, abs=1e-14)
    assert shifted["centered_logit_rmse"] == 0
    assert shifted["logit_rmse"] == 7
    assert shifted["delta_margin"] == 0


def test_changed_distribution_and_summary():
    row = image_metrics([3., 2., 1., 0., -1.], [2., 3., 1., 0., -1.], 0)
    assert row["kl_divergence"] > 0
    assert row["delta_nll"] == pytest.approx(1)
    assert row["delta_margin"] == 0
    assert row["top1_agreement"] == 0
    result = summarize([row])
    assert result["metrics"]["torch"]["top1_percent"] == 100
    assert result["metrics"]["hls"]["top1_percent"] == 0
    assert result["logit_rmse"] == pytest.approx(np.sqrt(0.4))


def test_csv_roundtrip(tmp_path):
    reference = [3., 2., 1., 0., -1.]
    fixed = [2., 3., 1., 0., -1.]
    row = image_metrics(reference, fixed, 0)
    row.update(dataset_index=4, image_path="sample.jpg", target=0,
               torch_predict_seconds=0.1, hls_predict_seconds=0.2)
    stream = io.StringIO(newline="")
    writer = write_image_header(stream, 5)
    write_image_row(writer, row, reference, fixed)
    stream.seek(0)
    saved = next(csv.DictReader(stream))
    assert float(saved["hls_logit_0001"]) == 3
    assert json.loads(saved["torch_top5"])[0] == 0
    path = tmp_path / "metadata.csv"
    write_metadata_csv(path, summarize([row]), {"width": 16})
    with path.open() as stream:
        metadata = {row["key"]: json.loads(row["value_json"]) for row in csv.DictReader(stream)}
    assert metadata["hls_config"]["width"] == 16


@pytest.mark.parametrize("reference,fixed,target", [
    ([1, 2], [1], 0), ([1, float("nan")], [1, 2], 0), ([1, 2], [1, 2], 2),
])
def test_invalid_inputs(reference, fixed, target):
    with pytest.raises(ValueError):
        image_metrics(reference, fixed, target)
