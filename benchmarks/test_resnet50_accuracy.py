import json

import pytest
import torch
import torch.nn.functional as F

from resnet50_accuracy import evaluate, load_class_indices


def test_metrics():
    logits = torch.zeros(3, 1000)
    logits[0, 10] = 5
    logits[1, 20] = 5
    logits[1, 21] = 4
    logits[2, 30] = 5
    logits[2, 40] = -10
    targets = torch.tensor([10, 21, 40])
    loader = [(logits[:2], torch.tensor([0, 1])), (logits[2:], torch.tensor([2]))]
    result = evaluate(torch.nn.Identity(), loader, "cpu", targets.tolist())
    assert result["images"] == 3
    assert result["top1_accuracy_percent"] == pytest.approx(100 / 3)
    assert result["top5_accuracy_percent"] == pytest.approx(200 / 3)
    assert result["cross_entropy"] == pytest.approx(F.cross_entropy(logits, targets).item())
    assert result["macro_accuracy_percent"] == pytest.approx(100 / 3)


def test_mapping(tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"10": ["n123", "example"]}))
    assert load_class_indices(path) == {"n123": 10}
    path.write_text(json.dumps({"a": 1, "b": 1}))
    with pytest.raises(ValueError):
        load_class_indices(path)
