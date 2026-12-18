"""ResNet-50 の層別 hls4ml JSON を読み込み、内部グラフを確認する。"""

import argparse
import json
import tempfile
from pathlib import Path

import hls4ml
import torch
from torchvision.models import resnet50


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/hls4ml/resnet50.json"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["InputShape"] = tuple(config["InputShape"])
    model = resnet50(weights=None).eval()
    # 224×224 入力での最終特徴マップは 7×7。
    model.avgpool = torch.nn.AvgPool2d(7)

    with tempfile.TemporaryDirectory() as directory:
        graph = hls4ml.converters.convert_from_pytorch_model(
            model, output_dir=directory, backend="Vitis", hls_config=config
        )
        backend = hls4ml.backends.get_backend("Vitis")
        expected = {
            name: str(backend.convert_precision_string(entry["Precision"]["weight"]))
            for name, entry in config["LayerName"].items()
            if "weight" in entry.get("Precision", {}) and entry["Precision"]["weight"] != "auto"
        }
        actual = {
            layer.name: str(layer.get_attr("weight_t").precision)
            for layer in graph.get_layers() if layer.name in expected
        }
        if actual != expected:
            differences = {name: (value, actual.get(name)) for name, value in expected.items()
                           if actual.get(name) != value}
            raise AssertionError(f"重み型が一致しません: {differences}")
    print(f"hls4ml {hls4ml.__version__}: {len(config['LayerName'])} entries, {len(actual)} weight types verified")


if __name__ == "__main__":
    main()
