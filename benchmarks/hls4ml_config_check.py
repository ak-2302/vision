"""ResNet-50 のブロック内 Conv に異なる hls4ml 型を適用して確認する。"""

import tempfile

import hls4ml
import torch
from torchvision.models import resnet50


def main():
    model = resnet50(weights=None).eval()
    # [AI] 224×224 入力での最終特徴マップは 7×7。
    model.avgpool = torch.nn.AvgPool2d(7)
    config = hls4ml.utils.config_from_pytorch_model(
        model, input_shape=(3, 224, 224), granularity="name", backend="Vitis"
    )
    config["InputShape"] = (3, 224, 224)
    expected = {"layer1_0_conv1": "ap_fixed<12,4>", "layer1_1_conv1": "ap_fixed<8,4>"}
    for name, precision in expected.items():
        config["LayerName"][name]["Precision"]["weight"] = precision

    with tempfile.TemporaryDirectory() as directory:
        graph = hls4ml.converters.convert_from_pytorch_model(
            model, output_dir=directory, backend="Vitis", hls_config=config
        )
        actual = {
            layer.name: layer.get_attr("weight_t").precision.definition_cpp()
            for layer in graph.get_layers() if layer.name in expected
        }
        if actual != expected:
            raise AssertionError(f"型が一致しません: {actual}")
    print(f"hls4ml {hls4ml.__version__}: {len(config['LayerName'])} entries")
    for name, precision in actual.items():
        print(f"{name}: {precision}")


if __name__ == "__main__":
    main()
