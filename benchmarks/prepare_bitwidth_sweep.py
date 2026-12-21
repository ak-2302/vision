"""既存のブロック別設定からビット幅の実験設定を生成・照合する。"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/hls4ml/resnet50_fixed_high.json"
TEMPLATES = ROOT / "configs/hls4ml/resnet50_blockwise"
OUTPUT = ROOT / "configs/hls4ml/resnet50_bitwidth_sweep"
BLOCKS = [f"layer{stage}_{index}" for stage, count in enumerate((3, 4, 6, 3), 1) for index in range(count)]
WIDTHS = (40, 36, 32, 28, 24, 20, 16, 12, 8, 4)


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def build_config(block, width):
    """旧16 bit設定で変更したフィールドだけを指定幅に置き換える。"""
    if block not in BLOCKS or width not in WIDTHS:
        raise ValueError("未知のブロックまたはビット幅です")
    base = json.loads(BASE.read_text())
    template = json.loads((TEMPLATES / f"{block}.json").read_text())
    changed = []
    for name, layer in base["LayerName"].items():
        old = layer.get("Precision", {})
        new = template["LayerName"][name].get("Precision", {})
        for role, value in new.items():
            if old.get(role) == value:
                continue
            if value != "ap_fixed<16,8,AP_RND_CONV,AP_SAT>":
                raise ValueError(f"想定外の変更 {block} {name} {role}")
            integer = min(8, width)
            old[role] = f"ap_fixed<{width},{integer},AP_RND_CONV,AP_SAT>"
            changed.append(f"{name}.{role}")
    if not changed:
        raise ValueError(f"変更対象がありません {block}")
    return base, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="生成済みファイルを照合する")
    args = parser.parse_args()
    manifest = []
    for block in BLOCKS:
        for width in WIDTHS:
            config, fields = build_config(block, width)
            data = encode_json(config)
            path = OUTPUT / f"{block}_w{width}.json"
            if args.check:
                if not path.is_file() or path.read_bytes() != data:
                    raise SystemExit(f"設定が一致しません {path}")
            else:
                if path.exists() and path.read_bytes() != data:
                    raise SystemExit(f"既存設定を上書きできません {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            manifest.append({
                "block": block, "width": width, "integer": min(8, width),
                "fractional": width - min(8, width), "config": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(data).hexdigest(), "changed_fields": fields,
            })
    data = encode_json(manifest)
    path = OUTPUT / "manifest.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("manifest が一致しません")
    else:
        if path.exists() and path.read_bytes() != data:
            raise SystemExit("既存 manifest を上書きできません")
        path.write_bytes(data)
    print(f"{len(manifest)} 条件を{'照合' if args.check else '生成'}しました")


if __name__ == "__main__":
    main()
