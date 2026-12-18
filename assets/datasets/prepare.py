"""固定した ImageNetV2 アーカイブを取得・検証・展開する。"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def source_url(registry, entry):
    return f"{registry['repository']}/resolve/{registry['revision']}/{entry['archive']}"


def tree_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        relative = path.relative_to(directory).as_posix()
        with path.open("rb") as stream:
            file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{relative}\0{file_hash}\n".encode())
    return digest.hexdigest()


def verify_tree(name, registry):
    directory = DATA / name
    if not directory.is_dir() or tree_digest(directory) != registry["datasets"][name]["tree_sha256"]:
        raise ValueError(f"{directory} の展開済みファイルが固定版と一致しません")


def prepare(name, registry):
    entry = registry["datasets"][name]
    archive = DATA / entry["archive"]
    if not archive.exists():
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(archive), source_url(registry, entry)],
            check=True,
        )
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"] or archive.stat().st_size != entry["bytes"]:
        raise ValueError(f"{archive} のチェックサムまたはサイズが一致しません")
    destination = DATA / name
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=DATA) as temporary:
            with tarfile.open(archive) as tar:
                tar.extractall(temporary, filter="data")
            roots = list(Path(temporary).iterdir())
            if len(roots) != 1 or not roots[0].is_dir():
                raise ValueError("アーカイブのルート構造が想定と異なります")
            shutil.move(str(roots[0]), destination)
    classes = [p for p in destination.iterdir() if p.is_dir()]
    if {p.name for p in classes} != {str(i) for i in range(1000)}:
        raise ValueError(f"{destination} のクラス構成が不正です")
    count = sum(1 for p in classes for image in p.iterdir() if image.is_file())
    if count != 10000:
        raise ValueError(f"{destination} の画像数が不正です: {count}")
    verify_tree(name, registry)
    mapping = DATA / "class_index.json"
    mapping.write_text(json.dumps({str(i): i for i in range(1000)}, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: SHA-256 verified, {len(classes)} classes, {count} images", flush=True)


def main():
    registry = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(registry["datasets"]), help="省略時は全種類")
    parser.add_argument("--verify-only", action="store_true", help="展開済みファイルのハッシュを確認")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    for name in [args.dataset] if args.dataset else registry["datasets"]:
        if args.verify_only:
            verify_tree(name, registry)
            print(f"{name}: tree SHA-256 verified")
        else:
            prepare(name, registry)


if __name__ == "__main__":
    main()
