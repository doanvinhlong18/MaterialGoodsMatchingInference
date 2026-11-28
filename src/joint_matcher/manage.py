"""Local bundle verification/import and a fabricated real-checkpoint smoke check."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["verify", "import", "smoke"])
    parser.add_argument("--directory", type=Path, default=ROOT / "models" / "mmbert_joint_full")
    parser.add_argument("--source-directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "import":
        if args.source_directory is None:
            parser.error("import requires --source-directory")
        manifest = json.loads((directory / "model-manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            source = args.source_directory / name
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected["sha256"]:
                raise ValueError(f"Source hash mismatch: {name}")
            target = directory / name
            if target.exists():
                with target.open("rb") as stream:
                    existing = hashlib.file_digest(stream, "sha256").hexdigest()
                if existing != digest:
                    raise ValueError(f"Existing model file differs: {name}")
            else:
                partial = target.with_suffix(target.suffix + ".partial")
                shutil.copyfile(source, partial)
                with partial.open("rb") as stream:
                    copied = hashlib.file_digest(stream, "sha256").hexdigest()
                if copied != digest:
                    raise ValueError(f"Copied model file differs: {name}")
                partial.rename(target)
    from .model import verify_bundle
    manifest = verify_bundle(directory)
    if args.command != "smoke":
        print(json.dumps({"verified": True, "model_id": manifest["model_id"]}))
        return
    from .contract import Group
    from .engine import Engine
    group = Group.model_validate({
        "query_id": "smoke", "query": {"name": "Bút bi xanh 0.5mm"},
        "candidates": [{"id": str(i), "name": name, "unit": unit} for i, (name, unit) in enumerate([
            ("Bút bi xanh 0.5mm", "cái"), ("Bút bi đỏ 0.5mm", "cái"), ("Giấy a4", "ram"),
            ("Thước kẻ 20cm", "cái"), ("Bút chì 2b", "cái"),
        ])],
    })
    started = time.perf_counter()
    engine = Engine(directory)
    load_seconds = time.perf_counter() - started
    records = []
    for _ in range(3):
        started = time.perf_counter()
        output = engine.predict([group], time.monotonic() + 30)[0]
        records.append(round((time.perf_counter() - started) * 1000, 2))
    print(json.dumps({"load_seconds": load_seconds, "forward_ms": records, "result": output}))


if __name__ == "__main__":
    main()
