#!/usr/bin/env python3
"""Build first-frame per-object manifest from a prepared HUMOTO sample."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sample_root = a.input_root / "humoto_input" / a.sample
    metadata_path = sample_root / "humoto_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    dynamic = sorted(metadata.get("dynamic_parts", []), key=lambda x: int(x["index"]))
    static = sorted(metadata.get("static_parts", []), key=lambda x: int(x["index"]))
    if not dynamic or not static:
        raise ValueError(f"Need dynamic and static objects for SAM3D conditioning: {metadata_path}")
    ordered = dynamic + static
    names = [str(x["name"]) for x in ordered]
    if len(set(names)) != len(names):
        raise ValueError(f"Object node names must be unique: {names}")
    image = sample_root / "frames" / "frame_0000.png"
    records = []
    for part in ordered:
        idx, name = int(part["index"]), str(part["name"])
        folder = "masks" if part in dynamic else "masks_static"
        mask = sample_root / folder / f"frame_0000_object_{idx:03d}.png"
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Missing first-frame RGB/mask: {image} {mask}")
        records.append({"id": name, "image": str(image.resolve()), "mask": str(mask.resolve()),
                        "classification": str(part.get("classification", "")),
                        "object_index": idx})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"samples": records}, indent=2) + "\n")
    print(f"Wrote {a.output}: {len(dynamic)} dynamic, {len(static)} static objects")


if __name__ == "__main__":
    main()
