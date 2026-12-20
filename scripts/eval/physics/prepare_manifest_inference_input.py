#!/usr/bin/env python3

"""Prepare COM4D inference input from a processed physics training manifest.

The processed physics manifest stores frame records with image_path,
object_names, visible_mask_paths, and optional physics_metadata_path. COM4D
inference expects a flat input directory:

  frames/frame_0000.png
  masks/frame_0000_object_000.png
  masks_static/frame_0000_object_000.png  # optional; may be empty

By default this script writes selected objects to masks/ and leaves
masks_static/ empty, allowing inference_com4d.py to synthesize a static mask by
inverting the dynamic masks. Use --static-object-name/--static-prefix to export
explicit static masks.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_csv(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for value in values:
        out.extend(item.strip() for item in value.split(",") if item.strip())
    return out


def selected(name: str, includes: list[str], include_prefixes: list[str], excludes: set[str]) -> bool:
    if name in excludes:
        return False
    if includes and name not in includes:
        return False
    if include_prefixes and not any(name.startswith(prefix) for prefix in include_prefixes):
        return False
    return True


def reset_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {path}")
        shutil.rmtree(path)
    (path / "frames").mkdir(parents=True)
    (path / "masks").mkdir()
    (path / "masks_static").mkdir()


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError as exc:
        print(f"[warn] Symlink failed ({exc}); copying instead: {dst}")
        shutil.copy2(src, dst)


def frame_sort_key(record: dict[str, Any]) -> tuple[int, str]:
    frame_index = record.get("frame_index")
    if isinstance(frame_index, int):
        return frame_index, str(record.get("image_path", ""))
    image_path = Path(str(record.get("image_path", "")))
    stem = image_path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return (int(digits) if digits else 0), str(image_path)


def load_records(manifest: Path, sample: str | None) -> tuple[str, list[dict[str, Any]]]:
    with manifest.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected non-empty dict manifest: {manifest}")
    if sample is None:
        if len(data) != 1:
            keys = ", ".join(sorted(data)[:10])
            raise ValueError(f"Manifest has multiple samples; pass --sample. First keys: {keys}")
        sample = next(iter(data))
    if sample not in data:
        raise KeyError(f"Sample {sample!r} not found in {manifest}")
    records = data[sample]
    if not isinstance(records, list) or not records:
        raise ValueError(f"Sample {sample!r} has no frame records")
    return sample, sorted(records, key=frame_sort_key)


def object_mask_map(record: dict[str, Any], key: str) -> dict[str, Path]:
    names = record.get("object_names") or []
    paths = record.get(key) or []
    if len(names) != len(paths):
        raise ValueError(f"object_names and {key} length mismatch in {record.get('image_path')}")
    return {str(name): Path(str(path)) for name, path in zip(names, paths)}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="Processed physics dataset JSON used for training.")
    ap.add_argument("--sample", type=str, default=None, help="Sample key to export, e.g. ball_drop_000001.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Prepared COM4D inference input directory.")
    ap.add_argument("--include-object-name", action="append", default=None, help="Dynamic object name to include. May be repeated or comma-separated.")
    ap.add_argument("--include-prefix", action="append", default=None, help="Dynamic object name prefix to include. May be repeated or comma-separated.")
    ap.add_argument("--exclude-object-name", action="append", default=None, help="Object name to exclude. May be repeated or comma-separated.")
    ap.add_argument("--static-object-name", action="append", default=None, help="Object name to export to masks_static/. May be repeated or comma-separated.")
    ap.add_argument("--static-prefix", action="append", default=None, help="Object name prefix to export to masks_static/.")
    ap.add_argument("--mask-kind", choices=("visible", "amodal"), default="visible")
    ap.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional frame cap after sorting; 0 keeps all frames.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    manifest = args.manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    sample, records = load_records(manifest, args.sample)
    if args.max_frames > 0:
        records = records[: args.max_frames]

    include_names = parse_csv(args.include_object_name)
    include_prefixes = parse_csv(args.include_prefix) or ["ball_"]
    exclude_names = set(parse_csv(args.exclude_object_name) or ["floor"])
    static_names = parse_csv(args.static_object_name)
    static_prefixes = parse_csv(args.static_prefix)
    mask_key = "visible_mask_paths" if args.mask_kind == "visible" else "amodal_mask_paths"

    first_masks = object_mask_map(records[0], mask_key)
    dynamic_objects = [
        name for name in first_masks
        if selected(name, include_names, include_prefixes, exclude_names)
    ]
    static_objects = []
    if static_names or static_prefixes:
        static_objects = [
            name for name in first_masks
            if selected(name, static_names, static_prefixes, set())
        ]
    if not dynamic_objects:
        raise ValueError(
            "No dynamic objects selected. Adjust --include-object-name/--include-prefix/--exclude-object-name."
        )

    reset_dir(output_dir, overwrite=args.overwrite)

    metadata_path = records[0].get("physics_metadata_path")
    if metadata_path:
        link_or_copy(Path(str(metadata_path)), output_dir / "physics_metadata.json", args.mode)

    for frame_idx, record in enumerate(records):
        image_path = Path(str(record.get("image_path")))
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image path in manifest: {image_path}")
        link_or_copy(image_path, output_dir / "frames" / f"frame_{frame_idx:04d}{image_path.suffix.lower()}", args.mode)

        masks = object_mask_map(record, mask_key)
        for obj_idx, name in enumerate(dynamic_objects):
            link_or_copy(
                masks[name],
                output_dir / "masks" / f"frame_{frame_idx:04d}_object_{obj_idx:03d}.png",
                args.mode,
            )
        for obj_idx, name in enumerate(static_objects):
            link_or_copy(
                masks[name],
                output_dir / "masks_static" / f"frame_{frame_idx:04d}_object_{obj_idx:03d}.png",
                args.mode,
            )

    summary = {
        "manifest": str(manifest),
        "sample": sample,
        "frames": len(records),
        "dynamic_objects": dynamic_objects,
        "static_objects": static_objects,
        "mask_kind": args.mask_kind,
    }
    with (output_dir / "manifest_inference_input.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(
        f"Prepared {len(records)} frames for {sample}: "
        f"dynamic={dynamic_objects}, static={static_objects or 'auto-invert at inference'} -> {output_dir}"
    )


if __name__ == "__main__":
    main()
