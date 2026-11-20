#!/usr/bin/env python3
"""Pack HUMOTO renders, visible part masks, motion labels, and GLBs for inference.

Input root layout:
  render/<sample>/frame_XXXX.png
  masks_visible/<sample>/<part-or-part_frame_XXXX>/frame_XXXX.png
  glb_frames/<sample>/frame_XXXX.glb
  part_motion_audit.json

Output is eval-style HUMOTO data accepted by run_physics_statistical_eval.py:
  <output>/humoto_input/<sample>/{frames,masks,masks_static}/...
  <output>/humoto_gt/<sample>/frame_XXXX.glb

The model input uses sequential zero-based frame names. Dynamic masks are
written in the audit's dynamic-part order (human first); static masks are
written separately. Eyes stay inside the already grouped human mask.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from PIL import Image


FRAME_RE = re.compile(r"frame_(\d+)", re.IGNORECASE)
PART_FRAME_SUFFIX = re.compile(r"_frame_\d+$", re.IGNORECASE)


def numeric_frame(path: Path) -> int:
    match = FRAME_RE.search(path.stem)
    if not match:
        raise ValueError(f"Could not parse frame number from {path}")
    return int(match.group(1))


def mask_part_name(directory_name: str) -> str:
    return PART_FRAME_SUFFIX.sub("", directory_name)


def part_mask_map(mask_root: Path, known_parts: set[str]) -> dict[str, dict[int, Path]]:
    """Map normalized logical part name and frame number to a mask path.

    Supports both stable part directories and the earlier frame-suffixed
    directory layout. Prefer stable paths if both layouts are present.
    """
    candidates: dict[tuple[str, int], list[tuple[int, Path]]] = {}
    for directory in sorted(mask_root.iterdir()):
        if not directory.is_dir():
            continue
        name = mask_part_name(directory.name)
        if name not in known_parts:
            continue
        stable_preference = int(directory.name != name)
        for path in directory.glob("frame_*.png"):
            frame = numeric_frame(path)
            candidates.setdefault((name, frame), []).append((stable_preference, path))

    result: dict[str, dict[int, Path]] = {name: {} for name in known_parts}
    for (name, frame), paths in candidates.items():
        result[name][frame] = sorted(paths, key=lambda item: (item[0], str(item[1])))[0][1]
    return result


def copy_mask(src: Path, dst: Path, expected_size: tuple[int, int]) -> None:
    with Image.open(src) as image:
        mask = image.convert("L")
        if mask.size != expected_size:
            raise ValueError(f"Mask resolution mismatch for {src}: {mask.size} vs {expected_size}")
        # COM4D consumes grayscale masks as alpha; make labels strictly binary.
        mask.point(lambda value: 255 if value > 0 else 0, mode="L").save(dst)


def ordered_parts(sample: dict) -> tuple[list[dict], list[dict]]:
    parts = sample.get("parts", [])
    dynamic = [part for part in parts if part.get("classification") == "dynamic"]
    static = [part for part in parts if part.get("classification") == "static"]
    dynamic.sort(key=lambda part: (part.get("part") != "human", part.get("part", "")))
    static.sort(key=lambda part: part.get("part", ""))
    if not any(part.get("part") == "human" for part in dynamic):
        raise ValueError(f"{sample.get('sample')}: audit has no dynamic human part")
    return dynamic, static


def prepare_one(source_root: Path, output_root: Path, sample: dict, overwrite: bool,
                audit_threshold: float | None) -> dict:
    name = sample["sample"]
    frames_src = source_root / "render" / name
    masks_src = source_root / "masks_visible" / name
    glb_src = source_root / "glb_frames" / name
    input_dst = output_root / "humoto_input" / name
    gt_dst = output_root / "humoto_gt" / name

    if not frames_src.is_dir() or not masks_src.is_dir() or not glb_src.is_dir():
        raise FileNotFoundError(f"Missing render, mask, or GLB directory for {name}")
    if input_dst.exists() or gt_dst.exists():
        if not overwrite:
            raise FileExistsError(
                f"Prepared output already exists for {name}; choose a fresh --output-root "
                "or pass --overwrite to replace it."
            )
        shutil.rmtree(input_dst, ignore_errors=True)
        shutil.rmtree(gt_dst, ignore_errors=True)

    frame_paths = sorted(frames_src.glob("frame_*.png"), key=numeric_frame)
    if not frame_paths:
        raise FileNotFoundError(f"No RGB frames under {frames_src}")
    dynamic_parts, static_parts = ordered_parts(sample)
    all_parts = dynamic_parts + static_parts
    part_names = {part["part"] for part in all_parts}
    masks_by_part = part_mask_map(masks_src, part_names)

    input_dst.joinpath("frames").mkdir(parents=True)
    input_dst.joinpath("masks").mkdir()
    input_dst.joinpath("masks_static").mkdir()
    gt_dst.mkdir(parents=True)

    part_index_map = {
        "sample": name,
        "source_frame_ids": [],
        "dynamic_parts": [
            {"index": i, "name": part["part"], "classification": "dynamic"}
            for i, part in enumerate(dynamic_parts)
        ],
        "static_parts": [
            {"index": i, "name": part["part"], "classification": "static"}
            for i, part in enumerate(static_parts)
        ],
        "human_eyes_policy": "human mask includes eye geometry; one dynamic part",
    }

    for out_idx, rgb_path in enumerate(frame_paths):
        src_frame = numeric_frame(rgb_path)
        frame_name = f"frame_{src_frame:04d}"
        gt_path = glb_src / f"{frame_name}.glb"
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing matching GLB: {gt_path}")
        with Image.open(rgb_path) as rgb:
            image_size = rgb.size
            rgb.verify()

        out_frame = f"frame_{out_idx:04d}"
        shutil.copy2(rgb_path, input_dst / "frames" / f"{out_frame}.png")
        shutil.copy2(gt_path, gt_dst / f"{out_frame}.glb")
        part_index_map["source_frame_ids"].append(src_frame)

        for part_group, target_subdir in ((dynamic_parts, "masks"), (static_parts, "masks_static")):
            for part_idx, part in enumerate(part_group):
                part_name = part["part"]
                mask_path = masks_by_part.get(part_name, {}).get(src_frame)
                if mask_path is None:
                    raise FileNotFoundError(
                        f"Missing visible mask for {name}/{part_name}/frame_{src_frame:04d}.png"
                    )
                target = input_dst / target_subdir / f"{out_frame}_object_{part_idx:03d}.png"
                copy_mask(mask_path, target, image_size)

    metadata = {
        "sample": name,
        "dataset_kind": "humoto",
        "source_frame_ids": part_index_map["source_frame_ids"],
        "dynamic_parts": part_index_map["dynamic_parts"],
        "static_parts": part_index_map["static_parts"],
        "motion_audit_threshold_m": audit_threshold,
        "mask_source": "per-part visible masks with audit-derived dynamic/static split",
        "human_eyes_policy": part_index_map["human_eyes_policy"],
    }
    input_dst.joinpath("humoto_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    gt_dst.joinpath("humoto_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    input_dst.joinpath("part_index_map.json").write_text(
        json.dumps(part_index_map, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "sample": name,
        "frames": len(frame_paths),
        "dynamic_num_parts": len(dynamic_parts),
        "static_num_parts": len(static_parts),
        "dynamic_parts": [part["part"] for part in dynamic_parts],
        "static_parts": [part["part"] for part in static_parts],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=None,
                        help="Defaults to <source-root>/part_motion_audit.json")
    parser.add_argument("--sample", action="append", default=None,
                        help="Restrict to a sample; may be repeated.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace prepared input/GT directories for selected samples.")
    args = parser.parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    audit_path = (args.audit or (source_root / "part_motion_audit.json")).expanduser().resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    requested = set(args.sample or [])
    samples = [item for item in audit.get("samples", []) if not requested or item.get("sample") in requested]
    if requested - {item.get("sample") for item in samples}:
        raise SystemExit(f"Unknown sample(s) in motion audit: {', '.join(sorted(requested - {item.get('sample') for item in samples}))}")
    if not samples:
        raise SystemExit(f"No samples found in audit: {audit_path}")

    results = [
        prepare_one(source_root, output_root, sample, args.overwrite,
                    audit.get("motion_threshold_m"))
        for sample in samples
    ]
    summary = {
        "source_root": str(source_root),
        "motion_audit": str(audit_path),
        "motion_threshold_m": audit.get("motion_threshold_m"),
        "samples": results,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output_root.joinpath("humoto_part_inference_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    for item in results:
        print(
            f"{item['sample']}: {item['frames']} frames, "
            f"{item['dynamic_num_parts']} dynamic {item['dynamic_parts']}, "
            f"{item['static_num_parts']} static {item['static_parts']}"
        )
    print(f"Prepared inference root: {output_root}")


if __name__ == "__main__":
    main()
