#!/usr/bin/env python3
"""Stage focused GSO rerenders and a matching training manifest.

The simulation and processed point surfaces are reused. By default this only
prints the selected sequences and proposed focal lengths. Pass --execute to
render to a separate directory and write a new manifest after validation.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PROJECT / "dataset_json/physics_kubric_gso_300_v1_seqnorm_static_masks_clean.json"
DEFAULT_RAW = Path("/mnt/mocap_b/work/com4d/datasets/processed/physics/raw_kubric_gso_300_v1")
DEFAULT_STAGE = Path("/mnt/mocap_b/work/com4d/datasets/processed/physics/gso_focus_rerenders")
DEFAULT_BLENDER = Path("/data/mseizde/com4d/tools/blender-3.6.5-linux-x64/blender")
RENDERER = Path(__file__).with_name("render_physics_outputs.py")
BLEND = Path(__file__).with_name("physics_scene.blend")


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    p.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE)
    p.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    p.add_argument("--threshold", type=float, default=0.01, help="Median smallest-asset image fraction.")
    p.add_argument("--max-zoom", type=float, default=1.8)
    p.add_argument("--margin", type=int, default=32, help="Minimum projected border margin in pixels.")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--sample", action="append", help="Render only this selected sequence; repeatable.")
    p.add_argument("--execute", action="store_true")
    return p.parse_args()


def mask_array(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127


def selected_zoom(frames: list[dict], threshold: float, max_zoom: float, margin: int) -> tuple[float, float] | None:
    per_frame = []
    boxes = []
    size = None
    for frame in frames:
        areas = []
        for name, path, area in zip(frame["object_names"], frame["amodal_mask_paths"], frame["amodal_mask_area"]):
            if not name.startswith("asset_"):
                continue
            areas.append(int(area))
            with Image.open(path) as im:
                size = im.size
                box = im.convert("L").getbbox()
            if box:
                boxes.append(box)
        if areas:
            per_frame.append(min(areas))
    if not per_frame or not boxes or size is None:
        return None
    fraction = float(np.median(per_frame)) / (size[0] * size[1])
    if fraction >= threshold:
        return None
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    cx, cy = size[0] / 2, size[1] / 2
    limits = [
        (cx - margin) / (cx - x0) if x0 < cx else float("inf"),
        (size[0] - margin - cx) / (x1 - cx) if x1 > cx else float("inf"),
        (cy - margin) / (cy - y0) if y0 < cy else float("inf"),
        (size[1] - margin - cy) / (y1 - cy) if y1 > cy else float("inf"),
    ]
    # Leave another 5% for rasterization and mask-boundary differences.
    zoom = max(1.0, min(max_zoom, min(limits) * 0.95))
    return fraction, zoom


def render_one(args: argparse.Namespace, name: str, zoom: float) -> None:
    source = args.raw_root / name / "physics_metadata.json"
    target = args.stage_root / name
    target.mkdir(parents=True, exist_ok=True)
    staged_meta = target / "physics_metadata.json"
    if not staged_meta.exists():
        shutil.copy2(source, staged_meta)
    original = json.loads(source.read_text())
    camera = original["camera"]
    command = [
        str(args.blender), "--background", "--threads", "1", str(BLEND),
        "--python", str(RENDERER), "--",
        "--base-dir", str(target), "--resolution", str(args.resolution),
        "--samples", str(args.samples), "--engine", "BLENDER_EEVEE",
        "--camera-location", *map(str, camera["location"]),
        "--camera-target", *map(str, camera["target"]),
        "--camera-focal-length", str(float(camera["lens_mm"]) * zoom),
        "--write-amodal-masks", "--mask-mode", "material",
        "--skip-transforms", "--skip-canonical-meshes",
    ]
    print("Rendering", name, "zoom", round(zoom, 3), flush=True)
    with (target / "focus_render.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)


def update_sequence(frames: list[dict], stage: Path, resolution: int) -> list[dict]:
    updated = []
    for original in frames:
        frame = copy.deepcopy(original)
        stem = Path(frame["image_path"]).name
        rgb = stage / "render_rgb" / stem
        if not rgb.is_file() or Image.open(rgb).size != (resolution, resolution):
            raise RuntimeError(f"Missing or incorrectly sized RGB: {rgb}")
        areas_v, areas_a, paths_v, paths_a, touches = [], [], [], [], []
        for name in frame["object_names"]:
            visible = stage / "masks" / name / stem
            amodal = stage / "masks_amodal" / name / stem
            if not visible.is_file() or not amodal.is_file():
                raise RuntimeError(f"Missing mask pair: {stage.name}/{name}/{stem}")
            v, a = mask_array(str(visible)), mask_array(str(amodal))
            if v.shape != (resolution, resolution) or a.shape != v.shape:
                raise RuntimeError(f"Mask size mismatch: {stage.name}/{name}/{stem}")
            areas_v.append(int(v.sum()))
            areas_a.append(int(a.sum()))
            paths_v.append(str(visible.resolve()))
            paths_a.append(str(amodal.resolve()))
            touches.append(bool(a[0].any() or a[-1].any() or a[:, 0].any() or a[:, -1].any()))
        if any((touches[i] or areas_a[i] == 0) for i, n in enumerate(frame["object_names"]) if n.startswith("asset_")):
            continue
        frame["image_path"] = str(rgb.resolve())
        frame["physics_metadata_path"] = str((stage / "physics_metadata.json").resolve())
        frame["visible_mask_paths"] = paths_v
        frame["amodal_mask_paths"] = paths_a
        frame["visible_mask_area"] = areas_v
        frame["amodal_mask_area"] = areas_a
        frame["mask_touches_border"] = touches
        frame["visibility"] = [min(v / max(a, 1), 1.0) for v, a in zip(areas_v, areas_a)]
        frame["visibility_valid"] = [a > 0 for a in areas_a]
        updated.append(frame)
    if len(updated) < 8:
        raise RuntimeError(f"Only {len(updated)} border-safe frames remain in {stage.name}")
    maxima = {}
    for frame in updated:
        for name, area in zip(frame["object_names"], frame["amodal_mask_area"]):
            maxima[name] = max(maxima.get(name, 0), area)
    for frame in updated:
        coverage = [min(a / max(maxima[n], 1), 1.0) if n.startswith("asset_") else 1.0
                    for n, a in zip(frame["object_names"], frame["amodal_mask_area"])]
        frame["sensor_coverage_proxy"] = coverage
        frame["observation_quality"] = [v * c for v, c in zip(frame["visibility"], coverage)]
    return updated


def main() -> None:
    args = arguments()
    if not 0 < args.threshold < 1 or args.max_zoom < 1 or not 0 <= args.margin < 256:
        raise ValueError("Invalid threshold, zoom, or margin")
    manifest = json.loads(args.manifest.read_text())
    wanted = set(args.sample or [])
    if wanted - manifest.keys():
        raise ValueError(f"Unknown sequences: {sorted(wanted - manifest.keys())}")
    selected = {}
    for name, frames in manifest.items():
        if wanted and name not in wanted:
            continue
        result = selected_zoom(frames, args.threshold, args.max_zoom, args.margin)
        if result:
            selected[name] = result
    for name, (fraction, zoom) in sorted(selected.items(), key=lambda item: item[1][0]):
        print(f"{name:25} median={fraction*100:.2f}% zoom={zoom:.2f}x")
    print(f"Selected {len(selected)} sequences")
    if not args.execute:
        return
    if not selected:
        raise RuntimeError("No sequences selected")
    output = copy.deepcopy(manifest)
    for name, (_, zoom) in selected.items():
        render_one(args, name, zoom)
        output[name] = update_sequence(manifest[name], args.stage_root / name, args.resolution)
        print(f"Validated {name}: {len(output[name])} frames", flush=True)
    destination = args.stage_root / "physics_kubric_gso_300_v1_focus_masks_clean.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(output, indent=2))
    temporary.replace(destination)
    print(f"Wrote training manifest: {destination}")


if __name__ == "__main__":
    main()
