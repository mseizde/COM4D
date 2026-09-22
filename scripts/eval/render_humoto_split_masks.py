#!/usr/bin/env python3
"""Create HUMOTO actor/object/static split masks from staged GT GLBs.

The input root is an eval-style HUMOTO root containing:
  humoto_input/<sample>/frames/frame_XXXX.png
  humoto_gt/<sample>/frame_XXXX.glb

The output root receives the same eval-style structure with symlinked frames/GT
and generated masks:
  humoto_input/<sample>/masks/frame_XXXX_object_NNN.png
  humoto_input/<sample>/masks_static/frame_XXXX_object_NNN.png

Masks are visible masks: target geometry is depth-tested against the full scene.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from datasets.preprocess.render_fixed_cam import (  # noqa: E402
    IMAGE_SIZE,
    _compute_depth_planes,
    _prepare_group_camera,
)
from src.utils.render_utils import render_single_view  # noqa: E402

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required: micromamba run -n com4d pip install pyyaml") from exc

FRAME_RE = re.compile(r"frame_(\d+)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-root", type=Path, required=True, help="Existing eval root with humoto_input/ and humoto_gt/.")
    ap.add_argument("--output-root", type=Path, required=True, help="Output eval root for split-mask inputs.")
    ap.add_argument("--yaml-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/datasets/raw/HUMOTO/humoto_0805"))
    ap.add_argument("--sample", action="append", default=None, help="Sample to process; repeatable. Defaults to all humoto_gt samples.")
    ap.add_argument(
        "--dynamic-groups",
        default="actor,objects",
        help="Comma-separated groups written to masks/: actor, objects, static. Default: actor,objects.",
    )
    ap.add_argument(
        "--static-groups",
        default="static",
        help="Comma-separated groups written to masks_static/: actor, objects, static. Default: static.",
    )
    ap.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--depth-epsilon", type=float, default=1e-4)
    return ap.parse_args()


def norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def strip_frame_suffix(name: str) -> str:
    return re.sub(r"_frame_\d+$", "", name)


def frame_number(path: Path) -> int | None:
    match = FRAME_RE.search(path.stem)
    return int(match.group(1)) if match else None


def copy_path(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if mode == "copy":
        copy_path(src, dst)
        return
    try:
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    except OSError as exc:
        print(f"[warn] symlink failed ({exc}); copying instead: {dst}", flush=True)
        copy_path(src, dst)


def load_yaml_objects(yaml_root: Path, sample: str) -> list[str]:
    path = yaml_root / sample / f"{sample}.yaml"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    objects = data.get("objects") or []
    return [str(item) for item in objects if str(item).strip()]


def classify_geometry(name: str, object_names: list[str]) -> str:
    base = strip_frame_suffix(name)
    low = base.lower()
    if low.startswith("mixamorig:") or "mesh_template" in low or "mesh_eyes" in low:
        return "actor"
    geom_norm = norm_name(base)
    for obj in object_names:
        obj_norm = norm_name(obj)
        if obj_norm and (obj_norm in geom_norm or geom_norm in obj_norm):
            return "objects"
    return "static"


def subset_scene(scene: trimesh.Scene, groups: set[str], object_names: list[str]) -> trimesh.Scene:
    out = trimesh.Scene()
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        if classify_geometry(str(geom_name), object_names) not in groups:
            continue
        geom = scene.geometry.get(geom_name)
        if geom is None:
            continue
        out.add_geometry(geom.copy(), geom_name=str(geom_name), node_name=str(node), transform=transform)
    return out


def scene_has_geometry(scene: trimesh.Scene) -> bool:
    return any(isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 for g in scene.geometry.values())


def load_scene(path: Path) -> trimesh.Scene:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        return trimesh.Scene(loaded)
    return loaded


def render_depth(scene: trimesh.Scene, center: np.ndarray, cam_radius: float, scene_radius: float, fov: float) -> np.ndarray:
    znear, zfar = _compute_depth_planes(cam_radius, scene_radius)
    _, depth = render_single_view(
        scene,
        azimuth=0.0,
        elevation=0.0,
        radius=cam_radius,
        image_size=IMAGE_SIZE,
        fov=fov,
        light_intensity=None,
        znear=znear,
        zfar=zfar,
        normalize_depth=False,
        return_depth=True,
        return_type="ndarray",
        bg_color=(1.0, 1.0, 1.0, 1.0),
        target=center,
    )
    return np.asarray(depth, dtype=np.float32)


def save_visible_mask(
    full_depth: np.ndarray,
    target_depth: np.ndarray,
    path: Path,
    eps: float,
) -> int:
    visible = (target_depth > 0.0) & (full_depth > 0.0) & (np.abs(target_depth - full_depth) <= eps)
    mask = (visible.astype(np.uint8) * 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path)
    return int(visible.sum())


def parse_groups(raw: str) -> list[str]:
    groups = [item.strip().lower() for item in raw.split(",") if item.strip()]
    allowed = {"actor", "objects", "static"}
    unknown = set(groups) - allowed
    if unknown:
        raise SystemExit(f"Unknown group(s): {', '.join(sorted(unknown))}")
    return groups


def discover_samples(root: Path, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    gt_root = root / "humoto_gt"
    return [path.name for path in sorted(gt_root.iterdir()) if path.is_dir()]


def prepare_output_dirs(input_root: Path, output_root: Path, sample: str, mode: str, overwrite: bool) -> None:
    src_input = input_root / "humoto_input" / sample
    src_gt = input_root / "humoto_gt" / sample
    dst_input = output_root / "humoto_input" / sample
    dst_gt = output_root / "humoto_gt" / sample
    if overwrite:
        for path in (dst_input, dst_gt):
            if path.exists() or path.is_symlink():
                if path.is_symlink() or path.is_file():
                    path.unlink()
                else:
                    shutil.rmtree(path)
    (dst_input / "frames").mkdir(parents=True, exist_ok=True)
    (dst_input / "masks").mkdir(parents=True, exist_ok=True)
    (dst_input / "masks_static").mkdir(parents=True, exist_ok=True)
    dst_gt.mkdir(parents=True, exist_ok=True)

    for frame in sorted((src_input / "frames").glob("frame_*.png")):
        link_or_copy(frame, dst_input / "frames" / frame.name, mode)
    for gt in sorted(src_gt.glob("frame_*.glb")):
        link_or_copy(gt, dst_gt / gt.name, mode)
    for meta in (src_input / "humoto_metadata.json", src_gt / "humoto_metadata.json"):
        if meta.is_file():
            target = (dst_input if meta.parent.name == sample and meta.parent.parent.name == "humoto_input" else dst_gt) / meta.name
            link_or_copy(meta, target, mode)


def process_sample(args: argparse.Namespace, sample: str, dynamic_groups: list[str], static_groups: list[str]) -> None:
    input_gt = args.input_root / "humoto_gt" / sample
    if not input_gt.is_dir():
        raise FileNotFoundError(f"Missing GT dir: {input_gt}")
    prepare_output_dirs(args.input_root, args.output_root, sample, args.mode, args.overwrite)

    object_names = load_yaml_objects(args.yaml_root, sample)
    gt_paths = sorted(input_gt.glob("frame_*.glb"), key=lambda p: frame_number(p) or -1)
    scenes = [load_scene(path) for path in gt_paths]
    center, cam_radius, scene_radius, fov = _prepare_group_camera(scenes)

    dynamic_sets = [{group} for group in dynamic_groups]
    static_sets = [{group} for group in static_groups]
    stats: dict[str, list[int]] = {f"dynamic_{g}": [] for g in dynamic_groups}
    stats.update({f"static_{g}": [] for g in static_groups})

    for out_frame_idx, (path, scene) in enumerate(zip(gt_paths, scenes)):
        full_depth = render_depth(scene, center, cam_radius, scene_radius, fov)
        for obj_idx, group_set in enumerate(dynamic_sets):
            target = subset_scene(scene, group_set, object_names)
            mask_path = args.output_root / "humoto_input" / sample / "masks" / f"frame_{out_frame_idx:04d}_object_{obj_idx:03d}.png"
            if scene_has_geometry(target):
                target_depth = render_depth(target, center, cam_radius, scene_radius, fov)
                count = save_visible_mask(full_depth, target_depth, mask_path, args.depth_epsilon)
            else:
                Image.fromarray(np.zeros(IMAGE_SIZE[::-1], dtype=np.uint8), mode="L").save(mask_path)
                count = 0
            stats[f"dynamic_{next(iter(group_set))}"].append(count)
        for obj_idx, group_set in enumerate(static_sets):
            target = subset_scene(scene, group_set, object_names)
            mask_path = args.output_root / "humoto_input" / sample / "masks_static" / f"frame_{out_frame_idx:04d}_object_{obj_idx:03d}.png"
            if scene_has_geometry(target):
                target_depth = render_depth(target, center, cam_radius, scene_radius, fov)
                count = save_visible_mask(full_depth, target_depth, mask_path, args.depth_epsilon)
            else:
                Image.fromarray(np.zeros(IMAGE_SIZE[::-1], dtype=np.uint8), mode="L").save(mask_path)
                count = 0
            stats[f"static_{next(iter(group_set))}"].append(count)

    metadata = {
        "sample": sample,
        "mask_source": "humoto_geometry_depth_split",
        "object_names": object_names,
        "dynamic_groups": dynamic_groups,
        "static_groups": static_groups,
        "camera": {
            "center": np.asarray(center).tolist(),
            "radius": float(cam_radius),
            "scene_radius": float(scene_radius),
            "fov_degrees": float(fov),
            "image_size": list(IMAGE_SIZE),
        },
        "foreground_pixels": {
            key: {"min": int(min(vals) if vals else 0), "max": int(max(vals) if vals else 0), "mean": float(np.mean(vals) if vals else 0.0)}
            for key, vals in stats.items()
        },
    }
    meta_path = args.output_root / "humoto_input" / sample / "split_mask_metadata.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"{sample}: wrote {len(gt_paths)} frame(s), dynamic={dynamic_groups}, static={static_groups}")


def main() -> None:
    args = parse_args()
    dynamic_groups = parse_groups(args.dynamic_groups)
    static_groups = parse_groups(args.static_groups)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for sample in discover_samples(args.input_root, args.sample):
        process_sample(args, sample, dynamic_groups, static_groups)


if __name__ == "__main__":
    main()
