#!/usr/bin/env python3
"""Render per-geometry visible masks for HUMOTO GLB sequences.

Masks use the same group-level fixed camera as render_fixed_cam.py. Each
non-actor GLB geometry gets a mask; all actor geometries, including eyes, are
combined into the single ``human`` part. Visibility is determined by comparing
each isolated part's depth with the depth of the complete scene.

Input layout:  <input>/<sample>/frame_XXXX.glb
Output layout: <output>/masks_visible/<sample>/<part>/frame_XXXX.png
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from datasets.preprocess.render_fixed_cam import (  # noqa: E402
    IMAGE_SIZE,
    _compute_depth_planes,
    _prepare_group_camera,
    is_valid_glb,
)
from src.utils.render_utils import render_single_view  # noqa: E402
from datasets.preprocess.mesh_to_point import _is_humoto_actor_name  # noqa: E402


def _safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_.-")
    return name or "unnamed_part"


def _load_glb(path: Path) -> trimesh.Scene | trimesh.Trimesh:
    return trimesh.load(str(path), process=False)


def _scene_geometry_instances(mesh: trimesh.Scene | trimesh.Trimesh):
    """Yield (node name, geometry name, transform, mesh) in world coordinates."""
    if not isinstance(mesh, trimesh.Scene):
        yield "geometry_0", "geometry_0", np.eye(4), mesh
        return
    for node_name in sorted(mesh.graph.nodes_geometry):
        transform, geometry_name = mesh.graph.get(node_name)
        geometry = mesh.geometry[geometry_name]
        if isinstance(geometry, trimesh.Trimesh):
            yield str(node_name), str(geometry_name), np.asarray(transform), geometry


def _part_key(node_name: str, geometry_name: str) -> str:
    if _is_humoto_actor_name(node_name) or _is_humoto_actor_name(geometry_name):
        return "human"
    # Geometry names are the point-cloud pipeline's unit of separation. If a
    # scene has multiple instances, retain them in the same named part. The
    # FBX exporter appends a frame suffix to every geometry name, so remove it
    # to keep a single output directory per logical part across the sequence.
    stable_name = re.sub(r"_frame_\d+$", "", geometry_name, flags=re.IGNORECASE)
    stable_node = re.sub(r"_frame_\d+$", "", node_name, flags=re.IGNORECASE)
    return _safe_name(stable_name or stable_node)


def _split_parts(mesh: trimesh.Scene | trimesh.Trimesh) -> dict[str, trimesh.Scene]:
    parts: dict[str, trimesh.Scene] = {}
    for index, (node_name, geometry_name, transform, geometry) in enumerate(
        _scene_geometry_instances(mesh)
    ):
        key = _part_key(node_name, geometry_name)
        part_scene = parts.setdefault(key, trimesh.Scene())
        unique_geom_name = f"{geometry_name}__instance_{index:04d}"
        part_scene.add_geometry(
            geometry.copy(),
            geom_name=unique_geom_name,
            node_name=f"{node_name}__instance_{index:04d}",
            transform=transform,
        )
    return parts


def _depth(mesh: trimesh.Scene, center: np.ndarray, cam_radius: float,
           scene_radius: float, fov_deg: float) -> np.ndarray:
    znear, zfar = _compute_depth_planes(cam_radius, scene_radius)
    _, depth = render_single_view(
        mesh,
        azimuth=0.0,
        elevation=0.0,
        radius=cam_radius,
        image_size=IMAGE_SIZE,
        fov=fov_deg,
        light_intensity=None,
        num_env_lights=0,
        znear=znear,
        zfar=zfar,
        normalize_depth=False,
        return_depth=True,
        return_type="ndarray",
        bg_color=(1.0, 1.0, 1.0, 1.0),
        target=np.asarray(center, dtype=np.float64),
    )
    return np.asarray(depth, dtype=np.float32)


def _process_group(sample: str, files: list[Path], output_root: Path,
                   depth_tolerance: float, overwrite: bool) -> tuple[int, int]:
    # Match render_fixed_cam.py: one camera is fitted to the entire sequence.
    camera_meshes = [_load_glb(path) for path in files]
    center, cam_radius, scene_radius, fov_deg = _prepare_group_camera(camera_meshes)
    del camera_meshes

    sample_dir = output_root / "masks_visible" / sample
    sample_dir.mkdir(parents=True, exist_ok=True)
    part_names: set[str] = set()
    rendered_frames = skipped_frames = 0

    for path in files:
        full_scene = _load_glb(path)
        if not isinstance(full_scene, trimesh.Scene):
            full_scene = trimesh.Scene(full_scene)
        parts = _split_parts(full_scene)
        part_names.update(parts)
        stem = path.stem

        expected = [sample_dir / part / f"{stem}.png" for part in parts]
        if not overwrite and expected and all(target.is_file() for target in expected):
            skipped_frames += 1
            continue

        full_depth = _depth(full_scene, center, cam_radius, scene_radius, fov_deg)
        scene_visible = full_depth > 0
        for part_name, part_scene in parts.items():
            destination = sample_dir / part_name / f"{stem}.png"
            if destination.is_file() and not overwrite:
                continue
            part_depth = _depth(part_scene, center, cam_radius, scene_radius, fov_deg)
            visible = (part_depth > 0) & scene_visible & (
                np.abs(part_depth - full_depth) <= depth_tolerance
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(visible.astype(np.uint8) * 255, mode="L").save(destination)
        rendered_frames += 1

    metadata_path = sample_dir / "parts.json"
    metadata = {
        "sample": sample,
        "mask_type": "visible",
        "camera": "render_fixed_cam.py group camera (front view)",
        "image_size": list(IMAGE_SIZE),
        "depth_tolerance_m": depth_tolerance,
        "actor_geometries_grouped_as": "human (including eyes)",
        "parts": sorted(part_names),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return rendered_frames, skipped_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Root containing <sample>/*.glb")
    parser.add_argument("--output", required=True, help="Output root for masks_visible/")
    parser.add_argument("--depth-tolerance", type=float, default=1e-4,
                        help="Depth comparison tolerance in scene units (HUMOTO meters).")
    parser.add_argument("--max-files-per-group", type=int, default=64,
                        help="Maximum frames per sample; use 0 for all frames.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing masks. By default completed masks are skipped.")
    args = parser.parse_args()

    input_root = Path(args.input).resolve()
    output_root = Path(args.output).resolve()
    if not input_root.is_dir():
        parser.error(f"Input directory does not exist: {input_root}")
    if args.depth_tolerance < 0:
        parser.error("--depth-tolerance must be nonnegative")

    group_limit = max(0, args.max_files_per_group)
    samples = sorted(path for path in input_root.iterdir() if path.is_dir())
    total_rendered = total_skipped = 0
    for sample_dir in samples:
        files = sorted(path for path in sample_dir.iterdir() if is_valid_glb(str(path)))
        if group_limit:
            files = files[:group_limit]
        if not files:
            continue
        rendered, skipped = _process_group(
            sample_dir.name, files, output_root, args.depth_tolerance, args.overwrite
        )
        total_rendered += rendered
        total_skipped += skipped
        print(f"{sample_dir.name}: processed {rendered} frame(s), skipped {skipped}")

    print(f"Done. Processed frames: {total_rendered}; skipped frames: {total_skipped}")
    print(f"Visible masks: {output_root / 'masks_visible'}")


if __name__ == "__main__":
    main()
