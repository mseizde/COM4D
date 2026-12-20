#!/usr/bin/env python3
"""Render deterministic, object-specific multiview orbit trajectories.

The input layout is ``<root>/<object_id>/mesh.glb``.  Each output object
directory contains ``render_000.png`` ... and ``cameras.json``.  The stored
trajectory is ordered; stochastic view sub-sampling belongs in the dataset
loader so the expensive renders can be reused across experiments.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# Set these before NumPy/trimesh import. Each process renders serially, so
# nested numerical-library thread pools add contention without useful work.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import trimesh
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for import_root in (SCRIPT_DIR, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from render_fixed_cam import (
    DEFAULT_ENV_LIGHT_FRACTION,
    DEFAULT_LIGHT_INTENSITY,
    DEFAULT_NUM_ENV_LIGHTS,
    IMAGE_SIZE,
    _apply_post_exposure,
    _compute_depth_planes,
    _prepare_group_camera,
)
from src.utils.render_utils import create_camera_pose_on_sphere, render_single_view


TRAJECTORY_STYLES = ("sine", "double_sine", "tilted", "level")


def _object_seed(seed: int, object_id: str) -> int:
    digest = hashlib.blake2b(f"{seed}:{object_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def make_orbit(
    object_id: str,
    num_views: int,
    seed: int,
    base_elevation_min: float,
    base_elevation_max: float,
    elevation_amplitude_min: float,
    elevation_amplitude_max: float,
    azimuth_step_jitter: float,
) -> tuple[list[float], list[float], str, float, float]:
    """Return a closed 360-degree orbit with positive, mildly irregular steps."""
    if num_views < 1:
        raise ValueError("num_views must be positive")
    if not 0.0 <= azimuth_step_jitter < 1.0:
        raise ValueError("azimuth_step_jitter must be in [0, 1)")
    rng = np.random.default_rng(_object_seed(seed, object_id))
    phase = float(rng.uniform(0.0, 360.0))
    base = float(rng.uniform(base_elevation_min, base_elevation_max))
    amplitude = float(rng.uniform(elevation_amplitude_min, elevation_amplitude_max))
    style = str(rng.choice(TRAJECTORY_STYLES, p=(0.50, 0.20, 0.20, 0.10)))

    step_weights = rng.uniform(
        1.0 - azimuth_step_jitter,
        1.0 + azimuth_step_jitter,
        size=num_views,
    )
    steps = step_weights / step_weights.sum() * 360.0
    unwrapped = phase + np.concatenate(([0.0], np.cumsum(steps[:-1])))
    azimuths = np.mod(unwrapped, 360.0)

    t = np.arange(num_views, dtype=np.float64) / num_views
    elevation_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    if style == "sine":
        offsets = amplitude * np.sin(2.0 * math.pi * t + elevation_phase)
    elif style == "double_sine":
        offsets = amplitude * np.sin(4.0 * math.pi * t + elevation_phase)
    elif style == "tilted":
        offsets = amplitude * np.sin(2.0 * math.pi * t + elevation_phase)
        offsets += 0.25 * amplitude * np.sin(4.0 * math.pi * t)
    else:
        offsets = np.zeros_like(t)
    # Tiny smooth perturbation prevents every object from sharing one elevation curve.
    offsets += rng.normal(0.0, 0.06 * max(amplitude, 1.0), size=num_views)
    elevations = np.clip(base + offsets, -10.0, 45.0)
    return azimuths.tolist(), elevations.tolist(), style, phase, base


def _intrinsics(image_size: tuple[int, int], fov_degrees: float) -> list[list[float]]:
    width, height = image_size
    focal = 0.5 * height / math.tan(math.radians(fov_degrees) * 0.5)
    return [
        [focal, 0.0, 0.5 * width],
        [0.0, focal, 0.5 * height],
        [0.0, 0.0, 1.0],
    ]


def _render_object(task: tuple) -> tuple[str, int, str | None]:
    (
        object_id, mesh_path, output_root, args_dict,
    ) = task
    args = argparse.Namespace(**args_dict)
    output_dir = Path(output_root) / object_id
    metadata_path = output_dir / "cameras.json"
    expected = [output_dir / f"render_{i:03d}.png" for i in range(args.num_views)]
    if metadata_path.is_file() and all(path.is_file() for path in expected) and not args.overwrite:
        return object_id, 0, None
    try:
        mesh = trimesh.load(mesh_path, process=False)
        center, camera_radius, scene_radius, fov_degrees = _prepare_group_camera([mesh])
        azimuths, elevations, style, phase, base = make_orbit(
            object_id,
            args.num_views,
            args.seed,
            args.base_elevation_min,
            args.base_elevation_max,
            args.elevation_amplitude_min,
            args.elevation_amplitude_max,
            args.azimuth_step_jitter,
        )
        znear, zfar = _compute_depth_planes(camera_radius, scene_radius)
        env_intensity = args.light_intensity * args.env_light_fraction
        output_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for index, (azimuth, elevation) in enumerate(zip(azimuths, elevations)):
            output_path = expected[index]
            if args.overwrite or not output_path.is_file():
                image = render_single_view(
                    mesh,
                    azimuth=azimuth,
                    elevation=elevation,
                    radius=camera_radius,
                    image_size=(args.image_size, args.image_size),
                    fov=fov_degrees,
                    light_intensity=args.light_intensity,
                    num_env_lights=args.env_lights,
                    env_light_intensity=env_intensity,
                    return_type="pil",
                    bg_color=(1.0, 1.0, 1.0, 1.0),
                    znear=znear,
                    zfar=zfar,
                    target=center,
                )
                image = _apply_post_exposure(
                    image,
                    auto_exposure=args.auto_exposure,
                    brightness=args.brightness,
                    gamma=args.gamma,
                )
                temporary_image = output_path.with_suffix(".png.tmp")
                image.save(temporary_image, format="PNG")
                temporary_image.replace(output_path)
            camera_to_world = create_camera_pose_on_sphere(
                azimuth=azimuth, elevation=elevation, radius=camera_radius
            )
            camera_to_world[:3, 3] += np.asarray(center)
            frames.append({
                "index": index,
                "frame_index": index,
                "image_path": output_path.name,
                "azimuth_degrees": azimuth,
                "elevation_degrees": elevation,
                "radius": camera_radius,
                "intrinsics": _intrinsics((args.image_size, args.image_size), fov_degrees),
                "camera_to_world": camera_to_world.tolist(),
            })
        payload = {
            "object_id": object_id,
            "mesh_path": str(Path(mesh_path).resolve()),
            "trajectory": {
                "type": "ordered_closed_orbit",
                "style": style,
                "phase_degrees": phase,
                "base_elevation_degrees": base,
                "azimuth_step_jitter": args.azimuth_step_jitter,
            },
            "center": np.asarray(center).tolist(),
            "scene_radius": scene_radius,
            "camera_radius": camera_radius,
            "fov_degrees": fov_degrees,
            "frames": frames,
        }
        temporary = metadata_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(metadata_path)
        return object_id, args.num_views, None
    except Exception as exc:
        return object_id, 0, str(exc)


def _mesh_entries(input_root: Path) -> list[tuple[str, Path]]:
    return [
        (directory.name, directory / "mesh.glb")
        for directory in sorted(input_root.iterdir())
        if directory.is_dir() and (directory / "mesh.glb").is_file()
    ]


def _read_ids(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _render_is_complete(output_root: Path, object_id: str, num_views: int) -> bool:
    output_dir = output_root / object_id
    return (output_dir / "cameras.json").is_file() and all(
        (output_dir / f"render_{index:03d}.png").is_file()
        for index in range(num_views)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-views", type=int, default=16)
    parser.add_argument("--base-elevation-min", type=float, default=10.0)
    parser.add_argument("--base-elevation-max", type=float, default=20.0)
    parser.add_argument("--elevation-amplitude-min", type=float, default=8.0)
    parser.add_argument("--elevation-amplitude-max", type=float, default=15.0)
    parser.add_argument("--azimuth-step-jitter", type=float, default=0.18)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE[0])
    parser.add_argument("--light-intensity", type=float, default=DEFAULT_LIGHT_INTENSITY)
    parser.add_argument("--env-lights", type=int, default=DEFAULT_NUM_ENV_LIGHTS)
    parser.add_argument("--env-light-fraction", type=float, default=DEFAULT_ENV_LIGHT_FRACTION)
    parser.add_argument("--auto-exposure", action="store_true")
    parser.add_argument("--brightness", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--worker-batch-objects",
        type=int,
        default=25,
        help=(
            "Recreate the worker pool after this many objects to release accumulated "
            "OpenGL resources; 0 processes all objects in one long-lived pool."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--object-ids-file", type=Path)
    parser.add_argument(
        "--exclude-object-ids-file",
        type=Path,
        help=(
            "Optional newline-delimited object IDs to skip. This is useful for "
            "quarantining malformed or pathological assets while resuming an "
            "otherwise restart-safe render."
        ),
    )
    parser.add_argument("--max-objects", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.base_elevation_min > args.base_elevation_max:
        parser.error("--base-elevation-min must not exceed --base-elevation-max")
    if args.elevation_amplitude_min > args.elevation_amplitude_max:
        parser.error("--elevation-amplitude-min must not exceed --elevation-amplitude-max")

    entries = _mesh_entries(args.input)
    if args.object_ids_file:
        wanted = _read_ids(args.object_ids_file)
        entries = [entry for entry in entries if entry[0] in wanted]
    if args.exclude_object_ids_file:
        excluded = _read_ids(args.exclude_object_ids_file)
        entries = [entry for entry in entries if entry[0] not in excluded]
    if args.max_objects > 0:
        rng = np.random.default_rng(args.seed)
        indices = rng.permutation(len(entries))[: args.max_objects]
        entries = [entries[int(index)] for index in indices]
    args.output.mkdir(parents=True, exist_ok=True)
    total_entries = len(entries)
    if not args.overwrite:
        entries = [
            entry
            for entry in entries
            if not _render_is_complete(args.output, entry[0], args.num_views)
        ]
        skipped_complete = total_entries - len(entries)
        if skipped_complete:
            print(f"Skipping {skipped_complete} complete objects; {len(entries)} remain")
    worker_args = vars(args).copy()
    tasks = [
        (object_id, str(mesh_path), str(args.output), worker_args)
        for object_id, mesh_path in entries
    ]
    rendered = 0
    failures = []
    batch_size = len(tasks) if args.worker_batch_objects <= 0 else args.worker_batch_objects
    progress = tqdm(total=len(tasks), desc="Objects")
    for batch_start in range(0, len(tasks), max(1, batch_size)):
        batch = tasks[batch_start:batch_start + max(1, batch_size)]
        # Recreating the complete executor preserves the proven default process
        # start method while releasing each worker's OpenGL context and caches.
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
            for object_id, count, error in executor.map(_render_object, batch):
                rendered += count
                if error:
                    failures.append((object_id, error))
                    print(f"[WARN] {object_id}: {error}")
                progress.update(1)
    progress.close()
    print(f"Processed {len(tasks)} objects; rendered {rendered} views; failures={len(failures)}")


if __name__ == "__main__":
    main()
