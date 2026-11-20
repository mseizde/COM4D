#!/usr/bin/env python3
"""
Optimize a simple room-layout prior over exported COM4D GLBs.

This is a conservative postprocess: it does not change COM4D inference. It
loads static scene parts and dynamic object tracks, fits AABB/cuboid proxies,
optimizes weak layout priors, then optionally exports transformed GLBs for
visual inspection or downstream use.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))

from layout_prior_debug import (  # noqa: E402
    AXIS_TO_INDEX,
    add_box,
    add_scene_geometries,
    add_support_line,
    aggregate_bounds,
    dynamic_object_paths,
    estimate_floor_y,
    estimate_room_bounds,
    export_renderings,
    load_as_scene,
    plot_topdown,
    render_views_around_mesh,
    rgba,
    scene_bounds,
    static_object_paths,
)


DEFAULT_CATEGORY_PRIORS = {
    "person": {"height": [1.45, 2.05], "floor_supported": True, "human_scale_anchor": True},
    "human": {"height": [1.45, 2.05], "floor_supported": True, "human_scale_anchor": True},
    "chair": {"height": [0.55, 1.25], "floor_supported": True},
    "table": {"height": [0.45, 1.15], "floor_supported": True},
    "sofa": {"height": [0.45, 1.25], "floor_supported": True},
    "bed": {"height": [0.25, 0.9], "floor_supported": True},
    "cabinet": {"height": [0.8, 2.6], "floor_supported": True, "wall_aligned": True},
    "wardrobe": {"height": [1.2, 2.8], "floor_supported": True, "wall_aligned": True},
    "ceiling_lamp": {"floor_supported": False},
    "pendant_lamp": {"floor_supported": False},
    "chandelier": {"floor_supported": False},
    "wall_lamp": {"floor_supported": False},
    "air_conditioner": {"floor_supported": False},
    "ac": {"floor_supported": False},
}


@dataclass(frozen=True)
class SourceObject:
    object_id: str
    kind: str
    paths: tuple[Path, ...]
    frame_indices: tuple[int | None, ...]
    bounds: np.ndarray
    category: str | None


@dataclass
class TransformState:
    log_scale: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    yaw: float = 0.0

    def as_dict(self) -> dict:
        return {
            "scale": float(math.exp(self.log_scale)),
            "translation": [float(self.tx), float(self.ty), float(self.tz)],
            "yaw_radians": float(self.yaw),
            "yaw_degrees": float(math.degrees(self.yaw)),
        }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Optimize weak floor/room/category priors over COM4D object GLB exports."
    )
    ap.add_argument("--inference-dir", type=Path, required=True, help="COM4D inference output directory.")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <inference-dir>/optimized_layout_prior.",
    )
    ap.add_argument("--floor-y", type=float, default=0.0, help="Canonical floor height along --up-axis.")
    ap.add_argument("--estimate-floor", action="store_true", help="Estimate floor height from object bottoms.")
    ap.add_argument("--floor-percentile", type=float, default=5.0, help="Bottom percentile for --estimate-floor.")
    ap.add_argument("--x-min", type=float, default=-3.0, help="Room minimum x.")
    ap.add_argument("--x-max", type=float, default=3.0, help="Room maximum x.")
    ap.add_argument("--z-min", type=float, default=0.0, help="Room minimum z.")
    ap.add_argument("--z-max", type=float, default=6.0, help="Room maximum z.")
    ap.add_argument("--auto-room-bounds", action="store_true", help="Estimate x/z room bounds from object footprint.")
    ap.add_argument("--room-margin", type=float, default=0.35, help="Margin for --auto-room-bounds.")
    ap.add_argument("--min-room-width", type=float, default=1.8, help="Minimum auto room width.")
    ap.add_argument("--min-room-depth", type=float, default=1.8, help="Minimum auto room depth.")
    ap.add_argument("--up-axis", choices=("x", "y", "z"), default="y", help="World up axis.")
    ap.add_argument("--include-static", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-dynamic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--static-scene-count",
        type=int,
        default=None,
        help="Number of scene_*.glb files to treat as static. Defaults to args.json scene_num_parts when present.",
    )
    ap.add_argument(
        "--include-extra-scene-parts",
        action="store_true",
        help="Include scene_*.glb files beyond --static-scene-count. Usually duplicates dynamic frame-0 parts.",
    )
    ap.add_argument(
        "--initialize-fit-to-room",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize with one global footprint fit before per-object refinement.",
    )
    ap.add_argument("--fit-ratio", type=float, default=0.65, help="Initial global footprint occupancy ratio.")
    ap.add_argument("--min-scale", type=float, default=0.05, help="Minimum per-object scale.")
    ap.add_argument("--max-scale", type=float, default=20.0, help="Maximum per-object scale.")
    ap.add_argument("--labels-json", type=Path, default=None, help="Optional object-id to category JSON.")
    ap.add_argument("--category-priors-json", type=Path, default=None, help="Optional category prior JSON.")
    ap.add_argument("--human-height-prior", type=float, default=1.7, help="Canonical human height if a person is labeled.")
    ap.add_argument("--support-tol", type=float, default=0.04, help="Tolerance for floor contact/no-floating losses.")
    ap.add_argument("--overlap-margin", type=float, default=0.02, help="Small 2D bbox shrink margin before overlap loss.")
    ap.add_argument("--iterations", type=int, default=350, help="Random-search iterations.")
    ap.add_argument("--seed", type=int, default=13, help="Optimizer seed.")
    ap.add_argument("--export-glbs", action=argparse.BooleanOptionalAction, default=True, help="Export corrected GLBs.")
    ap.add_argument(
        "--export-composites",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export optimized scene_all.glb and dynamic_scene_frame_*.glb composites.",
    )
    ap.add_argument("--write-debug-layout", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--debug-gif", action="store_true", help="Write optimized_debug_layout.gif over dynamic frames.")
    ap.add_argument("--debug-3d", action="store_true", help="Write optimized_debug_layout_scene.glb.")
    ap.add_argument("--debug-3d-gif", action="store_true", help="Render optimized_debug_layout_scene.gif.")
    ap.add_argument("--frame", type=int, default=0, help="Frame index for static 3D debug scene.")
    ap.add_argument("--gif-fps", type=int, default=10, help="Frame rate for debug GIFs.")
    ap.add_argument("--room-height", type=float, default=3.0, help="Canonical room height for 3D debug visualization.")
    ap.add_argument("--render-size", type=int, default=512, help="3D debug GIF render size.")
    ap.add_argument("--num-views", type=int, default=36, help="Number of views for 3D debug GIF.")
    ap.add_argument("--camera-radius", type=float, default=6.0, help="Camera radius for 3D debug GIF.")
    ap.add_argument("--floor-alpha", type=float, default=0.22, help="Transparent floor alpha for 3D debug.")
    ap.add_argument("--wall-alpha", type=float, default=0.10, help="Transparent wall alpha for 3D debug.")
    ap.add_argument("--bbox-alpha", type=float, default=0.16, help="Transparent bbox alpha for 3D debug.")
    ap.add_argument("--lambda-visual", type=float, default=0.25)
    ap.add_argument("--lambda-floor", type=float, default=6.0)
    ap.add_argument("--lambda-float", type=float, default=10.0)
    ap.add_argument("--lambda-size", type=float, default=1.5)
    ap.add_argument("--lambda-layout", type=float, default=4.0)
    ap.add_argument("--lambda-overlap", type=float, default=1.0)
    ap.add_argument("--lambda-wall-align", type=float, default=0.3)
    ap.add_argument("--lambda-human-scale", type=float, default=1.0)
    return ap.parse_args()


def frame_index(path: Path) -> int:
    match = re.search(r"frame_(\d+)\.glb$", path.name)
    return int(match.group(1)) if match else -1


def load_json(path: Path | None, default: dict) -> dict:
    if path is None:
        return default
    with path.open("r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def normalize_label_map(data: dict) -> dict[str, str]:
    labels = data.get("objects", data)
    if not isinstance(labels, dict):
        raise ValueError("Labels JSON must be an object or contain an 'objects' object.")
    out = {}
    for key, value in labels.items():
        if isinstance(value, dict):
            value = value.get("category") or value.get("label")
        if value is not None:
            out[str(key)] = str(value).lower()
    return out


def infer_static_scene_count(inference_dir: Path) -> int | None:
    args_path = inference_dir / "args.json"
    if not args_path.is_file():
        return None
    try:
        data = load_json(args_path, {})
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    count = data.get("scene_num_parts")
    if count is None:
        return None
    try:
        count = int(count)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def filtered_static_object_paths(args: argparse.Namespace) -> list[Path]:
    paths = static_object_paths(args.inference_dir)
    if args.include_extra_scene_parts:
        return paths

    count = args.static_scene_count
    if count is None:
        count = infer_static_scene_count(args.inference_dir)
    if count is None:
        return paths
    return paths[:count]


def bounds_union(bounds_list: Iterable[np.ndarray]) -> np.ndarray:
    bounds = list(bounds_list)
    if not bounds:
        raise RuntimeError("No valid bounds found.")
    mins = np.asarray([b[0] for b in bounds], dtype=np.float64).min(axis=0)
    maxs = np.asarray([b[1] for b in bounds], dtype=np.float64).max(axis=0)
    return np.stack([mins, maxs], axis=0)


def collect_objects(args: argparse.Namespace, labels: dict[str, str]) -> list[SourceObject]:
    objects: list[SourceObject] = []
    if args.include_static:
        for path in filtered_static_object_paths(args):
            try:
                bounds = scene_bounds(load_as_scene(path))
            except ValueError:
                continue
            object_id = path.stem
            objects.append(
                SourceObject(
                    object_id=object_id,
                    kind="static",
                    paths=(path,),
                    frame_indices=(None,),
                    bounds=bounds,
                    category=labels.get(object_id),
                )
            )

    if args.include_dynamic:
        for object_id, paths in dynamic_object_paths(args.inference_dir).items():
            per_frame_bounds = []
            valid_paths = []
            valid_frames = []
            for path in paths:
                try:
                    per_frame_bounds.append(scene_bounds(load_as_scene(path)))
                except ValueError:
                    continue
                valid_paths.append(path)
                valid_frames.append(frame_index(path))
            if valid_paths:
                objects.append(
                    SourceObject(
                        object_id=object_id,
                        kind="dynamic",
                        paths=tuple(valid_paths),
                        frame_indices=tuple(valid_frames),
                        bounds=bounds_union(per_frame_bounds),
                        category=labels.get(object_id),
                    )
                )
    if not objects:
        raise RuntimeError("No COM4D object GLBs found to optimize.")
    return objects


def source_paths_from_objects(objects: Iterable[SourceObject]) -> list[Path]:
    paths = []
    for obj in objects:
        paths.extend(obj.paths)
    return paths


def corners_from_bounds(bounds: np.ndarray) -> np.ndarray:
    vmin, vmax = bounds
    return np.asarray(
        [
            [x, y, z]
            for x in (vmin[0], vmax[0])
            for y in (vmin[1], vmax[1])
            for z in (vmin[2], vmax[2])
        ],
        dtype=np.float64,
    )


def transform_matrix(state: TransformState, pivot: np.ndarray) -> np.ndarray:
    scale = math.exp(state.log_scale)
    c = math.cos(state.yaw)
    s = math.sin(state.yaw)
    rot = np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = scale * rot
    translation = np.asarray([state.tx, state.ty, state.tz], dtype=np.float64)
    matrix[:3, 3] = pivot + translation - scale * rot @ pivot
    return matrix


def transformed_bounds_with_pivot(bounds: np.ndarray, state: TransformState, pivot: np.ndarray) -> np.ndarray:
    pts = corners_from_bounds(bounds)
    matrix = transform_matrix(state, pivot)
    homog = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    out = (homog @ matrix.T)[:, :3]
    return np.stack([out.min(axis=0), out.max(axis=0)], axis=0)


def transformed_bounds(bounds: np.ndarray, state: TransformState) -> np.ndarray:
    pivot = 0.5 * (bounds[0] + bounds[1])
    return transformed_bounds_with_pivot(bounds, state, pivot)


def interval_outside_loss(vmin: float, vmax: float, lo: float, hi: float) -> float:
    return max(0.0, lo - vmin) ** 2 + max(0.0, vmax - hi) ** 2


def box_overlap_area(a: np.ndarray, b: np.ndarray, margin: float) -> float:
    ax0, ax1 = a[0, 0] + margin, a[1, 0] - margin
    az0, az1 = a[0, 2] + margin, a[1, 2] - margin
    bx0, bx1 = b[0, 0] + margin, b[1, 0] - margin
    bz0, bz1 = b[0, 2] + margin, b[1, 2] - margin
    dx = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    dz = max(0.0, min(az1, bz1) - max(az0, bz0))
    return dx * dz


def range_loss(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return (lo - value) ** 2
    if value > hi:
        return (value - hi) ** 2
    return 0.0


def nearest_right_angle_loss(yaw: float) -> float:
    period = math.pi / 2.0
    delta = ((yaw + period / 2.0) % period) - period / 2.0
    return delta * delta


def initial_states(
    objects: list[SourceObject],
    args: argparse.Namespace,
    room_bounds: dict[str, float],
    floor_y: float,
) -> dict[str, TransformState]:
    states = {obj.object_id: TransformState() for obj in objects}
    if not args.initialize_fit_to_room:
        return states

    paths = source_paths_from_objects(objects)
    all_bounds = aggregate_bounds(paths)
    size = all_bounds[1] - all_bounds[0]
    room_width = room_bounds["x_max"] - room_bounds["x_min"]
    room_depth = room_bounds["z_max"] - room_bounds["z_min"]
    raw_scale = min(
        args.fit_ratio * room_width / max(float(size[0]), 1e-8),
        args.fit_ratio * room_depth / max(float(size[2]), 1e-8),
    )
    scale = float(np.clip(raw_scale, args.min_scale, args.max_scale))
    log_scale = math.log(scale)
    source_center = 0.5 * (all_bounds[0] + all_bounds[1])
    room_center_x = 0.5 * (room_bounds["x_min"] + room_bounds["x_max"])
    room_center_z = 0.5 * (room_bounds["z_min"] + room_bounds["z_max"])
    global_translation = np.asarray(
        [
            room_center_x - scale * source_center[0],
            floor_y - scale * all_bounds[0, 1],
            room_center_z - scale * source_center[2],
        ],
        dtype=np.float64,
    )
    for state in states.values():
        state.log_scale = log_scale
    for obj in objects:
        center = 0.5 * (obj.bounds[0] + obj.bounds[1])
        local_translation = scale * center + global_translation - center
        state = states[obj.object_id]
        state.tx = float(local_translation[0])
        state.ty = float(local_translation[1])
        state.tz = float(local_translation[2])
    return states


def loss_components(
    objects: list[SourceObject],
    states: dict[str, TransformState],
    reference_states: dict[str, TransformState],
    args: argparse.Namespace,
    room_bounds: dict[str, float],
    floor_y: float,
    category_priors: dict,
) -> dict[str, float]:
    up_idx = AXIS_TO_INDEX[args.up_axis]
    if args.up_axis != "y":
        raise ValueError("optimize_layout_prior.py currently assumes y-up optimization.")

    transformed = {obj.object_id: transformed_bounds(obj.bounds, states[obj.object_id]) for obj in objects}
    components = {
        "visual": 0.0,
        "floor": 0.0,
        "float": 0.0,
        "size": 0.0,
        "layout": 0.0,
        "overlap": 0.0,
        "wall_align": 0.0,
        "human_scale": 0.0,
    }

    for obj in objects:
        state = states[obj.object_id]
        reference = reference_states[obj.object_id]
        bounds = transformed[obj.object_id]
        size = bounds[1] - bounds[0]
        bottom = float(bounds[0, up_idx])
        prior = category_priors.get(obj.category or "", {})
        floor_supported = bool(prior.get("floor_supported", True))

        components["visual"] += (state.tx - reference.tx) ** 2
        components["visual"] += (state.ty - reference.ty) ** 2
        components["visual"] += (state.tz - reference.tz) ** 2
        components["visual"] += 0.5 * (state.log_scale - reference.log_scale) ** 2
        components["visual"] += 0.15 * (state.yaw - reference.yaw) ** 2
        if floor_supported:
            components["floor"] += range_loss(bottom - floor_y, -args.support_tol, args.support_tol)
            components["float"] += max(0.0, bottom - floor_y - args.support_tol) ** 2

        components["layout"] += interval_outside_loss(
            float(bounds[0, 0]), float(bounds[1, 0]), room_bounds["x_min"], room_bounds["x_max"]
        )
        components["layout"] += interval_outside_loss(
            float(bounds[0, 2]), float(bounds[1, 2]), room_bounds["z_min"], room_bounds["z_max"]
        )

        if "height" in prior:
            lo, hi = prior["height"]
            components["size"] += range_loss(float(size[up_idx]), float(lo), float(hi))
        if prior.get("wall_aligned"):
            components["wall_align"] += nearest_right_angle_loss(state.yaw)
        if prior.get("human_scale_anchor"):
            components["human_scale"] += (float(size[up_idx]) - args.human_height_prior) ** 2

    for i, obj_a in enumerate(objects):
        for obj_b in objects[i + 1 :]:
            if obj_a.kind == "dynamic" and obj_b.kind == "dynamic":
                continue
            components["overlap"] += box_overlap_area(
                transformed[obj_a.object_id],
                transformed[obj_b.object_id],
                args.overlap_margin,
            )

    return components


def weighted_total(components: dict[str, float], args: argparse.Namespace) -> float:
    return (
        args.lambda_visual * components["visual"]
        + args.lambda_floor * components["floor"]
        + args.lambda_float * components["float"]
        + args.lambda_size * components["size"]
        + args.lambda_layout * components["layout"]
        + args.lambda_overlap * components["overlap"]
        + args.lambda_wall_align * components["wall_align"]
        + args.lambda_human_scale * components["human_scale"]
    )


def clone_states(states: dict[str, TransformState]) -> dict[str, TransformState]:
    return {k: TransformState(v.log_scale, v.tx, v.ty, v.tz, v.yaw) for k, v in states.items()}


def optimize(
    objects: list[SourceObject],
    states: dict[str, TransformState],
    args: argparse.Namespace,
    room_bounds: dict[str, float],
    floor_y: float,
    category_priors: dict,
) -> tuple[dict[str, TransformState], dict]:
    rng = np.random.default_rng(args.seed)
    best = clone_states(states)
    reference_states = clone_states(states)
    components = loss_components(objects, best, reference_states, args, room_bounds, floor_y, category_priors)
    best_loss = weighted_total(components, args)
    history = [{"iteration": 0, "total": best_loss, "components": components}]

    max_translation_step = max(room_bounds["x_max"] - room_bounds["x_min"], room_bounds["z_max"] - room_bounds["z_min"])
    step_schedule = [
        np.asarray([0.18, 0.18 * max_translation_step, 0.12, 0.18 * max_translation_step, math.radians(12.0)]),
        np.asarray([0.08, 0.08 * max_translation_step, 0.05, 0.08 * max_translation_step, math.radians(5.0)]),
        np.asarray([0.03, 0.03 * max_translation_step, 0.02, 0.03 * max_translation_step, math.radians(2.0)]),
    ]

    object_ids = [obj.object_id for obj in objects]
    for iteration in range(1, args.iterations + 1):
        step = step_schedule[min(len(step_schedule) - 1, int(iteration / max(args.iterations, 1) * len(step_schedule)))]
        candidate = clone_states(best)
        object_id = str(rng.choice(object_ids))
        state = candidate[object_id]
        delta = rng.normal(0.0, step)
        state.log_scale = float(np.clip(state.log_scale + delta[0], math.log(args.min_scale), math.log(args.max_scale)))
        state.tx += float(delta[1])
        state.ty += float(delta[2])
        state.tz += float(delta[3])
        state.yaw += float(delta[4])

        cand_components = loss_components(
            objects,
            candidate,
            reference_states,
            args,
            room_bounds,
            floor_y,
            category_priors,
        )
        cand_loss = weighted_total(cand_components, args)
        if cand_loss < best_loss:
            best = candidate
            best_loss = cand_loss
            components = cand_components
            history.append({"iteration": iteration, "total": best_loss, "components": components})

    return best, {"total": best_loss, "components": components, "accepted_history": history}


def object_record(
    obj: SourceObject,
    state: TransformState,
    room_bounds: dict[str, float],
    floor_y: float,
    up_axis: str,
) -> dict:
    bounds = transformed_bounds(obj.bounds, state)
    size = bounds[1] - bounds[0]
    center = 0.5 * (bounds[0] + bounds[1])
    up_idx = AXIS_TO_INDEX[up_axis]
    inside = (
        bounds[0, 0] >= room_bounds["x_min"]
        and bounds[1, 0] <= room_bounds["x_max"]
        and bounds[0, 2] >= room_bounds["z_min"]
        and bounds[1, 2] <= room_bounds["z_max"]
    )
    return {
        "id": obj.object_id,
        "kind": obj.kind,
        "category": obj.category,
        "paths": [str(path) for path in obj.paths],
        "frames": list(obj.frame_indices),
        "transform": state.as_dict(),
        "bbox_center": center.tolist(),
        "bbox_size": size.tolist(),
        "bbox_min": bounds[0].tolist(),
        "bbox_max": bounds[1].tolist(),
        "support_error": float(bounds[0, up_idx] - floor_y),
        "inside_room": bool(inside),
    }


def bounds_record(
    *,
    object_id: str,
    kind: str,
    category: str | None,
    path: Path,
    frame: int | None,
    bounds: np.ndarray,
    state: TransformState,
    pivot: np.ndarray,
    room_bounds: dict[str, float],
    floor_y: float,
    up_axis: str,
) -> dict:
    transformed = transformed_bounds_with_pivot(bounds, state, pivot)
    size = transformed[1] - transformed[0]
    center = 0.5 * (transformed[0] + transformed[1])
    up_idx = AXIS_TO_INDEX[up_axis]
    inside = (
        transformed[0, 0] >= room_bounds["x_min"]
        and transformed[1, 0] <= room_bounds["x_max"]
        and transformed[0, 2] >= room_bounds["z_min"]
        and transformed[1, 2] <= room_bounds["z_max"]
    )
    return {
        "id": object_id,
        "kind": kind,
        "category": category,
        "path": str(path),
        "frame": frame,
        "transform": state.as_dict(),
        "transform_matrix": transform_matrix(state, pivot).tolist(),
        "bbox_center": center.tolist(),
        "bbox_size": size.tolist(),
        "bbox_min": transformed[0].tolist(),
        "bbox_max": transformed[1].tolist(),
        "support_error": float(transformed[0, up_idx] - floor_y),
        "inside_room": bool(inside),
    }


def records_for_frame(
    objects: list[SourceObject],
    states: dict[str, TransformState],
    room_bounds: dict[str, float],
    floor_y: float,
    up_axis: str,
    frame: int,
) -> list[dict]:
    records = []
    for obj in objects:
        state = states[obj.object_id]
        pivot = 0.5 * (obj.bounds[0] + obj.bounds[1])
        if obj.kind == "static":
            records.append(
                bounds_record(
                    object_id=obj.object_id,
                    kind=obj.kind,
                    category=obj.category,
                    path=obj.paths[0],
                    frame=None,
                    bounds=obj.bounds,
                    state=state,
                    pivot=pivot,
                    room_bounds=room_bounds,
                    floor_y=floor_y,
                    up_axis=up_axis,
                )
            )
            continue

        for path, frame_idx in zip(obj.paths, obj.frame_indices):
            if frame_idx == frame:
                records.append(
                    bounds_record(
                        object_id=obj.object_id,
                        kind=obj.kind,
                        category=obj.category,
                        path=path,
                        frame=frame_idx,
                        bounds=scene_bounds(load_as_scene(path)),
                        state=state,
                        pivot=pivot,
                        room_bounds=room_bounds,
                        floor_y=floor_y,
                        up_axis=up_axis,
                    )
                )
                break
    return records


def dynamic_frame_indices(objects: list[SourceObject]) -> list[int]:
    frames = set()
    for obj in objects:
        if obj.kind == "dynamic":
            frames.update(int(frame) for frame in obj.frame_indices if frame is not None)
    return sorted(frames)


def apply_transform_to_scene(scene: trimesh.Scene, source_bounds: np.ndarray, state: TransformState) -> trimesh.Scene:
    transformed = scene.copy()
    pivot = 0.5 * (source_bounds[0] + source_bounds[1])
    transformed.apply_transform(transform_matrix(state, pivot))
    return transformed


def export_transformed_glbs(objects: list[SourceObject], states: dict[str, TransformState], output_dir: Path) -> None:
    export_root = output_dir / "glb"
    for obj in objects:
        for path, frame in zip(obj.paths, obj.frame_indices):
            scene = load_as_scene(path)
            corrected = apply_transform_to_scene(scene, obj.bounds, states[obj.object_id])
            if obj.kind == "dynamic":
                out_path = export_root / "dynamic" / obj.object_id / f"frame_{int(frame):03d}.glb"
            else:
                out_path = export_root / "scene" / path.name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            corrected.export(out_path)


def transformed_object_scene(obj: SourceObject, state: TransformState, path: Path) -> trimesh.Scene:
    return apply_transform_to_scene(load_as_scene(path), obj.bounds, state)


def combine_scenes(scenes: Iterable[trimesh.Scene]) -> trimesh.Scene:
    combined = trimesh.Scene()
    for idx, scene in enumerate(scenes):
        add_scene_geometries(combined, scene, prefix=f"part_{idx:03d}")
    return combined


def export_composite_glbs(objects: list[SourceObject], states: dict[str, TransformState], output_dir: Path) -> None:
    export_root = output_dir / "glb"
    static_scenes = [
        transformed_object_scene(obj, states[obj.object_id], obj.paths[0])
        for obj in objects
        if obj.kind == "static"
    ]
    if static_scenes:
        scene_dir = export_root / "scene"
        scene_dir.mkdir(parents=True, exist_ok=True)
        combine_scenes(static_scenes).export(scene_dir / "scene_all.glb")
        combine_scenes(static_scenes).export(scene_dir / "scene.glb")

    dynamic_dir = export_root / "dynamic"
    by_frame: dict[int, list[trimesh.Scene]] = {}
    for obj in objects:
        if obj.kind != "dynamic":
            continue
        for path, frame in zip(obj.paths, obj.frame_indices):
            if frame is None:
                continue
            by_frame.setdefault(int(frame), []).append(transformed_object_scene(obj, states[obj.object_id], path))

    for frame, dynamic_scenes in sorted(by_frame.items()):
        frame_scene = combine_scenes(static_scenes + dynamic_scenes)
        dynamic_dir.mkdir(parents=True, exist_ok=True)
        frame_scene.export(dynamic_dir / f"dynamic_scene_frame_{frame:03d}.glb")


def write_debug_gif(layout: dict, objects: list[SourceObject], states: dict[str, TransformState], args: argparse.Namespace, output_dir: Path) -> None:
    frames = dynamic_frame_indices(objects)
    if not frames:
        return

    tmp_dir = output_dir / ".optimized_debug_layout_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    try:
        for frame in frames:
            records = records_for_frame(
                objects,
                states,
                layout["room_bounds"],
                float(layout["floor_y"]),
                args.up_axis,
                frame,
            )
            image_path = tmp_dir / f"optimized_debug_layout_{frame:04d}.png"
            plot_topdown(
                layout=layout,
                records=records,
                out_path=image_path,
                title=f"Optimized COM4D Layout Prior - frame {frame:03d}",
                support_tol=args.support_tol,
            )
            image_paths.append(image_path)

        images = [Image.open(path).convert("P", palette=Image.Palette.ADAPTIVE) for path in image_paths]
        duration_ms = int(round(1000.0 / max(args.gif_fps, 1)))
        gif_path = output_dir / "optimized_debug_layout.gif"
        images[0].save(gif_path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)
        for image in images:
            image.close()
    finally:
        for path in image_paths:
            path.unlink(missing_ok=True)
        tmp_dir.rmdir()


def make_debug_3d_scene(layout: dict, records: list[dict], args: argparse.Namespace) -> trimesh.Scene:
    if args.up_axis != "y":
        raise ValueError("3D debug visualization currently assumes y-up coordinates.")

    b = layout["room_bounds"]
    floor_y = float(layout["floor_y"])
    x_size = b["x_max"] - b["x_min"]
    z_size = b["z_max"] - b["z_min"]
    x_center = 0.5 * (b["x_min"] + b["x_max"])
    z_center = 0.5 * (b["z_min"] + b["z_max"])
    height = float(args.room_height)
    wall_t = 0.035
    floor_t = 0.025
    scene = trimesh.Scene()

    add_box(
        scene,
        center=[x_center, floor_y - floor_t / 2.0, z_center],
        extents=[x_size, floor_t, z_size],
        rgba=rgba((80, 190, 130), args.floor_alpha),
        name="optimized_layout_floor",
    )
    add_box(
        scene,
        center=[b["x_min"] - wall_t / 2.0, floor_y + height / 2.0, z_center],
        extents=[wall_t, height, z_size],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="optimized_layout_wall_x_min",
    )
    add_box(
        scene,
        center=[b["x_max"] + wall_t / 2.0, floor_y + height / 2.0, z_center],
        extents=[wall_t, height, z_size],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="optimized_layout_wall_x_max",
    )
    add_box(
        scene,
        center=[x_center, floor_y + height / 2.0, b["z_min"] - wall_t / 2.0],
        extents=[x_size, height, wall_t],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="optimized_layout_wall_z_min",
    )
    add_box(
        scene,
        center=[x_center, floor_y + height / 2.0, b["z_max"] + wall_t / 2.0],
        extents=[x_size, height, wall_t],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="optimized_layout_wall_z_max",
    )

    for rec in records:
        source = load_as_scene(Path(rec["path"]))
        matrix = np.asarray(rec["transform_matrix"], dtype=np.float64)
        source = source.copy()
        source.apply_transform(matrix)
        add_scene_geometries(scene, source, prefix=f"mesh_{rec['id']}")

        center = np.asarray(rec["bbox_center"], dtype=np.float64)
        size = np.maximum(np.asarray(rec["bbox_size"], dtype=np.float64), 1e-4)
        color = (44, 160, 44) if rec["inside_room"] else (214, 39, 40)
        if abs(float(rec["support_error"])) > args.support_tol:
            color = (255, 127, 14)
        add_box(scene, center=center, extents=size, rgba=rgba(color, args.bbox_alpha), name=f"bbox_{rec['id']}")

        bottom = center.copy()
        bottom[1] = float(rec["bbox_min"][1])
        floor_point = bottom.copy()
        floor_point[1] = floor_y
        add_support_line(scene, start=bottom, end=floor_point, rgba=rgba(color, 0.75), name=f"support_{rec['id']}")

    return scene


def write_debug_3d(layout: dict, objects: list[SourceObject], states: dict[str, TransformState], args: argparse.Namespace, output_dir: Path) -> None:
    records = records_for_frame(objects, states, layout["room_bounds"], float(layout["floor_y"]), args.up_axis, args.frame)
    scene = make_debug_3d_scene(layout, records, args)
    scene_path = output_dir / "optimized_debug_layout_scene.glb"
    scene.export(scene_path)
    print(f"Wrote {scene_path}")

    if args.debug_3d_gif:
        frames = render_views_around_mesh(
            scene,
            num_views=args.num_views,
            radius=args.camera_radius,
            image_size=(args.render_size, args.render_size),
            light_intensity=5.0,
            bg_color=(255, 255, 255, 255),
        )
        gif_path = output_dir / "optimized_debug_layout_scene.gif"
        export_renderings(frames, str(gif_path), fps=args.gif_fps)
        print(f"Wrote {gif_path}")


def write_debug_layout_json(
    output_dir: Path,
    args: argparse.Namespace,
    objects: list[SourceObject],
    states: dict[str, TransformState],
    room_bounds: dict[str, float],
    floor_y: float,
    optimization: dict,
    category_priors: dict,
) -> dict:
    records = [
        object_record(obj, states[obj.object_id], room_bounds, floor_y, args.up_axis)
        for obj in objects
    ]
    layout = {
        "source_inference_dir": str(args.inference_dir),
        "floor_y": floor_y,
        "floor_source": "estimated_object_bottoms" if args.estimate_floor else "argument",
        "room_bounds": room_bounds,
        "room_bounds_source": "estimated_object_footprint" if args.auto_room_bounds else "argument",
        "up_axis": args.up_axis,
        "optimization": optimization,
        "weights": {
            "visual": args.lambda_visual,
            "floor": args.lambda_floor,
            "float": args.lambda_float,
            "size": args.lambda_size,
            "layout": args.lambda_layout,
            "overlap": args.lambda_overlap,
            "wall_align": args.lambda_wall_align,
            "human_scale": args.lambda_human_scale,
        },
        "category_priors": category_priors,
        "objects": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "optimized_scene_layout.json").open("w") as f:
        json.dump(layout, f, indent=2)
    if args.write_debug_layout:
        plot_records = []
        for rec in records:
            plot_rec = dict(rec)
            plot_rec["frame"] = None
            plot_records.append(plot_rec)
        plot_topdown(
            layout=layout,
            records=plot_records,
            out_path=output_dir / "optimized_debug_layout.png",
            title="Optimized COM4D Layout Prior",
            support_tol=args.support_tol,
        )
    return layout


def main() -> None:
    args = parse_args()
    if args.debug_3d_gif:
        args.debug_3d = True
    if args.up_axis != "y":
        raise ValueError("This first optimizer version assumes y-up COM4D GLBs.")
    if args.x_max <= args.x_min:
        raise ValueError("--x-max must be greater than --x-min.")
    if args.z_max <= args.z_min:
        raise ValueError("--z-max must be greater than --z-min.")

    output_dir = args.output_dir or (args.inference_dir / "optimized_layout_prior")
    labels = normalize_label_map(load_json(args.labels_json, {}))
    category_priors = DEFAULT_CATEGORY_PRIORS | load_json(args.category_priors_json, {})
    objects = collect_objects(args, labels)
    source_paths = source_paths_from_objects(objects)

    if args.auto_room_bounds:
        room_bounds = estimate_room_bounds(
            source_paths,
            margin=args.room_margin,
            min_width=args.min_room_width,
            min_depth=args.min_room_depth,
        )
    else:
        room_bounds = {"x_min": args.x_min, "x_max": args.x_max, "z_min": args.z_min, "z_max": args.z_max}

    floor_y = args.floor_y
    if args.estimate_floor:
        floor_y = estimate_floor_y(source_paths, args.up_axis, args.floor_percentile)

    states = initial_states(objects, args, room_bounds, floor_y)
    states, optimization = optimize(objects, states, args, room_bounds, floor_y, category_priors)
    layout = write_debug_layout_json(output_dir, args, objects, states, room_bounds, floor_y, optimization, category_priors)
    if args.debug_gif:
        write_debug_gif(layout, objects, states, args, output_dir)
    if args.debug_3d:
        write_debug_3d(layout, objects, states, args, output_dir)
    if args.export_glbs:
        export_transformed_glbs(objects, states, output_dir)
        if args.export_composites:
            export_composite_glbs(objects, states, output_dir)

    print(f"Wrote {output_dir / 'optimized_scene_layout.json'}")
    if args.write_debug_layout:
        print(f"Wrote {output_dir / 'optimized_debug_layout.png'}")
    if args.debug_gif:
        print(f"Wrote {output_dir / 'optimized_debug_layout.gif'}")
    if args.export_glbs:
        print(f"Wrote transformed GLBs under {output_dir / 'glb'}")
        if args.export_composites:
            print(f"Wrote optimized composite GLBs under {output_dir / 'glb'}")


if __name__ == "__main__":
    main()
