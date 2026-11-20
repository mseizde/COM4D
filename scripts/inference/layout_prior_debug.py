#!/usr/bin/env python3
"""
Create a simple HY-Pano-lite room layout prior from COM4D GLB outputs.

This is a debug/postprocess utility. It does not change COM4D inference; it
loads exported object meshes, checks them against a canonical room frame, and
optionally writes snap-to-floor corrected copies for visualization.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.patches import Rectangle
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.utils.render_utils import export_renderings, render_views_around_mesh


AXIS_TO_INDEX = {"x": 0, "y": 1, "z": 2}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build a simple canonical room prior and debug layout visualization for COM4D outputs."
    )
    ap.add_argument("--inference-dir", type=Path, required=True, help="COM4D inference output directory.")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for scene_layout.json and debug plots. Defaults to <inference-dir>/layout_prior.",
    )
    ap.add_argument("--floor-y", type=float, default=0.0, help="Canonical floor height along --up-axis.")
    ap.add_argument(
        "--estimate-floor",
        action="store_true",
        help="Estimate floor height from object bottom coordinates before computing support errors.",
    )
    ap.add_argument(
        "--floor-percentile",
        type=float,
        default=5.0,
        help="Bottom-coordinate percentile used by --estimate-floor.",
    )
    ap.add_argument("--x-min", type=float, default=-3.0, help="Canonical room minimum x.")
    ap.add_argument("--x-max", type=float, default=3.0, help="Canonical room maximum x.")
    ap.add_argument("--z-min", type=float, default=0.0, help="Canonical room minimum z.")
    ap.add_argument("--z-max", type=float, default=6.0, help="Canonical room maximum z.")
    ap.add_argument(
        "--auto-room-bounds",
        action="store_true",
        help="Estimate x/z room bounds from the object footprint instead of using --x-min/--x-max/--z-min/--z-max.",
    )
    ap.add_argument("--room-margin", type=float, default=0.35, help="Footprint margin used by --auto-room-bounds.")
    ap.add_argument("--min-room-width", type=float, default=1.8, help="Minimum x size used by --auto-room-bounds.")
    ap.add_argument("--min-room-depth", type=float, default=1.8, help="Minimum z size used by --auto-room-bounds.")
    ap.add_argument("--up-axis", choices=("x", "y", "z"), default="y", help="World up axis.")
    ap.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Dynamic frame index used for debug_layout.png and static+dynamic summary.",
    )
    ap.add_argument(
        "--include-static",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include scene/scene_*.glb static parts when present.",
    )
    ap.add_argument(
        "--include-dynamic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include dynamic/object_*/frame_*.glb object tracks when present.",
    )
    ap.add_argument(
        "--debug-gif",
        action="store_true",
        help="Write debug_layout.gif showing the top-down dynamic layout over time.",
    )
    ap.add_argument(
        "--debug-3d",
        action="store_true",
        help="Write debug_layout_scene.glb with canonical room bounds, object meshes, bboxes, and support lines.",
    )
    ap.add_argument(
        "--debug-3d-gif",
        action="store_true",
        help="Render debug_layout_scene.gif from the 3D debug GLB.",
    )
    ap.add_argument("--render-size", type=int, default=512, help="3D debug GIF render size.")
    ap.add_argument("--num-views", type=int, default=36, help="Number of views for the 3D debug GIF.")
    ap.add_argument("--camera-radius", type=float, default=6.0, help="Camera radius for the 3D debug GIF.")
    ap.add_argument("--gif-fps", type=int, default=10, help="Frame rate for debug_layout.gif.")
    ap.add_argument("--room-height", type=float, default=3.0, help="Canonical room height for 3D debug visualization.")
    ap.add_argument(
        "--fit-objects-to-room",
        action="store_true",
        help="Uniformly scale and translate object geometry into the chosen room bounds before computing layout records.",
    )
    ap.add_argument(
        "--fit-ratio",
        type=float,
        default=0.65,
        help="Fraction of the room footprint occupied by generated objects when --fit-objects-to-room is enabled.",
    )
    ap.add_argument("--min-scale", type=float, default=0.05, help="Minimum object fit scale.")
    ap.add_argument("--max-scale", type=float, default=20.0, help="Maximum object fit scale.")
    ap.add_argument(
        "--floor-clearance",
        type=float,
        default=0.0,
        help="Extra clearance above floor after --fit-objects-to-room.",
    )
    ap.add_argument("--floor-alpha", type=float, default=0.22, help="Transparent floor alpha for 3D debug visualization.")
    ap.add_argument("--wall-alpha", type=float, default=0.10, help="Transparent wall alpha for 3D debug visualization.")
    ap.add_argument("--bbox-alpha", type=float, default=0.16, help="Transparent bbox alpha for 3D debug visualization.")
    ap.add_argument(
        "--snap-to-floor",
        action="store_true",
        help="Export snap-to-floor corrected GLBs under <output-dir>/snapped.",
    )
    ap.add_argument(
        "--support-tol",
        type=float,
        default=0.05,
        help="Absolute support error below this threshold is shown as supported.",
    )
    return ap.parse_args()


def load_as_scene(path: Path) -> trimesh.Scene:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        return loaded
    if isinstance(loaded, trimesh.Trimesh):
        return trimesh.Scene(loaded)
    raise TypeError(f"Unsupported geometry type loaded from {path}: {type(loaded)!r}")


def scene_bounds(scene: trimesh.Scene) -> np.ndarray:
    bounds = np.asarray(scene.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Scene has invalid bounds.")
    return bounds


def transform_bounds(bounds: np.ndarray, scale: float, translation: Iterable[float]) -> np.ndarray:
    translation = np.asarray(translation, dtype=np.float64)
    return bounds * float(scale) + translation[None, :]


def bbox_from_bounds(bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vmin = bounds[0]
    vmax = bounds[1]
    center = 0.5 * (vmin + vmax)
    size = vmax - vmin
    return center, size, vmin, vmax


def frame_index(path: Path) -> int:
    match = re.search(r"frame_(\d+)\.glb$", path.name)
    if match is None:
        return -1
    return int(match.group(1))


def static_object_paths(inference_dir: Path) -> list[Path]:
    scene_dir = inference_dir / "scene"
    if not scene_dir.exists():
        return []
    paths = sorted(scene_dir.glob("scene_*.glb"))
    return [p for p in paths if p.name not in {"scene_all.glb"}]


def dynamic_object_paths(inference_dir: Path) -> dict[str, list[Path]]:
    dynamic_dir = inference_dir / "dynamic"
    if not dynamic_dir.exists():
        return {}

    tracks: dict[str, list[Path]] = {}
    for obj_dir in sorted(dynamic_dir.glob("object_*")):
        if obj_dir.is_dir():
            frames = sorted(obj_dir.glob("frame_*.glb"), key=frame_index)
            if frames:
                tracks[obj_dir.name] = frames
    return tracks


def selected_object_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    if args.include_static:
        paths.extend(static_object_paths(args.inference_dir))
    if args.include_dynamic:
        for frames in dynamic_object_paths(args.inference_dir).values():
            paths.extend(frames)
    return paths


def estimate_floor_y(paths: Iterable[Path], up_axis: str, percentile: float) -> float:
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("--floor-percentile must be in [0, 100].")
    up_idx = AXIS_TO_INDEX[up_axis]
    bottoms = []
    for path in paths:
        try:
            bottoms.append(float(scene_bounds(load_as_scene(path))[0, up_idx]))
        except ValueError:
            continue
    if not bottoms:
        raise RuntimeError("Could not estimate floor: no valid object bounds found.")
    return float(np.percentile(np.asarray(bottoms, dtype=np.float64), percentile))


def expand_interval(vmin: float, vmax: float, min_size: float) -> tuple[float, float]:
    size = vmax - vmin
    if size >= min_size:
        return vmin, vmax
    center = 0.5 * (vmin + vmax)
    half = 0.5 * min_size
    return center - half, center + half


def estimate_room_bounds(
    paths: Iterable[Path],
    *,
    margin: float,
    min_width: float,
    min_depth: float,
) -> dict[str, float]:
    if margin < 0.0:
        raise ValueError("--room-margin must be non-negative.")
    if min_width <= 0.0 or min_depth <= 0.0:
        raise ValueError("--min-room-width and --min-room-depth must be positive.")

    mins = []
    maxs = []
    for path in paths:
        try:
            bounds = scene_bounds(load_as_scene(path))
        except ValueError:
            continue
        mins.append(bounds[0])
        maxs.append(bounds[1])

    if not mins:
        raise RuntimeError("Could not estimate room bounds: no valid object bounds found.")

    vmin = np.asarray(mins, dtype=np.float64).min(axis=0)
    vmax = np.asarray(maxs, dtype=np.float64).max(axis=0)
    x_min, x_max = expand_interval(float(vmin[0] - margin), float(vmax[0] + margin), min_width)
    z_min, z_max = expand_interval(float(vmin[2] - margin), float(vmax[2] + margin), min_depth)
    return {
        "x_min": x_min,
        "x_max": x_max,
        "z_min": z_min,
        "z_max": z_max,
    }


def aggregate_bounds(paths: Iterable[Path]) -> np.ndarray:
    mins = []
    maxs = []
    for path in paths:
        try:
            bounds = scene_bounds(load_as_scene(path))
        except ValueError:
            continue
        mins.append(bounds[0])
        maxs.append(bounds[1])
    if not mins:
        raise RuntimeError("Could not compute aggregate bounds: no valid object bounds found.")
    return np.stack(
        [
            np.asarray(mins, dtype=np.float64).min(axis=0),
            np.asarray(maxs, dtype=np.float64).max(axis=0),
        ],
        axis=0,
    )


def compute_object_fit_transform(
    *,
    object_bounds: np.ndarray,
    room_bounds: dict[str, float],
    floor_y: float,
    up_axis: str,
    fit_ratio: float,
    min_scale: float,
    max_scale: float,
    floor_clearance: float,
) -> dict:
    if up_axis != "y":
        raise ValueError("--fit-objects-to-room currently assumes y-up coordinates.")
    if fit_ratio <= 0.0:
        raise ValueError("--fit-ratio must be positive.")
    if min_scale <= 0.0 or max_scale <= 0.0 or max_scale < min_scale:
        raise ValueError("Scale bounds must be positive and max-scale must be >= min-scale.")

    object_size = object_bounds[1] - object_bounds[0]
    room_width = room_bounds["x_max"] - room_bounds["x_min"]
    room_depth = room_bounds["z_max"] - room_bounds["z_min"]
    raw_scale = min(
        fit_ratio * room_width / max(float(object_size[0]), 1e-8),
        fit_ratio * room_depth / max(float(object_size[2]), 1e-8),
    )
    scale = float(np.clip(raw_scale, min_scale, max_scale))

    object_center = 0.5 * (object_bounds[0] + object_bounds[1])
    room_center_x = 0.5 * (room_bounds["x_min"] + room_bounds["x_max"])
    room_center_z = 0.5 * (room_bounds["z_min"] + room_bounds["z_max"])
    translation = np.array(
        [
            room_center_x - scale * object_center[0],
            floor_y + floor_clearance - scale * object_bounds[0, 1],
            room_center_z - scale * object_center[2],
        ],
        dtype=np.float64,
    )

    return {
        "scale": scale,
        "raw_scale": float(raw_scale),
        "translation": translation.tolist(),
        "fit_ratio": fit_ratio,
        "floor_clearance": floor_clearance,
        "object_bounds_before": object_bounds.tolist(),
        "object_bounds_after": transform_bounds(object_bounds, scale, translation).tolist(),
    }


def inside_room(vmin: np.ndarray, vmax: np.ndarray, bounds: dict[str, float]) -> bool:
    return bool(
        vmin[0] >= bounds["x_min"]
        and vmax[0] <= bounds["x_max"]
        and vmin[2] >= bounds["z_min"]
        and vmax[2] <= bounds["z_max"]
    )


def object_record(
    *,
    object_id: str,
    path: Path,
    kind: str,
    frame: int | None,
    bounds: np.ndarray,
    room_bounds: dict[str, float],
    floor_y: float,
    up_axis: str,
) -> dict:
    center, size, vmin, vmax = bbox_from_bounds(bounds)
    up_idx = AXIS_TO_INDEX[up_axis]
    return {
        "id": object_id,
        "kind": kind,
        "frame": frame,
        "path": str(path),
        "bbox_center": center.tolist(),
        "bbox_size": size.tolist(),
        "bbox_min": vmin.tolist(),
        "bbox_max": vmax.tolist(),
        "support_error": float(vmin[up_idx] - floor_y),
        "inside_room": inside_room(vmin, vmax, room_bounds),
    }


def snap_scene_to_floor(scene: trimesh.Scene, floor_y: float, up_axis: str) -> tuple[trimesh.Scene, float]:
    bounds = scene_bounds(scene)
    up_idx = AXIS_TO_INDEX[up_axis]
    dy = float(floor_y - bounds[0, up_idx])
    snapped = scene.copy()
    translation = np.zeros(3, dtype=np.float64)
    translation[up_idx] = dy
    snapped.apply_translation(translation)
    return snapped, dy


def apply_layout_transform(scene: trimesh.Scene, transform: dict | None) -> trimesh.Scene:
    if transform is None:
        return scene
    transformed = scene.copy()
    matrix = np.eye(4)
    matrix[:3, :3] *= float(transform["scale"])
    matrix[:3, 3] = np.asarray(transform["translation"], dtype=np.float64)
    transformed.apply_transform(matrix)
    return transformed


def set_mesh_rgba(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
    mesh = mesh.copy()
    color = np.asarray(rgba, dtype=np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=color)
    return mesh


def add_scene_geometries(target: trimesh.Scene, source: trimesh.Scene, prefix: str) -> None:
    for idx, geom in enumerate(source.dump(concatenate=False)):
        if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
            target.add_geometry(geom, geom_name=f"{prefix}_{idx:03d}")


def add_box(
    scene: trimesh.Scene,
    *,
    center: Iterable[float],
    extents: Iterable[float],
    rgba: tuple[int, int, int, int],
    name: str,
) -> None:
    transform = np.eye(4)
    transform[:3, 3] = np.asarray(center, dtype=np.float64)
    box = trimesh.creation.box(extents=np.asarray(extents, dtype=np.float64), transform=transform)
    scene.add_geometry(set_mesh_rgba(box, rgba), geom_name=name)


def add_support_line(
    scene: trimesh.Scene,
    *,
    start: np.ndarray,
    end: np.ndarray,
    rgba: tuple[int, int, int, int],
    name: str,
) -> None:
    if np.linalg.norm(end - start) < 1e-5:
        return
    try:
        cyl = trimesh.creation.cylinder(radius=0.015, segment=np.stack([start, end], axis=0), sections=12)
    except TypeError:
        return
    scene.add_geometry(set_mesh_rgba(cyl, rgba), geom_name=name)


def rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(np.clip(alpha, 0.0, 1.0) * 255)))


def write_snapped(scene: trimesh.Scene, out_path: Path, floor_y: float, up_axis: str) -> float:
    snapped, dy = snap_scene_to_floor(scene, floor_y, up_axis)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapped.export(out_path)
    return dy


def summarize_objects(records: Iterable[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[rec["id"]].append(rec)

    summaries = []
    for object_id, items in sorted(grouped.items()):
        mins = np.asarray([item["bbox_min"] for item in items], dtype=np.float64)
        maxs = np.asarray([item["bbox_max"] for item in items], dtype=np.float64)
        support = np.asarray([item["support_error"] for item in items], dtype=np.float64)
        inside = [bool(item["inside_room"]) for item in items]
        vmin = mins.min(axis=0)
        vmax = maxs.max(axis=0)
        center, size, _, _ = bbox_from_bounds(np.stack([vmin, vmax], axis=0))
        summaries.append(
            {
                "id": object_id,
                "kind": items[0]["kind"],
                "num_frames": len(items),
                "bbox_center": center.tolist(),
                "bbox_size": size.tolist(),
                "support_error_min": float(support.min()),
                "support_error_max": float(support.max()),
                "support_error_mean": float(support.mean()),
                "inside_room_all_frames": bool(all(inside)),
                "inside_room_fraction": float(np.mean(inside)),
            }
        )
    return summaries


def color_for_record(rec: dict, support_tol: float) -> str:
    if not rec["inside_room"]:
        return "#d62728"
    if abs(float(rec["support_error"])) > support_tol:
        return "#ff7f0e"
    return "#2ca02c"


def plot_topdown(
    *,
    layout: dict,
    records: list[dict],
    out_path: Path,
    title: str,
    support_tol: float,
) -> None:
    b = layout["room_bounds"]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(
        Rectangle(
            (b["x_min"], b["z_min"]),
            b["x_max"] - b["x_min"],
            b["z_max"] - b["z_min"],
            fill=False,
            linewidth=2.5,
            edgecolor="black",
        )
    )

    for rec in records:
        cx, _, cz = rec["bbox_center"]
        sx, _, sz = rec["bbox_size"]
        color = color_for_record(rec, support_tol)
        ax.add_patch(
            Rectangle(
                (cx - sx / 2.0, cz - sz / 2.0),
                sx,
                sz,
                fill=False,
                linewidth=1.8,
                edgecolor=color,
            )
        )
        ax.text(cx, cz, rec["id"], fontsize=7, ha="center", va="center", color=color)

    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    pad = 0.5
    ax.set_xlim(b["x_min"] - pad, b["x_max"] + pad)
    ax.set_ylim(b["z_min"] - pad, b["z_max"] + pad)
    ax.grid(True, linewidth=0.4, alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def collect_layout(args: argparse.Namespace, output_dir: Path) -> dict:
    room_bounds = {
        "x_min": args.x_min,
        "x_max": args.x_max,
        "z_min": args.z_min,
        "z_max": args.z_max,
    }
    layout = {
        "source_inference_dir": str(args.inference_dir),
        "floor_y": args.floor_y,
        "floor_source": "estimated_object_bottoms" if args.estimate_floor else "argument",
        "floor_percentile": args.floor_percentile if args.estimate_floor else None,
        "room_bounds_source": "estimated_object_footprint" if args.auto_room_bounds else "argument",
        "room_margin": args.room_margin if args.auto_room_bounds else None,
        "object_transform": args.object_transform,
        "up_axis": args.up_axis,
        "room_bounds": room_bounds,
        "objects": [],
        "object_summaries": [],
    }

    if args.include_static:
        for path in static_object_paths(args.inference_dir):
            scene = apply_layout_transform(load_as_scene(path), args.object_transform)
            rec = object_record(
                object_id=path.stem,
                path=path,
                kind="static",
                frame=None,
                bounds=scene_bounds(scene),
                room_bounds=room_bounds,
                floor_y=args.floor_y,
                up_axis=args.up_axis,
            )
            if args.snap_to_floor:
                out_path = output_dir / "snapped" / "scene" / path.name
                rec["snap_to_floor_dy"] = write_snapped(scene, out_path, args.floor_y, args.up_axis)
                rec["snapped_path"] = str(out_path)
            layout["objects"].append(rec)

    if args.include_dynamic:
        for object_id, paths in dynamic_object_paths(args.inference_dir).items():
            for path in paths:
                scene = apply_layout_transform(load_as_scene(path), args.object_transform)
                frame = frame_index(path)
                rec = object_record(
                    object_id=object_id,
                    path=path,
                    kind="dynamic",
                    frame=frame,
                    bounds=scene_bounds(scene),
                    room_bounds=room_bounds,
                    floor_y=args.floor_y,
                    up_axis=args.up_axis,
                )
                if args.snap_to_floor:
                    out_path = output_dir / "snapped" / "dynamic" / object_id / path.name
                    rec["snap_to_floor_dy"] = write_snapped(scene, out_path, args.floor_y, args.up_axis)
                    rec["snapped_path"] = str(out_path)
                layout["objects"].append(rec)

    layout["object_summaries"] = summarize_objects(layout["objects"])
    return layout


def records_for_frame(layout: dict, frame: int) -> list[dict]:
    records = []
    for rec in layout["objects"]:
        if rec["kind"] == "static" or rec["frame"] == frame:
            records.append(rec)
    return records


def write_debug_gif(layout: dict, output_dir: Path, support_tol: float, fps: int) -> None:
    frames = sorted({rec["frame"] for rec in layout["objects"] if rec["frame"] is not None})
    if not frames:
        return

    tmp_dir = output_dir / ".debug_layout_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    for frame in frames:
        image_path = tmp_dir / f"debug_layout_{frame:04d}.png"
        plot_topdown(
            layout=layout,
            records=records_for_frame(layout, frame),
            out_path=image_path,
            title=f"COM4D Layout Prior - frame {frame:03d}",
            support_tol=support_tol,
        )
        image_paths.append(image_path)

    images = [Image.open(path).convert("P", palette=Image.Palette.ADAPTIVE) for path in image_paths]
    gif_path = output_dir / "debug_layout.gif"
    duration_ms = int(round(1000.0 / max(fps, 1)))
    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)

    for image in images:
        image.close()
    for path in image_paths:
        path.unlink(missing_ok=True)
    tmp_dir.rmdir()


def make_debug_3d_scene(args: argparse.Namespace, layout: dict, records: list[dict]) -> trimesh.Scene:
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
        name="layout_floor",
    )
    add_box(
        scene,
        center=[b["x_min"] - wall_t / 2.0, floor_y + height / 2.0, z_center],
        extents=[wall_t, height, z_size],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="layout_wall_x_min",
    )
    add_box(
        scene,
        center=[b["x_max"] + wall_t / 2.0, floor_y + height / 2.0, z_center],
        extents=[wall_t, height, z_size],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="layout_wall_x_max",
    )
    add_box(
        scene,
        center=[x_center, floor_y + height / 2.0, b["z_min"] - wall_t / 2.0],
        extents=[x_size, height, wall_t],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="layout_wall_z_min",
    )
    add_box(
        scene,
        center=[x_center, floor_y + height / 2.0, b["z_max"] + wall_t / 2.0],
        extents=[x_size, height, wall_t],
        rgba=rgba((80, 145, 230), args.wall_alpha),
        name="layout_wall_z_max",
    )

    for rec in records:
        source = apply_layout_transform(load_as_scene(Path(rec["path"])), layout.get("object_transform"))
        add_scene_geometries(scene, source, prefix=f"mesh_{rec['id']}")

        center = np.asarray(rec["bbox_center"], dtype=np.float64)
        size = np.maximum(np.asarray(rec["bbox_size"], dtype=np.float64), 1e-4)
        color = (44, 160, 44) if rec["inside_room"] else (214, 39, 40)
        if abs(float(rec["support_error"])) > args.support_tol:
            color = (255, 127, 14)
        add_box(
            scene,
            center=center,
            extents=size,
            rgba=rgba(color, args.bbox_alpha),
            name=f"bbox_{rec['id']}",
        )

        bottom = center.copy()
        bottom[1] = float(rec["bbox_min"][1])
        floor_point = bottom.copy()
        floor_point[1] = floor_y
        add_support_line(
            scene,
            start=bottom,
            end=floor_point,
            rgba=rgba(color, 0.75),
            name=f"support_{rec['id']}",
        )

    return scene


def write_debug_3d(layout: dict, args: argparse.Namespace, output_dir: Path) -> None:
    scene = make_debug_3d_scene(args, layout, records_for_frame(layout, args.frame))
    scene_path = output_dir / "debug_layout_scene.glb"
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
        gif_path = output_dir / "debug_layout_scene.gif"
        export_renderings(frames, str(gif_path), fps=args.gif_fps)
        print(f"Wrote {gif_path}")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or (args.inference_dir / "layout_prior")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.x_max <= args.x_min:
        raise ValueError("--x-max must be greater than --x-min.")
    if args.z_max <= args.z_min:
        raise ValueError("--z-max must be greater than --z-min.")
    if args.auto_room_bounds:
        paths = selected_object_paths(args)
        bounds = estimate_room_bounds(
            paths,
            margin=args.room_margin,
            min_width=args.min_room_width,
            min_depth=args.min_room_depth,
        )
        args.x_min = bounds["x_min"]
        args.x_max = bounds["x_max"]
        args.z_min = bounds["z_min"]
        args.z_max = bounds["z_max"]
    if args.estimate_floor:
        args.floor_y = estimate_floor_y(selected_object_paths(args), args.up_axis, args.floor_percentile)
    args.object_transform = None
    if args.fit_objects_to_room:
        room_bounds = {
            "x_min": args.x_min,
            "x_max": args.x_max,
            "z_min": args.z_min,
            "z_max": args.z_max,
        }
        args.object_transform = compute_object_fit_transform(
            object_bounds=aggregate_bounds(selected_object_paths(args)),
            room_bounds=room_bounds,
            floor_y=args.floor_y,
            up_axis=args.up_axis,
            fit_ratio=args.fit_ratio,
            min_scale=args.min_scale,
            max_scale=args.max_scale,
            floor_clearance=args.floor_clearance,
        )
    if args.debug_3d_gif:
        args.debug_3d = True

    layout = collect_layout(args, output_dir)
    layout_path = output_dir / "scene_layout.json"
    with layout_path.open("w") as f:
        json.dump(layout, f, indent=2)

    plot_topdown(
        layout=layout,
        records=records_for_frame(layout, args.frame),
        out_path=output_dir / "debug_layout.png",
        title=f"COM4D Layout Prior - frame {args.frame:03d}",
        support_tol=args.support_tol,
    )
    if args.debug_gif:
        write_debug_gif(layout, output_dir, support_tol=args.support_tol, fps=args.gif_fps)
    if args.debug_3d:
        write_debug_3d(layout, args, output_dir)

    print(f"Wrote {layout_path}")
    print(f"Wrote {output_dir / 'debug_layout.png'}")
    if args.debug_gif:
        print(f"Wrote {output_dir / 'debug_layout.gif'}")
    if args.snap_to_floor:
        print(f"Wrote snapped GLBs under {output_dir / 'snapped'}")


if __name__ == "__main__":
    main()
