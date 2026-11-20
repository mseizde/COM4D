#!/usr/bin/env python3

"""Evaluate SceneGen-style reconstruction metrics for predicted and GT GLBs."""

from __future__ import annotations

import argparse
import csv
from itertools import permutations
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.optimize import least_squares
from sklearn.neighbors import NearestNeighbors


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.utils.metric_utils import (  # noqa: E402
    bbox_iou_3d,
    bbox_overlap_volume,
    bounds_from_mesh_or_scene,
    compute_cd_and_f_score,
    compute_IoU,
    load_mesh_or_scene,
    scene_to_single_mesh,
    similarity_transform_umeyama,
    up_axis_conversion,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", type=Path, required=True, help="COM4D inference output directory.")
    ap.add_argument("--gt-dir", type=Path, required=True, help="Ground-truth GLB root.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Defaults to <pred-dir>/eval_reconstruction.")
    ap.add_argument(
        "--fixed-fit-transforms-json", type=Path, default=None,
        help="Reuse prediction_transform and ground_truth_transform from a first-frame fit sidecar; no alignment is refit.",
    )
    ap.add_argument("--gt-frame-offset", type=int, default=0,
                    help="Subtract this value from GT frame indices before matching prediction frames.")
    ap.add_argument("--num-samples", type=int, default=10000)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--metric", default="l2")
    ap.add_argument("--core-metrics-only", action="store_true",
                    help="Compute CD, F-score, and voxel IoU only; omit bbox IoU and overlap-volume metrics.")
    ap.add_argument("--iou-num-grids", type=int, default=64)
    ap.add_argument("--iou-scale", type=float, default=2.0)
    ap.add_argument(
        "--skip-raw-metrics",
        action="store_true",
        help="With alignment enabled, compute only aligned reconstruction metrics.",
    )
    ap.add_argument(
        "--alignment-only",
        action="store_true",
        help="Fit and save the prediction-to-GT transform, then exit without per-frame reconstruction metrics.",
    )
    ap.add_argument("--skip-voxel-iou", action="store_true", help="Skip voxelization and report voxel IoU as NaN.")
    ap.add_argument(
        "--max-voxel-vertices",
        type=int,
        default=2_000_000,
        help="Skip voxel IoU when either mesh exceeds this vertex count; 0 disables the guard.",
    )
    ap.add_argument(
        "--max-voxel-faces",
        type=int,
        default=4_000_000,
        help="Skip voxel IoU when either mesh exceeds this face count; 0 disables the guard.",
    )
    ap.add_argument(
        "--max-voxel-cells",
        type=int,
        default=16_777_216,
        help="Skip voxel IoU when either mesh's estimated bounding grid exceeds this cell count; 0 disables the guard.",
    )
    ap.add_argument(
        "--alignment",
        choices=("none", "translation", "similarity", "yaw_similarity", "first_frame_similarity", "multi_anchor_similarity"),
        default="none",
        help=(
            "Optional global transform from predicted coordinates to GT coordinates. "
            "similarity fits full trajectory Sim(3); yaw_similarity fits translation, scale, and yaw. "
            "first_frame_similarity matches the COM4D paper protocol; "
            "multi_anchor_similarity robustly fits one Sim(3) from several frames."
        ),
    )
    ap.add_argument(
        "--alignment-up-axis", choices=("x", "y", "z"), default="y",
        help="Target/GT up axis for yaw_similarity.",
    )
    ap.add_argument(
        "--alignment-initial-transform-json", type=Path, default=None,
        help=("Optional reconstruction metrics JSON whose pred_to_gt_transform initializes "
              "first_frame_similarity ICP."),
    )
    ap.add_argument(
        "--alignment-icp-rotation", choices=("full", "yaw"), default="full",
        help="Rotation freedom for first_frame_similarity ICP; yaw mode restricts updates to the configured up axis.",
    )
    ap.add_argument(
        "--alignment-icp-max-correspondence-distance", type=float, default=0.1,
        help="Reject first-frame ICP nearest-neighbor matches beyond this distance (used by yaw-constrained ICP).",
    )
    ap.add_argument(
        "--alignment-icp-max-iterations", type=int, default=2000,
        help="Maximum updates for yaw-constrained first-frame ICP.",
    )
    ap.add_argument(
        "--alignment-icp-tolerance", type=float, default=1e-6,
        help="Absolute RMSE change threshold for yaw-constrained first-frame ICP.",
    )
    ap.add_argument(
        "--alignment-icp-robust-loss-scale", type=float, default=0.05,
        help="Soft-L1 residual scale in scene units for yaw-constrained first-frame ICP.",
    )
    ap.add_argument("--alignment-icp-scale-min-ratio", type=float, default=0.8,
                    help="Minimum uniform-scale ratio to the ICP initializer in yaw-constrained mode.")
    ap.add_argument("--alignment-icp-scale-max-ratio", type=float, default=1.5,
                    help="Maximum uniform-scale ratio to the ICP initializer in yaw-constrained mode.")
    ap.add_argument("--pred-up-axis", choices=("x", "y", "z"), default="y", help="Prediction coordinate up axis before alignment.")
    ap.add_argument("--gt-up-axis", choices=("x", "y", "z"), default="y", help="GT coordinate up axis before alignment.")
    ap.add_argument(
        "--object-assignment",
        choices=("fixed", "best"),
        default="fixed",
        help="Match object tracks by ID or by lowest sequence-level center distance.",
    )
    ap.add_argument(
        "--com-method",
        choices=("vertex_centroid", "volume_center_mass", "bbox_center"),
        default="vertex_centroid",
        help=(
            "Predicted/GT mesh center proxy for translation/similarity alignment and best object assignment. "
            "Matches evaluate_physics.py; bbox_center is retained for old behavior."
        ),
    )
    ap.add_argument(
        "--alignment-samples-per-frame",
        type=int,
        default=1024,
        help="Number of deterministic mesh points used per frame by geometry-based alignment.",
    )
    ap.add_argument(
        "--alignment-anchor-count",
        type=int,
        default=3,
        help="Number of frames used by multi_anchor_similarity.",
    )
    ap.add_argument(
        "--alignment-anchor-policy",
        choices=("early", "early_uniform", "uniform"),
        default="early_uniform",
        help=(
            "Select the first K frames, K frames spread across the first quarter, "
            "or K frames spread across the complete sequence."
        ),
    )
    ap.add_argument(
        "--alignment-trim-fraction",
        type=float,
        default=0.2,
        help="Worst per-frame correspondence fraction discarded by multi_anchor_similarity.",
    )
    ap.add_argument(
        "--alignment-max-iterations",
        type=int,
        default=30,
        help="Maximum robust ICP iterations per initialization for multi_anchor_similarity.",
    )
    ap.add_argument(
        "--alignment-rotation-starts",
        choices=("identity", "cube24"),
        default="cube24",
        help="Rotation initializations used by multi_anchor_similarity.",
    )
    ap.add_argument(
        "--pred-scene-glob",
        default="dynamic/dynamic_scene_frame_*.glb",
        help="Glob relative to --pred-dir for full-scene frame GLBs.",
    )
    ap.add_argument(
        "--gt-scene-glob",
        default="**/frame_*.glb",
        help="Glob relative to --gt-dir for full-scene GT frame GLBs.",
    )
    ap.add_argument(
        "--skip-object-level",
        action="store_true",
        help="Only compute full-scene metrics.",
    )
    ap.add_argument(
        "--allow-empty",
        action="store_true",
        help="Write NaN summaries instead of failing when no GT/pred pairs are found.",
    )
    return ap.parse_args()


def frame_index(path: Path) -> int | None:
    patterns = [
        r"dynamic_scene_frame_(\d+)\.glb$",
        r"frame_(\d+)\.glb$",
        r"frame_(\d+)\.json$",
    ]
    for pattern in patterns:
        match = re.search(pattern, path.name)
        if match is not None:
            return int(match.group(1))
    return None


def path_has_mesh_geometry(path: Path) -> bool:
    try:
        loaded = load_mesh_or_scene(path)
        if isinstance(loaded, trimesh.Trimesh):
            return len(loaded.vertices) > 0
        if isinstance(loaded, trimesh.Scene):
            return any(
                isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) > 0
                for mesh in loaded.dump(concatenate=False)
            )
    except Exception:
        return False
    return False


def dynamic_object_paths(root: Path) -> dict[str, dict[int, Path]]:
    dynamic_dir = root / "dynamic"
    tracks: dict[str, dict[int, Path]] = {}
    if not dynamic_dir.exists():
        return tracks
    for obj_dir in sorted(dynamic_dir.glob("object_*")):
        if not obj_dir.is_dir():
            continue
        frame_map = {}
        for path in sorted(obj_dir.glob("frame_*.glb")):
            idx = frame_index(path)
            if idx is not None and path_has_mesh_geometry(path):
                frame_map[idx] = path
        if frame_map:
            tracks[obj_dir.name] = frame_map
    return tracks


def dynamic_metadata_names(root: Path) -> list[str]:
    metadata_path = root / "physics_metadata.json"
    if not metadata_path.is_file():
        return []
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    objects = metadata.get("objects")
    if isinstance(objects, dict) and objects:
        names = [
            name
            for name, spec in objects.items()
            if isinstance(spec, dict) and bool(spec.get("dynamic", name.startswith("ball_")))
        ]
        render_objects = metadata.get("render_objects")
        if isinstance(render_objects, list):
            order = {name: idx for idx, name in enumerate(render_objects)}
            return sorted(names, key=lambda name: order.get(name, len(order)))
        return sorted(names)
    render_objects = metadata.get("render_objects")
    if isinstance(render_objects, list):
        return [name for name in render_objects if isinstance(name, str) and name.startswith("ball_")]
    return []


def metadata_gt_tracks(root: Path) -> dict[str, dict[int, tuple[Path, Path, str]]]:
    """Return GT object tracks from raw renderer outputs.

    Raw synthetic GT stores canonical meshes as meshes/<object>.glb and per-frame
    poses as transforms/frame_*.json, not necessarily one GLB per frame.
    """
    mesh_dir = root / "meshes"
    transform_dir = root / "transforms"
    object_names = dynamic_metadata_names(root)
    if not object_names:
        object_names = [path.stem for path in sorted(mesh_dir.glob("ball_*.glb"))]
    object_map = {
        f"object_{idx:03d}": (name, mesh_dir / f"{name}.glb")
        for idx, name in enumerate(object_names)
    }
    if not transform_dir.is_dir() or not object_map or not all(path.is_file() for _, path in object_map.values()):
        return {}

    tracks: dict[str, dict[int, tuple[Path, Path, str]]] = {object_id: {} for object_id in object_map}
    for transform_path in sorted(transform_dir.glob("frame_*.json")):
        idx = frame_index(transform_path)
        if idx is None:
            continue
        for object_id, (object_key, mesh_path) in object_map.items():
            tracks[object_id][idx] = (mesh_path, transform_path, object_key)
    return {object_id: frames for object_id, frames in tracks.items() if frames}


def metadata_gt_position_tracks(root: Path) -> dict[str, dict[int, np.ndarray]]:
    metadata_path = root / "physics_metadata.json"
    if not metadata_path.is_file():
        return {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    object_names = dynamic_metadata_names(root)
    if not object_names:
        return {}
    tracks: dict[str, dict[int, np.ndarray]] = {f"object_{idx:03d}": {} for idx, _name in enumerate(object_names)}
    frames = metadata.get("frames")
    if not isinstance(frames, list):
        return {}
    for frame_data in frames:
        if not isinstance(frame_data, dict):
            continue
        frame = frame_data.get("frame")
        if not isinstance(frame, int):
            continue
        objects = frame_data.get("objects") if isinstance(frame_data.get("objects"), dict) else frame_data
        for idx, object_name in enumerate(object_names):
            item = objects.get(object_name) if isinstance(objects, dict) else None
            if not isinstance(item, dict) or "position" not in item:
                continue
            position = np.asarray(item["position"], dtype=np.float64)
            if position.shape == (3,) and np.isfinite(position).all():
                tracks[f"object_{idx:03d}"][frame] = position
    return {object_id: frames for object_id, frames in tracks.items() if frames}


def gt_geometry_names(metadata: dict) -> list[str]:
    render_objects = metadata.get("render_objects")
    if isinstance(render_objects, list):
        return [name for name in render_objects if isinstance(name, str)]
    objects = metadata.get("objects")
    if isinstance(objects, dict):
        return [name for name in objects if isinstance(name, str)]
    return ["ball_0", "ball_1", "floor"]


def metadata_quaternion_matrix(item: dict) -> np.ndarray:
    quat = item.get("quaternion_blender_wxyz")
    if quat is not None:
        return trimesh.transformations.quaternion_matrix(quat)
    quat = item.get("quaternion")
    if quat is None:
        return np.eye(4, dtype=np.float64)
    xyzw = np.asarray(quat, dtype=np.float64)
    if xyzw.shape != (4,) or not np.isfinite(xyzw).all():
        return np.eye(4, dtype=np.float64)
    return trimesh.transformations.quaternion_matrix([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])


def metadata_object_radius(metadata: dict, name: str, spec: dict) -> float:
    radius = spec.get("radius")
    if radius is None and isinstance(metadata.get("ball_radii"), dict):
        radius = metadata["ball_radii"].get(name)
    if radius is None and name.startswith("ball_"):
        radius = metadata.get("ball_radius")
    try:
        value = float(radius)
    except (TypeError, ValueError):
        value = 0.25
    return value if np.isfinite(value) and value > 0.0 else 0.25


def metadata_box_extents(metadata: dict, name: str, spec: dict) -> np.ndarray | None:
    for key in ("extents", "size"):
        value = spec.get(key)
        if value is not None:
            arr = np.asarray(value, dtype=np.float64)
            return arr if arr.shape == (3,) and np.isfinite(arr).all() else None
    for key in ("half_extents", "half_size"):
        value = spec.get(key)
        if value is not None:
            arr = np.asarray(value, dtype=np.float64)
            return 2.0 * arr if arr.shape == (3,) and np.isfinite(arr).all() else None
    props = metadata.get("object_properties")
    if isinstance(props, dict):
        value = props.get(f"{name}_half_extents")
        if value is None and name == "wall":
            value = props.get("wall_half_extents")
        if value is None and name == "occluder_box":
            value = props.get("occluder_box_half_extents")
        if value is not None:
            arr = np.asarray(value, dtype=np.float64)
            return 2.0 * arr if arr.shape == (3,) and np.isfinite(arr).all() else None
    return None


def box_mesh_vertices_faces(center: list[float], size: list[float]) -> tuple[list[list[float]], list[list[int]]]:
    cx, cy, cz = (float(v) for v in center)
    sx, sy, sz = (0.5 * float(v) for v in size)
    vertices = [
        [cx - sx, cy - sy, cz - sz],
        [cx + sx, cy - sy, cz - sz],
        [cx + sx, cy + sy, cz - sz],
        [cx - sx, cy + sy, cz - sz],
        [cx - sx, cy - sy, cz + sz],
        [cx + sx, cy - sy, cz + sz],
        [cx + sx, cy + sy, cz + sz],
        [cx - sx, cy + sy, cz + sz],
    ]
    faces = [
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ]
    return vertices, faces


def combine_mesh_parts(parts: list[tuple[list[list[float]], list[list[int]]]]) -> tuple[list[list[float]], list[list[int]]]:
    vertices = []
    faces = []
    for part_vertices, part_faces in parts:
        offset = len(vertices)
        vertices.extend(part_vertices)
        faces.extend([[a + offset, b + offset, c + offset] for a, b, c in part_faces])
    return vertices, faces


def metadata_cylinder_mesh(spec: dict) -> trimesh.Trimesh:
    return trimesh.creation.cylinder(
        radius=float(spec.get("radius", 0.20)),
        height=float(spec.get("height", spec.get("length", 0.40))),
        sections=int(spec.get("sections", 48)),
    )


def metadata_triangular_ramp_mesh(spec: dict) -> trimesh.Trimesh:
    length, width, height = (float(v) for v in spec.get("size", [1.5, 0.8, 0.35]))
    lx = 0.5 * length
    wy = 0.5 * width
    vertices = np.asarray([
        [-lx, -wy, 0.0], [lx, -wy, 0.0], [lx, -wy, height],
        [-lx, wy, 0.0], [lx, wy, 0.0], [lx, wy, height],
    ], dtype=np.float64)
    faces = np.asarray([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [0, 3, 5], [0, 5, 2], [0, 2, 1], [3, 4, 5]], dtype=np.int64)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def metadata_table_mesh(spec: dict) -> trimesh.Trimesh:
    top_size = spec.get("size", [1.6, 0.9, 0.10])
    top_height = float(spec.get("top_height", 0.58))
    top_thickness = float(spec.get("top_thickness", top_size[2] if len(top_size) > 2 else 0.10))
    leg_radius = float(spec.get("leg_radius", 0.045))
    leg_count = int(spec.get("leg_count", 4))
    parts = [box_mesh_vertices_faces([0.0, 0.0, top_height + 0.5 * top_thickness], [top_size[0], top_size[1], top_thickness])]
    leg_size = [2.0 * leg_radius, 2.0 * leg_radius, top_height]
    if leg_count == 1:
        leg_centers = [[0.0, 0.0, 0.5 * top_height]]
    else:
        inset_x = max(0.0, 0.5 * float(top_size[0]) - 2.5 * leg_radius)
        inset_y = max(0.0, 0.5 * float(top_size[1]) - 2.5 * leg_radius)
        leg_centers = [[sx * inset_x, sy * inset_y, 0.5 * top_height] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    parts.extend(box_mesh_vertices_faces(center, leg_size) for center in leg_centers)
    vertices, faces = combine_mesh_parts(parts)
    return trimesh.Trimesh(vertices=np.asarray(vertices, dtype=np.float64), faces=np.asarray(faces), process=False)


def metadata_canonical_mesh(metadata: dict, name: str) -> trimesh.Trimesh | None:
    objects = metadata.get("objects")
    spec = objects.get(name, {}) if isinstance(objects, dict) and isinstance(objects.get(name), dict) else {}
    kind = str(spec.get("type", ""))
    if name == "floor" or kind == "plane":
        return trimesh.Trimesh(
            vertices=[[-2.5, -2.5, 0.0], [2.5, -2.5, 0.0], [2.5, 2.5, 0.0], [-2.5, 2.5, 0.0]],
            faces=[[0, 1, 2], [0, 2, 3]],
            process=False,
        )
    if name.startswith("ball_") or kind == "sphere":
        return trimesh.creation.icosphere(subdivisions=3, radius=metadata_object_radius(metadata, name, spec))
    if kind in {"box", "cube", "cuboid"} or name in {"wall", "occluder_box"}:
        extents = metadata_box_extents(metadata, name, spec)
        if extents is not None:
            return trimesh.creation.box(extents=extents)
    if kind == "cylinder":
        return metadata_cylinder_mesh(spec)
    if kind in {"triangular_ramp", "ramp"}:
        return metadata_triangular_ramp_mesh(spec)
    if kind == "table":
        return metadata_table_mesh(spec)
    return None


def load_physics_metadata(root: Path) -> dict | None:
    metadata_path = root / "physics_metadata.json"
    if not metadata_path.is_file():
        return None
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return metadata if isinstance(metadata, dict) else None


def metadata_frame_map(metadata: dict) -> dict[int, dict]:
    frames = metadata.get("frames")
    if not isinstance(frames, list):
        return {}
    return {
        frame.get("frame"): frame
        for frame in frames
        if isinstance(frame, dict) and isinstance(frame.get("frame"), int)
    }


def metadata_primitive_specs(root: Path) -> tuple[dict[int, list[tuple[str, trimesh.Trimesh]]], dict[str, dict[int, tuple[str, trimesh.Trimesh]]]]:
    metadata = load_physics_metadata(root)
    if metadata is None:
        return {}, {}
    frames_by_index = metadata_frame_map(metadata)
    if not frames_by_index:
        return {}, {}
    names = gt_geometry_names(metadata)
    canonical = {name: mesh for name in names if (mesh := metadata_canonical_mesh(metadata, name)) is not None}
    dynamic_names = dynamic_metadata_names(root)
    object_ids = {name: f"object_{idx:03d}" for idx, name in enumerate(dynamic_names)}
    scene_frames: dict[int, list[tuple[str, trimesh.Trimesh]]] = {}
    object_tracks: dict[str, dict[int, tuple[str, trimesh.Trimesh]]] = {object_id: {} for object_id in object_ids.values()}
    for frame, frame_data in sorted(frames_by_index.items()):
        objects = frame_data.get("objects") if isinstance(frame_data.get("objects"), dict) else frame_data
        scene_meshes = []
        for name, source_mesh in canonical.items():
            item = objects.get(name) if isinstance(objects, dict) else None
            if name == "floor" and not isinstance(item, dict):
                item = {"position": [0.0, 0.0, 0.0], "quaternion": [0.0, 0.0, 0.0, 1.0]}
            if not isinstance(item, dict):
                continue
            mesh = source_mesh.copy()
            matrix = metadata_quaternion_matrix(item)
            position = item.get("location", item.get("position", [0.0, 0.0, 0.0]))
            matrix[:3, 3] = np.asarray(position, dtype=np.float64)
            mesh.apply_transform(matrix)
            scene_meshes.append(mesh)
            object_id = object_ids.get(name)
            if object_id is not None:
                object_tracks[object_id][frame] = (f"metadata:{name}:frame_{frame:04d}", mesh.copy())
        if scene_meshes:
            scene_frames[frame] = [(f"metadata:scene:frame_{frame:04d}", trimesh.util.concatenate(scene_meshes))]
    return scene_frames, {object_id: frames for object_id, frames in object_tracks.items() if frames}


def frame_paths(root: Path, pattern: str, include_object_tracks: bool = False) -> dict[int, Path]:
    root = root.expanduser().resolve()
    paths = {}
    for path in sorted(root.glob(pattern)):
        if not include_object_tracks and any(
            parent != root and parent.name.startswith("object_") for parent in path.parents
        ):
            continue
        idx = frame_index(path)
        if idx is not None and idx not in paths and path_has_mesh_geometry(path):
            paths[idx] = path
    return paths


def metadata_gt_scene_frames(root: Path) -> dict[int, list[tuple[Path, Path, str]]]:
    tracks = metadata_gt_tracks(root)
    frames: dict[int, list[tuple[Path, Path, str]]] = {}
    for frame_map in tracks.values():
        for frame, spec in frame_map.items():
            frames.setdefault(frame, []).append(spec)
    return {frame: specs for frame, specs in frames.items() if specs}


def transform_matrix_from_json(transform_path: Path, ball_key: str) -> np.ndarray:
    with transform_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    objects = data.get("objects")
    item = objects.get(ball_key) if isinstance(objects, dict) else data.get(ball_key)
    if item is None:
        raise KeyError(f"Missing transform for {ball_key!r} in {transform_path}")
    matrix = trimesh.transformations.quaternion_matrix(item["quaternion_blender_wxyz"])
    matrix[:3, 3] = np.asarray(item["location"], dtype=np.float64)
    return matrix


def load_transformed_mesh(mesh_path: Path, transform_path: Path, ball_key: str) -> trimesh.Trimesh:
    loaded = load_mesh_or_scene(mesh_path)
    if isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        meshes = [item.copy() for item in loaded.geometry.values() if isinstance(item, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(meshes)
    gltf_to_blender = np.asarray(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    mesh.apply_transform(gltf_to_blender)
    mesh.apply_transform(transform_matrix_from_json(transform_path, ball_key))
    return mesh


def load_gt_scene(specs: list[Any]) -> trimesh.Trimesh:
    meshes = [gt_track_mesh(spec) for spec in specs]
    return trimesh.util.concatenate(meshes)


def mesh_center(mesh: trimesh.Trimesh, method: str = "vertex_centroid") -> np.ndarray:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    bounds_center = bounds.mean(axis=0)
    if method == "bbox_center":
        return bounds_center
    try:
        if method == "volume_center_mass":
            center = np.asarray(mesh.center_mass, dtype=np.float64)
        else:
            center = np.asarray(mesh.vertices, dtype=np.float64).mean(axis=0)
        if center.shape == (3,) and np.isfinite(center).all():
            return center
    except Exception:
        pass
    return bounds_center


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ transform[:3, :3].T + transform[:3, 3]


def deterministic_mesh_points(mesh: trimesh.Trimesh, max_points: int) -> np.ndarray:
    """Return deterministic mesh point samples for alignment."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) == 0:
        return vertices.reshape(0, 3)
    if len(vertices) <= max_points:
        return vertices
    order = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
    indices = np.linspace(0, len(order) - 1, max_points, dtype=np.int64)
    return vertices[order[indices]]


def mesh_points_from_path(path: Path, max_points: int) -> np.ndarray:
    mesh = scene_to_single_mesh(load_mesh_or_scene(path))
    return deterministic_mesh_points(mesh, max_points)


def mesh_points_from_gt_spec(spec: Path | tuple[Path, Path, str], max_points: int) -> np.ndarray:
    return deterministic_mesh_points(gt_track_mesh(spec), max_points)


def first_common_frame(left: set[int], right: set[int]) -> int | None:
    common = sorted(left.intersection(right))
    return common[0] if common else None


def collect_first_frame_point_clouds(
    pred_scenes: dict[int, Path],
    gt_scenes: dict[int, Path],
    gt_metadata_scenes: dict[int, list[tuple[Path, Path, str]]],
    pred_tracks: dict[str, dict[int, Path]],
    gt_tracks: dict[str, dict[int, Path | tuple[Path, Path, str]]],
    assignment: dict[str, str],
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    frame = first_common_frame(set(pred_scenes), set(gt_scenes))
    if frame is not None:
        return mesh_points_from_path(pred_scenes[frame], max_points), mesh_points_from_path(gt_scenes[frame], max_points)

    frame = first_common_frame(set(pred_scenes), set(gt_metadata_scenes))
    if frame is not None:
        gt_mesh = load_gt_scene(gt_metadata_scenes[frame])
        return mesh_points_from_path(pred_scenes[frame], max_points), deterministic_mesh_points(gt_mesh, max_points)

    pred_points = []
    gt_points = []
    per_object_points = max(16, max_points // max(1, len(assignment)))
    for pred_id, gt_id in sorted(assignment.items()):
        pred_frames = pred_tracks.get(pred_id, {})
        gt_frames = gt_tracks.get(gt_id, {})
        frame = first_common_frame(set(pred_frames), set(gt_frames))
        if frame is None:
            continue
        pred_points.append(mesh_points_from_path(pred_frames[frame], per_object_points))
        gt_points.append(mesh_points_from_gt_spec(gt_frames[frame], per_object_points))
    if not pred_points or not gt_points:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.concatenate(pred_points, axis=0), np.concatenate(gt_points, axis=0)


def select_anchor_frames(frames: list[int], count: int, policy: str) -> list[int]:
    frames = sorted(set(frames))
    if count <= 0:
        raise ValueError("alignment anchor count must be positive")
    if len(frames) <= count:
        return frames
    if policy == "early":
        return frames[:count]
    candidates = frames
    if policy == "early_uniform":
        early_count = max(count, int(np.ceil(len(frames) * 0.25)))
        candidates = frames[:early_count]
    indices = np.linspace(0, len(candidates) - 1, count, dtype=np.int64)
    return [candidates[int(index)] for index in sorted(set(indices.tolist()))]


def collect_multi_anchor_point_clouds(
    pred_scenes: dict[int, Path],
    gt_scenes: dict[int, Path],
    gt_metadata_scenes: dict[int, list[tuple[Path, Path, str]]],
    pred_tracks: dict[str, dict[int, Path]],
    gt_tracks: dict[str, dict[int, Path | tuple[Path, Path, str]]],
    assignment: dict[str, str],
    max_points: int,
    anchor_count: int,
    anchor_policy: str,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], list[int]]:
    scene_frames = sorted(set(pred_scenes).intersection(gt_scenes))
    metadata_frames = sorted(set(pred_scenes).intersection(gt_metadata_scenes))
    available_scene_frames = sorted(set(scene_frames + metadata_frames))
    if available_scene_frames:
        anchor_frames = select_anchor_frames(available_scene_frames, anchor_count, anchor_policy)
        pairs = []
        for frame in anchor_frames:
            pred_points = mesh_points_from_path(pred_scenes[frame], max_points)
            if frame in gt_scenes:
                gt_points = mesh_points_from_path(gt_scenes[frame], max_points)
            else:
                gt_points = deterministic_mesh_points(load_gt_scene(gt_metadata_scenes[frame]), max_points)
            if len(pred_points) and len(gt_points):
                pairs.append((frame, pred_points, gt_points))
        return pairs, [frame for frame, _, _ in pairs]

    common_by_frame: dict[int, list[tuple[str, str]]] = {}
    for pred_id, gt_id in sorted(assignment.items()):
        pred_frames = pred_tracks.get(pred_id, {})
        gt_frames = gt_tracks.get(gt_id, {})
        for frame in sorted(set(pred_frames).intersection(gt_frames)):
            common_by_frame.setdefault(frame, []).append((pred_id, gt_id))
    anchor_frames = select_anchor_frames(list(common_by_frame), anchor_count, anchor_policy)
    pairs = []
    for frame in anchor_frames:
        object_pairs = common_by_frame[frame]
        per_object_points = max(16, max_points // max(1, len(object_pairs)))
        pred_parts = []
        gt_parts = []
        for pred_id, gt_id in object_pairs:
            pred_parts.append(mesh_points_from_path(pred_tracks[pred_id][frame], per_object_points))
            gt_parts.append(mesh_points_from_gt_spec(gt_tracks[gt_id][frame], per_object_points))
        if pred_parts and gt_parts:
            pairs.append((frame, np.concatenate(pred_parts), np.concatenate(gt_parts)))
    return pairs, [frame for frame, _, _ in pairs]


def proper_axis_rotations() -> list[np.ndarray]:
    rotations = []
    for axes in permutations(range(3)):
        basis = np.eye(3, dtype=np.float64)[:, axes]
        for signs in ((sx, sy, sz) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)):
            rotation = basis @ np.diag(signs)
            if np.linalg.det(rotation) > 0.0:
                rotations.append(rotation)
    return rotations


def initial_similarity_transform(
    frame_pairs: list[tuple[int, np.ndarray, np.ndarray]],
    rotation: np.ndarray,
) -> np.ndarray:
    pred = np.concatenate([points for _, points, _ in frame_pairs], axis=0)
    gt = np.concatenate([points for _, _, points in frame_pairs], axis=0)
    pred_center = pred.mean(axis=0)
    gt_center = gt.mean(axis=0)
    pred_rms = float(np.sqrt(np.mean(np.sum((pred - pred_center) ** 2, axis=1))))
    gt_rms = float(np.sqrt(np.mean(np.sum((gt - gt_center) ** 2, axis=1))))
    scale = gt_rms / pred_rms if pred_rms > 1e-12 and gt_rms > 0.0 else 1.0
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = gt_center - scale * (rotation @ pred_center)
    return transform


def trimmed_frame_correspondences(
    frame_pairs: list[tuple[int, np.ndarray, np.ndarray]],
    transform: np.ndarray,
    trim_fraction: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    src_rows = []
    dst_rows = []
    kept_distances = []
    for _frame, pred_points, gt_points in frame_pairs:
        transformed = transform_points(pred_points, transform)
        nearest = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(gt_points)
        distances, indices = nearest.kneighbors(transformed)
        distances = distances[:, 0]
        indices = indices[:, 0]
        keep_count = max(3, int(np.ceil(len(distances) * (1.0 - trim_fraction))))
        keep_count = min(keep_count, len(distances))
        keep = np.argpartition(distances, keep_count - 1)[:keep_count]
        src_rows.append(pred_points[keep])
        dst_rows.append(gt_points[indices[keep]])
        kept_distances.append(distances[keep])
    src = np.concatenate(src_rows, axis=0)
    dst = np.concatenate(dst_rows, axis=0)
    distances = np.concatenate(kept_distances, axis=0)
    return src, dst, float(np.sqrt(np.mean(distances ** 2))), len(distances)


def multi_anchor_similarity_transform(
    frame_pairs: list[tuple[int, np.ndarray, np.ndarray]],
    trim_fraction: float,
    max_iterations: int,
    rotation_starts: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not frame_pairs:
        return np.eye(4, dtype=np.float64), {
            "cost": float("nan"), "iterations": 0, "num_correspondences": 0, "num_starts": 0
        }
    if not 0.0 <= trim_fraction < 1.0:
        raise ValueError("alignment trim fraction must be in [0, 1)")
    if max_iterations <= 0:
        raise ValueError("alignment max iterations must be positive")

    starts = [np.eye(3, dtype=np.float64)] if rotation_starts == "identity" else proper_axis_rotations()
    best_transform = np.eye(4, dtype=np.float64)
    best_cost = float("inf")
    best_iterations = 0
    best_correspondences = 0
    for rotation in starts:
        transform = initial_similarity_transform(frame_pairs, rotation)
        previous_cost = float("inf")
        iterations = 0
        for iteration in range(max_iterations):
            src, dst, cost, correspondence_count = trimmed_frame_correspondences(
                frame_pairs, transform, trim_fraction
            )
            if len(src) < 3:
                break
            transform = similarity_transform_umeyama(src, dst)
            iterations = iteration + 1
            if np.isfinite(previous_cost) and abs(previous_cost - cost) <= 1e-7 * max(1.0, previous_cost):
                break
            previous_cost = cost
        _src, _dst, cost, correspondence_count = trimmed_frame_correspondences(
            frame_pairs, transform, trim_fraction
        )
        if cost < best_cost:
            best_transform = transform
            best_cost = cost
            best_iterations = iterations
            best_correspondences = correspondence_count
    return best_transform, {
        "cost": best_cost,
        "iterations": best_iterations,
        "num_correspondences": best_correspondences,
        "num_starts": len(starts),
    }


def first_frame_similarity_transform(
    pred_points: np.ndarray, gt_points: np.ndarray, initial_transform: np.ndarray | None = None,
) -> np.ndarray:
    if len(pred_points) == 0 or len(gt_points) == 0:
        return np.eye(4, dtype=np.float64)
    try:
        matrix, _transformed, _cost = trimesh.registration.icp(
            pred_points,
            gt_points,
            threshold=1e-6,
            max_iterations=50,
            scale=True,
            initial=np.eye(4, dtype=np.float64) if initial_transform is None else initial_transform,
        )
        return np.asarray(matrix, dtype=np.float64)
    except Exception:
        count = min(len(pred_points), len(gt_points))
        if count == 0:
            return np.eye(4, dtype=np.float64)
        pred_idx = np.linspace(0, len(pred_points) - 1, count, dtype=np.int64)
        gt_idx = np.linspace(0, len(gt_points) - 1, count, dtype=np.int64)
        return similarity_transform_umeyama(pred_points[pred_idx], gt_points[gt_idx])


def first_frame_yaw_icp_transform(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    initial_transform: np.ndarray | None,
    up_axis: str,
    max_correspondence_distance: float,
    max_iterations: int,
    tolerance: float,
    robust_loss_scale: float,
    min_scale_ratio: float,
    max_scale_ratio: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine a Sim(3) start with gated, robust, yaw-only point-to-point ICP."""
    pred_points = np.asarray(pred_points, dtype=np.float64)
    gt_points = np.asarray(gt_points, dtype=np.float64)
    transform = np.eye(4, dtype=np.float64) if initial_transform is None else np.asarray(initial_transform, dtype=np.float64).copy()
    if len(pred_points) < 3 or len(gt_points) < 3:
        return transform, {"iterations": 0, "num_correspondences": 0, "final_rmse": float("nan"), "converged": False}

    target_tree = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(gt_points)
    up_index = {"x": 0, "y": 1, "z": 2}[up_axis]
    i, j = (up_index + 1) % 3, (up_index + 2) % 3
    initial_rotation = transform[:3, :3]
    initial_scale = float(np.cbrt(abs(np.linalg.det(initial_rotation))))
    if initial_scale <= 1e-12:
        raise ValueError("Initial ICP transform has a singular scale")
    initial_rotation = initial_rotation / initial_scale
    params = np.array([
        np.arctan2(initial_rotation[i, j], initial_rotation[i, i]),
        np.log(initial_scale),
        *transform[:3, 3],
    ], dtype=np.float64)

    def params_to_transform(values: np.ndarray) -> np.ndarray:
        theta = float(values[0])
        scale = float(np.exp(values[1]))
        cosine, sine = np.cos(theta), np.sin(theta)
        rotation = np.eye(3, dtype=np.float64)
        rotation[i, i] = rotation[j, j] = cosine
        rotation[i, j] = -sine
        rotation[j, i] = sine
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = scale * rotation
        matrix[:3, 3] = values[2:5]
        return matrix

    previous_rmse = float("inf")
    converged = False
    inlier_count = 0
    source_to_target_count = 0
    target_to_source_count = 0
    final_rmse = float("nan")
    iterations = 0
    for iteration in range(max_iterations):
        transformed = transform_points(pred_points, transform)
        forward_distances, forward_indices = target_tree.kneighbors(transformed)
        forward_distances = forward_distances[:, 0]
        forward_indices = forward_indices[:, 0]
        forward_keep = forward_distances <= max_correspondence_distance

        source_tree = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(transformed)
        reverse_distances, reverse_indices = source_tree.kneighbors(gt_points)
        reverse_distances = reverse_distances[:, 0]
        reverse_indices = reverse_indices[:, 0]
        reverse_keep = reverse_distances <= max_correspondence_distance
        source_to_target_count = int(forward_keep.sum())
        target_to_source_count = int(reverse_keep.sum())
        inlier_count = source_to_target_count + target_to_source_count
        if inlier_count < 3:
            break

        source_inliers = np.concatenate((pred_points[forward_keep], pred_points[reverse_indices[reverse_keep]]), axis=0)
        target_inliers = np.concatenate((gt_points[forward_indices[forward_keep]], gt_points[reverse_keep]), axis=0)

        def residuals(values: np.ndarray) -> np.ndarray:
            candidate = params_to_transform(values)
            return (transform_points(source_inliers, candidate) - target_inliers).reshape(-1)

        fit = least_squares(
            residuals,
            params,
            bounds=(
                np.array([-np.inf, np.log(initial_scale * min_scale_ratio), -np.inf, -np.inf, -np.inf]),
                np.array([np.inf, np.log(initial_scale * max_scale_ratio), np.inf, np.inf, np.inf]),
            ),
            loss="soft_l1",
            f_scale=robust_loss_scale,
            max_nfev=100,
        )
        params = fit.x
        updated = params_to_transform(params)
        residual = transform_points(source_inliers, updated) - target_inliers
        final_rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        iterations = iteration + 1
        transform = updated
        if np.isfinite(previous_rmse) and abs(previous_rmse - final_rmse) <= tolerance:
            converged = True
            break
        previous_rmse = final_rmse

    return transform, {
        "iterations": iterations,
        "num_correspondences": inlier_count,
        "source_to_target_correspondences": source_to_target_count,
        "target_to_source_correspondences": target_to_source_count,
        "final_rmse": final_rmse,
        "converged": converged,
        "max_correspondence_distance": float(max_correspondence_distance),
        "robust_loss": "soft_l1",
        "robust_loss_scale": float(robust_loss_scale),
        "rotation_constraint": "yaw",
        "scale_constraint": "uniform",
        "scale_bounds_relative_to_initial": [float(min_scale_ratio), float(max_scale_ratio)],
        "correspondence_mode": "bidirectional",
    }


def translation_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    if len(src) and len(dst):
        transform[:3, 3] = dst.mean(axis=0) - src.mean(axis=0)
    return transform


def gt_track_mesh(spec: Path | tuple[Path, Path, str] | tuple[str, trimesh.Trimesh]) -> trimesh.Trimesh:
    if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str):
        return spec[1].copy()
    if isinstance(spec, tuple):
        mesh_path, transform_path, ball_key = spec
        return load_transformed_mesh(mesh_path, transform_path, ball_key)
    return scene_to_single_mesh(load_mesh_or_scene(spec)).copy()


def gt_track_label(spec: Path | tuple[Path, Path, str] | tuple[str, trimesh.Trimesh]) -> str:
    if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str):
        return spec[0]
    if isinstance(spec, tuple):
        mesh_path, transform_path, ball_key = spec
        return f"{mesh_path}@{transform_path}:{ball_key}"
    return str(spec)


def collect_object_center_pairs(
    pred_tracks: dict[str, dict[int, Path]],
    gt_tracks: dict[str, dict[int, Path | tuple[Path, Path, str]]],
    assignment: dict[str, str] | None = None,
    center_method: str = "vertex_centroid",
) -> tuple[np.ndarray, np.ndarray]:
    pred_centers = []
    gt_centers = []
    if assignment is None:
        assignment = {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_tracks))}
    for pred_id, gt_id in sorted(assignment.items()):
        pred_frames = pred_tracks.get(pred_id, {})
        gt_frames = gt_tracks.get(gt_id, {})
        for frame in sorted(set(pred_frames).intersection(gt_frames)):
            pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_frames[frame]))
            gt_mesh = gt_track_mesh(gt_frames[frame])
            pred_centers.append(mesh_center(pred_mesh, center_method))
            gt_centers.append(mesh_center(gt_mesh, center_method))
    return np.asarray(pred_centers, dtype=np.float64), np.asarray(gt_centers, dtype=np.float64)


def collect_object_center_pairs_from_positions(
    pred_tracks: dict[str, dict[int, Path]],
    gt_position_tracks: dict[str, dict[int, np.ndarray]],
    assignment: dict[str, str] | None = None,
    center_method: str = "vertex_centroid",
) -> tuple[np.ndarray, np.ndarray]:
    pred_centers = []
    gt_centers = []
    if assignment is None:
        assignment = {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_position_tracks))}
    for pred_id, gt_id in sorted(assignment.items()):
        pred_frames = pred_tracks.get(pred_id, {})
        gt_frames = gt_position_tracks.get(gt_id, {})
        for frame in sorted(set(pred_frames).intersection(gt_frames)):
            pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_frames[frame]))
            pred_centers.append(mesh_center(pred_mesh, center_method))
            gt_centers.append(gt_frames[frame])
    return np.asarray(pred_centers, dtype=np.float64), np.asarray(gt_centers, dtype=np.float64)


def collect_scene_center_pairs(
    pred_scenes: dict[int, Path],
    gt_scenes: dict[int, Path],
    gt_metadata_scenes: dict[int, list[tuple[Path, Path, str]]],
    center_method: str = "vertex_centroid",
) -> tuple[np.ndarray, np.ndarray]:
    pred_centers = []
    gt_centers = []
    for frame in sorted(set(pred_scenes).intersection(gt_scenes)):
        pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_scenes[frame]))
        gt_mesh = scene_to_single_mesh(load_mesh_or_scene(gt_scenes[frame]))
        pred_centers.append(mesh_center(pred_mesh, center_method))
        gt_centers.append(mesh_center(gt_mesh, center_method))
    for frame in sorted(set(pred_scenes).intersection(gt_metadata_scenes)):
        pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_scenes[frame]))
        gt_mesh = load_gt_scene(gt_metadata_scenes[frame])
        pred_centers.append(mesh_center(pred_mesh, center_method))
        gt_centers.append(mesh_center(gt_mesh, center_method))
    return np.asarray(pred_centers, dtype=np.float64), np.asarray(gt_centers, dtype=np.float64)


def alignment_transform(
    method: str, pred_points: np.ndarray, gt_points: np.ndarray, up_axis: str = "y",
    pred_up_axis: str = "y", gt_up_axis: str = "y",
    initial_transform: np.ndarray | None = None,
) -> np.ndarray:
    if method == "none":
        return np.eye(4, dtype=np.float64)
    if len(pred_points) == 0 or len(gt_points) == 0:
        return np.eye(4, dtype=np.float64)
    if method == "translation":
        return translation_transform(pred_points, gt_points)
    if method in ("similarity", "yaw_similarity"):
        if method == "yaw_similarity":
            basis = up_axis_conversion(pred_up_axis, gt_up_axis)
            converted = np.asarray(pred_points) @ basis.T
            fitted = similarity_transform_umeyama(converted, gt_points, yaw_only=True, up_axis=up_axis)
            basis4 = np.eye(4, dtype=np.float64)
            basis4[:3, :3] = basis
            return fitted @ basis4
        return similarity_transform_umeyama(pred_points, gt_points)
    if method == "first_frame_similarity":
        return first_frame_similarity_transform(pred_points, gt_points, initial_transform)
    raise ValueError(f"Unsupported alignment method: {method}")


def best_object_assignment(
    pred_tracks: dict[str, dict[int, Path]],
    gt_tracks: dict[str, dict[int, Path | tuple[Path, Path, str]]],
    pred_to_gt_transform: np.ndarray,
    center_method: str = "vertex_centroid",
) -> dict[str, str]:
    pred_ids = sorted(pred_tracks)
    gt_ids = sorted(gt_tracks)
    if not pred_ids or len(gt_ids) < len(pred_ids):
        return {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_tracks))}

    best_perm = None
    best_cost = float("inf")
    for perm in permutations(gt_ids, len(pred_ids)):
        cost = 0.0
        count = 0
        for pred_id, gt_id in zip(pred_ids, perm):
            pred_frames = pred_tracks[pred_id]
            gt_frames = gt_tracks[gt_id]
            for frame in sorted(set(pred_frames).intersection(gt_frames)):
                pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_frames[frame]))
                gt_mesh = gt_track_mesh(gt_frames[frame])
                pred_center = transform_points(mesh_center(pred_mesh, center_method)[None, :], pred_to_gt_transform)[0]
                cost += float(np.linalg.norm(pred_center - mesh_center(gt_mesh, center_method)))
                count += 1
        if count == 0:
            continue
        cost /= count
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    if best_perm is None:
        return {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_tracks))}
    return dict(zip(pred_ids, best_perm))


def best_object_assignment_from_positions(
    pred_tracks: dict[str, dict[int, Path]],
    gt_position_tracks: dict[str, dict[int, np.ndarray]],
    pred_to_gt_transform: np.ndarray,
    center_method: str = "vertex_centroid",
) -> dict[str, str]:
    pred_ids = sorted(pred_tracks)
    gt_ids = sorted(gt_position_tracks)
    if not pred_ids or len(gt_ids) < len(pred_ids):
        return {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_position_tracks))}

    best_perm = None
    best_cost = float("inf")
    for perm in permutations(gt_ids, len(pred_ids)):
        cost = 0.0
        count = 0
        for pred_id, gt_id in zip(pred_ids, perm):
            pred_frames = pred_tracks[pred_id]
            gt_frames = gt_position_tracks[gt_id]
            for frame in sorted(set(pred_frames).intersection(gt_frames)):
                pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_frames[frame]))
                pred_center = transform_points(mesh_center(pred_mesh, center_method)[None, :], pred_to_gt_transform)[0]
                cost += float(np.linalg.norm(pred_center - gt_frames[frame]))
                count += 1
        if count == 0:
            continue
        cost /= count
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    if best_perm is None:
        return {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_position_tracks))}
    return dict(zip(pred_ids, best_perm))


def estimated_voxel_cells(mesh: trimesh.Trimesh, pitch: float) -> int:
    if pitch <= 0.0 or mesh.is_empty:
        return 0
    extents = np.maximum(np.asarray(mesh.extents, dtype=np.float64), 0.0)
    grid_shape = np.maximum(np.ceil(extents / pitch).astype(np.int64) + 1, 1)
    return int(grid_shape[0]) * int(grid_shape[1]) * int(grid_shape[2])


def voxel_iou_or_nan(
    pred_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh,
    num_grids: int,
    scale: float,
    *,
    skip: bool = False,
    max_vertices: int = 0,
    max_faces: int = 0,
    max_cells: int = 0,
) -> float:
    if skip:
        return float("nan")
    if num_grids <= 0 or scale <= 0.0:
        print("[warn] skipped voxel IoU: --iou-num-grids and --iou-scale must be positive", flush=True)
        return float("nan")
    for label, mesh in (("prediction", pred_mesh), ("ground truth", gt_mesh)):
        if max_vertices > 0 and len(mesh.vertices) > max_vertices:
            print(f"[warn] skipped voxel IoU: {label} has {len(mesh.vertices)} vertices (limit {max_vertices})", flush=True)
            return float("nan")
        if max_faces > 0 and len(mesh.faces) > max_faces:
            print(f"[warn] skipped voxel IoU: {label} has {len(mesh.faces)} faces (limit {max_faces})", flush=True)
            return float("nan")
        cells = estimated_voxel_cells(mesh, scale / num_grids)
        if max_cells > 0 and cells > max_cells:
            print(f"[warn] skipped voxel IoU: {label} bounding grid has about {cells} cells (limit {max_cells})", flush=True)
            return float("nan")
    try:
        return float(compute_IoU(pred_mesh, gt_mesh, num_grids=num_grids, scale=scale))
    except Exception as exc:
        print(f"[warn] voxel IoU failed: {exc}", flush=True)
        return float("nan")


def mesh_metrics(
    pred_path: Path,
    gt_path: Path,
    num_samples: int,
    threshold: float,
    metric: str,
    iou_num_grids: int,
    iou_scale: float,
    pred_transform: np.ndarray | None = None,
    include_bbox_metrics: bool = True,
    **voxel_options: Any,
) -> dict[str, Any]:
    pred_geom = load_mesh_or_scene(pred_path)
    gt_geom = load_mesh_or_scene(gt_path)
    pred_mesh = scene_to_single_mesh(pred_geom).copy()
    if pred_transform is not None:
        pred_mesh.apply_transform(pred_transform)
    gt_mesh = scene_to_single_mesh(gt_geom)
    cd, f_score = compute_cd_and_f_score(pred_mesh, gt_mesh, num_samples=num_samples, threshold=threshold, metric=metric)
    metrics = {
        "chamfer_distance": float(cd),
        "f_score": float(f_score),
        "voxel_iou": voxel_iou_or_nan(pred_mesh, gt_mesh, iou_num_grids, iou_scale, **voxel_options),
        "pred_path": str(pred_path),
        "gt_path": str(gt_path),
    }
    if include_bbox_metrics:
        pred_bounds = bounds_from_mesh_or_scene(pred_mesh)
        gt_bounds = bounds_from_mesh_or_scene(gt_geom)
        metrics["bbox_iou_3d"] = bbox_iou_3d(pred_bounds, gt_bounds)
        metrics["bbox_overlap_volume"] = bbox_overlap_volume(pred_bounds, gt_bounds)
    return metrics


def mesh_metrics_for_gt_mesh(
    pred_path: Path,
    gt_mesh: trimesh.Trimesh,
    gt_label: str,
    num_samples: int,
    threshold: float,
    metric: str,
    iou_num_grids: int,
    iou_scale: float,
    pred_transform: np.ndarray | None = None,
    include_bbox_metrics: bool = True,
    **voxel_options: Any,
) -> dict[str, Any]:
    pred_geom = load_mesh_or_scene(pred_path)
    pred_mesh = scene_to_single_mesh(pred_geom).copy()
    if pred_transform is not None:
        pred_mesh.apply_transform(pred_transform)
    cd, f_score = compute_cd_and_f_score(pred_mesh, gt_mesh, num_samples=num_samples, threshold=threshold, metric=metric)
    metrics = {
        "chamfer_distance": float(cd),
        "f_score": float(f_score),
        "voxel_iou": voxel_iou_or_nan(pred_mesh, gt_mesh, iou_num_grids, iou_scale, **voxel_options),
        "pred_path": str(pred_path),
        "gt_path": gt_label,
    }
    if include_bbox_metrics:
        pred_bounds = bounds_from_mesh_or_scene(pred_mesh)
        gt_bounds = bounds_from_mesh_or_scene(gt_mesh)
        metrics["bbox_iou_3d"] = bbox_iou_3d(pred_bounds, gt_bounds)
        metrics["bbox_overlap_volume"] = bbox_overlap_volume(pred_bounds, gt_bounds)
    return metrics


METRIC_KEYS = ("chamfer_distance", "f_score", "voxel_iou", "bbox_iou_3d", "bbox_overlap_volume")


def add_metric_family(row: dict[str, Any], family: str, metrics: dict[str, Any]) -> None:
    for key in METRIC_KEYS:
        row[f"{family}_{key}"] = metrics[key]


def combined_metric_row(raw_metrics: dict[str, Any] | None, aligned_metrics: dict[str, Any] | None) -> dict[str, Any]:
    primary_metrics = raw_metrics if raw_metrics is not None else aligned_metrics
    if primary_metrics is None:
        raise ValueError("At least one metric family must be computed")
    row = dict(primary_metrics)
    if raw_metrics is not None:
        add_metric_family(row, "raw", raw_metrics)
    if aligned_metrics is not None:
        add_metric_family(row, "aligned", aligned_metrics)
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def add_prefixed_means(summary: dict[str, Any], prefix: str, rows: list[dict[str, Any]]) -> None:
    for key in METRIC_KEYS:
        summary[f"{prefix}_{key}_mean"] = mean_or_nan([float(row[key]) for row in rows if key in row])
    summary[f"{prefix}_per_frame_chamfer_distance_mean"] = summary[f"{prefix}_chamfer_distance_mean"]
    summary[f"{prefix}_per_frame_iou_mean"] = summary[f"{prefix}_voxel_iou_mean"]

    for family in ("raw", "aligned"):
        if not any(f"{family}_chamfer_distance" in row for row in rows):
            continue
        for key in METRIC_KEYS:
            family_key = f"{family}_{key}"
            summary[f"{prefix}_{family_key}_mean"] = mean_or_nan([float(row[family_key]) for row in rows if family_key in row])
        summary[f"{prefix}_{family}_per_frame_chamfer_distance_mean"] = summary[f"{prefix}_{family}_chamfer_distance_mean"]
        summary[f"{prefix}_{family}_per_frame_iou_mean"] = summary[f"{prefix}_{family}_voxel_iou_mean"]


def main() -> None:
    global METRIC_KEYS
    args = parse_args()
    if args.core_metrics_only:
        METRIC_KEYS = ("chamfer_distance", "f_score", "voxel_iou")
    if args.alignment_icp_rotation == "yaw" and args.alignment != "first_frame_similarity":
        raise SystemExit("--alignment-icp-rotation yaw requires --alignment first_frame_similarity")
    if args.alignment_icp_max_correspondence_distance <= 0.0:
        raise SystemExit("--alignment-icp-max-correspondence-distance must be positive")
    if args.alignment_icp_max_iterations <= 0:
        raise SystemExit("--alignment-icp-max-iterations must be positive")
    if args.alignment_icp_tolerance <= 0.0:
        raise SystemExit("--alignment-icp-tolerance must be positive")
    if args.alignment_icp_robust_loss_scale <= 0.0:
        raise SystemExit("--alignment-icp-robust-loss-scale must be positive")
    if args.alignment_icp_scale_min_ratio <= 0.0 or args.alignment_icp_scale_max_ratio <= args.alignment_icp_scale_min_ratio:
        raise SystemExit("ICP scale ratios must satisfy 0 < min < max")
    initial_transform = None
    if args.alignment_initial_transform_json is not None:
        if args.alignment != "first_frame_similarity":
            raise SystemExit("--alignment-initial-transform-json requires --alignment first_frame_similarity")
        initial_data = json.loads(args.alignment_initial_transform_json.expanduser().read_text())
        initial_summary = initial_data.get("summary", initial_data)
        initial_transform = np.asarray(initial_summary.get("pred_to_gt_transform"), dtype=np.float64)
        if initial_transform.shape != (4, 4) or not np.isfinite(initial_transform).all():
            raise SystemExit("Initial alignment JSON must contain a finite 4x4 pred_to_gt_transform")
        if abs(float(np.linalg.det(initial_transform[:3, :3]))) <= 1e-12:
            raise SystemExit("Initial pred_to_gt_transform must have a nonsingular linear component")
    if args.alignment_samples_per_frame <= 0:
        raise SystemExit("--alignment-samples-per-frame must be positive")
    if args.alignment_anchor_count <= 0:
        raise SystemExit("--alignment-anchor-count must be positive")
    if not 0.0 <= args.alignment_trim_fraction < 1.0:
        raise SystemExit("--alignment-trim-fraction must be in [0, 1)")
    if args.alignment_max_iterations <= 0:
        raise SystemExit("--alignment-max-iterations must be positive")
    pred_dir = args.pred_dir.expanduser().resolve()
    gt_dir = args.gt_dir.expanduser().resolve()
    output_dir = (args.output_dir or (pred_dir / "eval_reconstruction")).expanduser().resolve()

    scene_rows = []
    pred_scenes = frame_paths(pred_dir, args.pred_scene_glob, include_object_tracks="object_" in args.pred_scene_glob)
    gt_scenes = frame_paths(gt_dir, args.gt_scene_glob)
    if args.gt_frame_offset:
        gt_scenes = {frame - args.gt_frame_offset: path for frame, path in gt_scenes.items()}
    gt_primitive_scenes, gt_primitive_tracks = metadata_primitive_specs(gt_dir)
    if gt_primitive_scenes:
        gt_scenes = {}
        gt_metadata_scenes = gt_primitive_scenes
    else:
        gt_metadata_scenes = {} if gt_scenes else metadata_gt_scene_frames(gt_dir)

    pred_tracks = dynamic_object_paths(pred_dir)
    gt_file_tracks = dynamic_object_paths(gt_dir)
    gt_object_tracks: dict[str, dict[int, Any]] = gt_primitive_tracks or gt_file_tracks or metadata_gt_tracks(gt_dir)
    gt_position_tracks = metadata_gt_position_tracks(gt_dir)
    alignment_source = "none"
    alignment_anchor_frames: list[int] = []
    alignment_diagnostics: dict[str, Any] = {}

    object_assignment = {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_object_tracks))}
    if not object_assignment and gt_position_tracks:
        object_assignment = {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_position_tracks))}

    def fit_multi_anchor(assignment: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal alignment_anchor_frames, alignment_diagnostics, alignment_source
        frame_pairs, alignment_anchor_frames = collect_multi_anchor_point_clouds(
            pred_scenes,
            gt_scenes,
            gt_metadata_scenes,
            pred_tracks,
            gt_object_tracks,
            assignment,
            args.alignment_samples_per_frame,
            args.alignment_anchor_count,
            args.alignment_anchor_policy,
        )
        if frame_pairs:
            pred_points = np.concatenate([pred for _, pred, _ in frame_pairs], axis=0)
            gt_points = np.concatenate([gt for _, _, gt in frame_pairs], axis=0)
        else:
            pred_points = np.empty((0, 3), dtype=np.float64)
            gt_points = np.empty((0, 3), dtype=np.float64)
        transform, alignment_diagnostics = multi_anchor_similarity_transform(
            frame_pairs,
            args.alignment_trim_fraction,
            args.alignment_max_iterations,
            args.alignment_rotation_starts,
        )
        alignment_source = "multi_anchor_point_cloud"
        return pred_points, gt_points, transform

    if args.fixed_fit_transforms_json is not None:
        fit_data = json.loads(args.fixed_fit_transforms_json.expanduser().read_text(encoding="utf-8"))
        prediction_fit = np.asarray(fit_data.get("prediction_transform"), dtype=np.float64)
        gt_fit = np.asarray(fit_data.get("ground_truth_transform"), dtype=np.float64)
        if prediction_fit.shape != (4, 4) or gt_fit.shape != (4, 4):
            raise SystemExit("Fixed-fit sidecar must contain 4x4 prediction_transform and ground_truth_transform")
        if not np.isfinite(prediction_fit).all() or not np.isfinite(gt_fit).all():
            raise SystemExit("Fixed-fit transforms must contain only finite values")
        if abs(float(np.linalg.det(gt_fit[:3, :3]))) <= 1e-12:
            raise SystemExit("Fixed-fit ground_truth_transform must have a nonsingular linear component")
        pred_to_gt_transform = np.linalg.inv(gt_fit) @ prediction_fit
        alignment_source = "saved_first_frame_fit_sidecar"
        alignment_pred_points = np.empty((0, 3), dtype=np.float64)
        alignment_gt_points = np.empty((0, 3), dtype=np.float64)
    elif args.alignment == "first_frame_similarity":
        alignment_pred_points, alignment_gt_points = collect_first_frame_point_clouds(
            pred_scenes,
            gt_scenes,
            gt_metadata_scenes,
            pred_tracks,
            gt_object_tracks,
            object_assignment,
            args.alignment_samples_per_frame,
        )
        if args.alignment_icp_rotation == "yaw":
            pred_to_gt_transform, alignment_diagnostics = first_frame_yaw_icp_transform(
                alignment_pred_points,
                alignment_gt_points,
                initial_transform,
                args.alignment_up_axis,
                args.alignment_icp_max_correspondence_distance,
                args.alignment_icp_max_iterations,
                args.alignment_icp_tolerance,
                args.alignment_icp_robust_loss_scale,
                args.alignment_icp_scale_min_ratio,
                args.alignment_icp_scale_max_ratio,
            )
            alignment_source = "first_frame_yaw_constrained_icp"
        else:
            pred_to_gt_transform = alignment_transform(args.alignment, alignment_pred_points, alignment_gt_points, args.alignment_up_axis, args.pred_up_axis, args.gt_up_axis, initial_transform)
            alignment_source = "first_frame_similarity_icp"
    elif args.alignment == "multi_anchor_similarity":
        alignment_pred_points, alignment_gt_points, pred_to_gt_transform = fit_multi_anchor(object_assignment)
    else:
        alignment_pred_points, alignment_gt_points = collect_object_center_pairs_from_positions(
            pred_tracks, gt_position_tracks, center_method=args.com_method
        )
        alignment_source = "metadata_object_positions" if len(alignment_pred_points) else alignment_source
        if len(alignment_pred_points) == 0:
            alignment_pred_points, alignment_gt_points = collect_object_center_pairs(
                pred_tracks, gt_object_tracks, center_method=args.com_method
            )
            alignment_source = "object_center_tracks" if len(alignment_pred_points) else alignment_source
        if len(alignment_pred_points) == 0:
            alignment_pred_points, alignment_gt_points = collect_scene_center_pairs(
                pred_scenes, gt_scenes, gt_metadata_scenes, center_method=args.com_method
            )
            alignment_source = "scene_centers" if len(alignment_pred_points) else alignment_source
        pred_to_gt_transform = alignment_transform(args.alignment, alignment_pred_points, alignment_gt_points, args.alignment_up_axis, args.pred_up_axis, args.gt_up_axis, initial_transform)

    if args.fixed_fit_transforms_json is None and args.object_assignment == "best" and (gt_object_tracks or gt_position_tracks):
        if gt_position_tracks:
            object_assignment = best_object_assignment_from_positions(
                pred_tracks, gt_position_tracks, pred_to_gt_transform, center_method=args.com_method
            )
        else:
            object_assignment = best_object_assignment(
                pred_tracks, gt_object_tracks, pred_to_gt_transform, center_method=args.com_method
            )
        if args.alignment == "first_frame_similarity":
            alignment_pred_points, alignment_gt_points = collect_first_frame_point_clouds(
                pred_scenes,
                gt_scenes,
                gt_metadata_scenes,
                pred_tracks,
                gt_object_tracks,
                object_assignment,
                args.alignment_samples_per_frame,
            )
            pred_to_gt_transform = alignment_transform(args.alignment, alignment_pred_points, alignment_gt_points, args.alignment_up_axis, args.pred_up_axis, args.gt_up_axis, initial_transform)
        elif args.alignment == "multi_anchor_similarity":
            alignment_pred_points, alignment_gt_points, pred_to_gt_transform = fit_multi_anchor(object_assignment)
        elif args.alignment != "none":
            if gt_position_tracks:
                alignment_pred_points, alignment_gt_points = collect_object_center_pairs_from_positions(
                    pred_tracks, gt_position_tracks, object_assignment, center_method=args.com_method
                )
                alignment_source = "metadata_object_positions" if len(alignment_pred_points) else alignment_source
            else:
                alignment_pred_points, alignment_gt_points = collect_object_center_pairs(
                    pred_tracks, gt_object_tracks, object_assignment, center_method=args.com_method
                )
                alignment_source = "object_center_tracks" if len(alignment_pred_points) else alignment_source
            pred_to_gt_transform = alignment_transform(args.alignment, alignment_pred_points, alignment_gt_points, args.alignment_up_axis, args.pred_up_axis, args.gt_up_axis, initial_transform)

    aligned_transform = (
        pred_to_gt_transform
        if args.fixed_fit_transforms_json is not None or args.alignment != "none"
        else None
    )
    if args.alignment_only:
        if aligned_transform is None:
            raise SystemExit("--alignment-only requires --alignment other than 'none'")
        linear = np.asarray(aligned_transform[:3, :3], dtype=np.float64)
        scale = float(np.mean(np.linalg.norm(linear, axis=0)))
        rotation = linear / scale if scale > 0 else np.eye(3, dtype=np.float64)
        summary = {
            "pred_dir": str(pred_dir),
            "gt_dir": str(gt_dir),
            "alignment": args.alignment,
            "alignment_up_axis": args.alignment_up_axis if args.alignment == "yaw_similarity" else None,
            "pred_up_axis": args.pred_up_axis if args.alignment == "yaw_similarity" else None,
            "gt_up_axis": args.gt_up_axis if args.alignment == "yaw_similarity" else None,
            "object_assignment": args.object_assignment,
            "com_method": args.com_method,
            "alignment_source": alignment_source,
            "alignment_num_points": int(len(alignment_pred_points)),
            "pred_to_gt_transform": np.asarray(aligned_transform, dtype=np.float64).tolist(),
            "reconstruction_alignment": args.alignment,
            "reconstruction_alignment_scope": alignment_source,
            "reconstruction_alignment_num_points": int(len(alignment_pred_points)),
            "reconstruction_alignment_center_method": args.com_method,
            "reconstruction_alignment_scale": scale,
            "reconstruction_alignment_rotation": rotation.tolist(),
            "reconstruction_alignment_translation_x": float(aligned_transform[0, 3]),
            "reconstruction_alignment_translation_y": float(aligned_transform[1, 3]),
            "reconstruction_alignment_translation_z": float(aligned_transform[2, 3]),
            "reconstruction_alignment_iterations": alignment_diagnostics.get("iterations", 0),
            "reconstruction_alignment_num_correspondences": alignment_diagnostics.get("num_correspondences", 0),
            "reconstruction_alignment_cost": alignment_diagnostics.get("final_rmse", float("nan")),
            "reconstruction_alignment_converged": alignment_diagnostics.get("converged"),
            "reconstruction_alignment_max_correspondence_distance": alignment_diagnostics.get("max_correspondence_distance"),
            "reconstruction_alignment_rotation_constraint": alignment_diagnostics.get("rotation_constraint", "full"),
            "reconstruction_alignment_scale_constraint": alignment_diagnostics.get("scale_constraint", "uniform"),
            "reconstruction_alignment_robust_loss": alignment_diagnostics.get("robust_loss"),
            "reconstruction_alignment_robust_loss_scale": alignment_diagnostics.get("robust_loss_scale"),
            "reconstruction_alignment_correspondence_mode": alignment_diagnostics.get("correspondence_mode"),
            "reconstruction_alignment_scale_bounds_relative_to_initial": alignment_diagnostics.get("scale_bounds_relative_to_initial"),
            "reconstruction_alignment_source_to_target_correspondences": alignment_diagnostics.get("source_to_target_correspondences"),
            "reconstruction_alignment_target_to_source_correspondences": alignment_diagnostics.get("target_to_source_correspondences"),
            "reconstruction_alignment_initial_transform_json": (
                str(args.alignment_initial_transform_json.expanduser().resolve())
                if args.alignment_initial_transform_json is not None else None
            ),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps({"summary": summary}, indent=2))
        print(f"Saved alignment-only transform to {output_dir / 'metrics.json'}", flush=True)
        return
    skip_raw_metrics = bool(args.skip_raw_metrics and aligned_transform is not None)
    if args.skip_raw_metrics and aligned_transform is None:
        print("[warn] --skip-raw-metrics ignored because --alignment=none", flush=True)
    voxel_options = {
        "skip": args.skip_voxel_iou,
        "max_vertices": args.max_voxel_vertices,
        "max_faces": args.max_voxel_faces,
        "max_cells": args.max_voxel_cells,
    }

    scene_file_frames = sorted(set(pred_scenes).intersection(gt_scenes))
    scene_metadata_frames = sorted(set(pred_scenes).intersection(gt_metadata_scenes))
    total_scene_frames = len(scene_file_frames) + len(scene_metadata_frames)
    scene_progress = 0
    for frame in scene_file_frames:
        scene_progress += 1
        print(f"[scene {scene_progress}/{total_scene_frames}] frame {frame}", flush=True)
        raw_metrics = None if skip_raw_metrics else mesh_metrics(
            pred_scenes[frame],
            gt_scenes[frame],
            args.num_samples,
            args.threshold,
            args.metric,
            args.iou_num_grids,
            args.iou_scale,
            include_bbox_metrics=not args.core_metrics_only,
            **voxel_options,
        )
        aligned_metrics = None if aligned_transform is None else mesh_metrics(
            pred_scenes[frame],
            gt_scenes[frame],
            args.num_samples,
            args.threshold,
            args.metric,
            args.iou_num_grids,
            args.iou_scale,
            pred_transform=aligned_transform,
            include_bbox_metrics=not args.core_metrics_only,
            **voxel_options,
        )
        row = combined_metric_row(raw_metrics, aligned_metrics)
        row.update({"level": "scene", "frame": frame, "alignment_anchor": frame in alignment_anchor_frames})
        scene_rows.append(row)

    for frame in scene_metadata_frames:
        scene_progress += 1
        print(f"[scene {scene_progress}/{total_scene_frames}] frame {frame}", flush=True)
        specs = gt_metadata_scenes[frame]
        gt_mesh = load_gt_scene(specs)
        gt_label = "+".join(gt_track_label(spec) for spec in specs)
        raw_metrics = None if skip_raw_metrics else mesh_metrics_for_gt_mesh(
            pred_scenes[frame],
            gt_mesh,
            gt_label,
            args.num_samples,
            args.threshold,
            args.metric,
            args.iou_num_grids,
            args.iou_scale,
            include_bbox_metrics=not args.core_metrics_only,
            **voxel_options,
        )
        aligned_metrics = None if aligned_transform is None else mesh_metrics_for_gt_mesh(
            pred_scenes[frame],
            gt_mesh,
            gt_label,
            args.num_samples,
            args.threshold,
            args.metric,
            args.iou_num_grids,
            args.iou_scale,
            pred_transform=aligned_transform,
            include_bbox_metrics=not args.core_metrics_only,
            **voxel_options,
        )
        row = combined_metric_row(raw_metrics, aligned_metrics)
        row.update({"level": "scene", "frame": frame, "alignment_anchor": frame in alignment_anchor_frames})
        scene_rows.append(row)

    object_rows = []
    if not args.skip_object_level:
        if args.object_assignment == "fixed":
            object_assignment = {object_id: object_id for object_id in sorted(set(pred_tracks).intersection(gt_object_tracks))}
        object_pairs = [
            (pred_object_id, gt_object_id, frame)
            for pred_object_id, gt_object_id in sorted(object_assignment.items())
            for frame in sorted(set(pred_tracks.get(pred_object_id, {})).intersection(gt_object_tracks.get(gt_object_id, {})))
        ]
        for object_progress, (pred_object_id, gt_object_id, frame) in enumerate(object_pairs, start=1):
            print(
                f"[object {object_progress}/{len(object_pairs)}] {pred_object_id}->{gt_object_id} frame {frame}",
                flush=True,
            )
            pred_frames = pred_tracks.get(pred_object_id, {})
            gt_frames = gt_object_tracks.get(gt_object_id, {})
            gt_spec = gt_frames[frame]
            gt_mesh = gt_track_mesh(gt_spec)
            gt_label = gt_track_label(gt_spec)
            raw_metrics = None if skip_raw_metrics else mesh_metrics_for_gt_mesh(
                pred_frames[frame],
                gt_mesh,
                gt_label,
                args.num_samples,
                args.threshold,
                args.metric,
                args.iou_num_grids,
                args.iou_scale,
                include_bbox_metrics=not args.core_metrics_only,
                **voxel_options,
            )
            aligned_metrics = None if aligned_transform is None else mesh_metrics_for_gt_mesh(
                pred_frames[frame],
                gt_mesh,
                gt_label,
                args.num_samples,
                args.threshold,
                args.metric,
                args.iou_num_grids,
                args.iou_scale,
                pred_transform=aligned_transform,
                include_bbox_metrics=not args.core_metrics_only,
                **voxel_options,
            )
            row = combined_metric_row(raw_metrics, aligned_metrics)
            row.update({
                "level": "object",
                "object_id": pred_object_id,
                "gt_object_id": gt_object_id,
                "frame": frame,
                "alignment_anchor": frame in alignment_anchor_frames,
            })
            object_rows.append(row)

    if not args.allow_empty and not scene_rows and not object_rows:
        raise RuntimeError(
            "No reconstruction GT/pred GLB pairs were found. For raw synthetic GT, expected "
            f"dynamic object meshes under {gt_dir / 'meshes'} and "
            f"{gt_dir / 'transforms' / 'frame_0000.json'}. Pass --allow-empty to write NaN summaries."
        )

    summary: dict[str, Any] = {
        "pred_dir": str(pred_dir),
        "gt_dir": str(gt_dir),
        "num_scene_pairs": len(scene_rows),
        "num_object_pairs": len(object_rows),
        "num_samples": args.num_samples,
        "threshold": args.threshold,
        "iou_num_grids": args.iou_num_grids,
        "iou_scale": args.iou_scale,
        "skip_raw_metrics": skip_raw_metrics,
        "skip_voxel_iou": args.skip_voxel_iou,
        "max_voxel_vertices": args.max_voxel_vertices,
        "max_voxel_faces": args.max_voxel_faces,
        "max_voxel_cells": args.max_voxel_cells,
        "alignment": "saved_first_frame_fit" if args.fixed_fit_transforms_json is not None else args.alignment,
        "alignment_up_axis": args.alignment_up_axis if args.alignment == "yaw_similarity" else None,
        "pred_up_axis": args.pred_up_axis if args.alignment == "yaw_similarity" else None,
        "gt_up_axis": args.gt_up_axis if args.alignment == "yaw_similarity" else None,
        "object_assignment": args.object_assignment,
        "com_method": args.com_method,
        "alignment_num_points": int(len(alignment_pred_points)),
        "pred_to_gt_transform": pred_to_gt_transform.tolist(),
        "reconstruction_alignment": "saved_first_frame_fit" if args.fixed_fit_transforms_json is not None else args.alignment,
        "reconstruction_alignment_scope": (
            "saved_first_frame_fit_sidecar" if args.fixed_fit_transforms_json is not None else
            "first_frame_point_cloud" if args.alignment == "first_frame_similarity"
            else "multi_anchor_point_cloud" if args.alignment == "multi_anchor_similarity"
            else alignment_source if args.alignment != "none"
            else "none"
        ),
        "reconstruction_alignment_num_points": int(len(alignment_pred_points)),
        "reconstruction_alignment_center_method": args.com_method,
        "reconstruction_alignment_scale": float(np.cbrt(abs(np.linalg.det(pred_to_gt_transform[:3, :3])))) if aligned_transform is not None else 1.0,
        "reconstruction_alignment_rotation": (
            (pred_to_gt_transform[:3, :3] / float(np.cbrt(abs(np.linalg.det(pred_to_gt_transform[:3, :3]))))).tolist()
            if aligned_transform is not None and abs(float(np.linalg.det(pred_to_gt_transform[:3, :3]))) > 0.0
            else np.eye(3, dtype=np.float64).tolist()
        ),
        "reconstruction_alignment_translation_x": float(pred_to_gt_transform[0, 3]),
        "reconstruction_alignment_translation_y": float(pred_to_gt_transform[1, 3]),
        "reconstruction_alignment_translation_z": float(pred_to_gt_transform[2, 3]),
        "reconstruction_alignment_anchor_frames": alignment_anchor_frames,
        "reconstruction_alignment_anchor_count": len(alignment_anchor_frames),
        "reconstruction_alignment_anchor_policy": args.alignment_anchor_policy,
        "fixed_fit_transforms_json": str(args.fixed_fit_transforms_json.expanduser().resolve()) if args.fixed_fit_transforms_json else None,
        "gt_frame_offset": args.gt_frame_offset,
        "reconstruction_alignment_trim_fraction": args.alignment_trim_fraction,
        "reconstruction_alignment_rotation_starts": args.alignment_rotation_starts,
        "reconstruction_alignment_cost": alignment_diagnostics.get("cost", float("nan")),
        "reconstruction_alignment_iterations": alignment_diagnostics.get("iterations", 0),
        "reconstruction_alignment_num_correspondences": alignment_diagnostics.get("num_correspondences", 0),
        "reconstruction_alignment_num_starts": alignment_diagnostics.get("num_starts", 0),
        "object_assignment_map": object_assignment,
    }
    add_prefixed_means(summary, "scene", scene_rows)
    add_prefixed_means(summary, "object", object_rows)
    if args.alignment == "multi_anchor_similarity":
        add_prefixed_means(summary, "scene_heldout", [row for row in scene_rows if not row["alignment_anchor"]])
        add_prefixed_means(summary, "object_heldout", [row for row in object_rows if not row["alignment_anchor"]])

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w") as f:
        json.dump(
            {
                "summary": summary,
                "scene": scene_rows,
                "objects": object_rows,
            },
            f,
            indent=2,
            allow_nan=True,
        )
    write_csv(output_dir / "scene_metrics.csv", scene_rows)
    write_csv(output_dir / "object_metrics.csv", object_rows)
    write_csv(output_dir / "summary.csv", [summary])
    print(json.dumps(summary, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
