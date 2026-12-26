#!/usr/bin/env python3
"""Render a translucent prediction/GT surface overlay through rotating views.

By default, the prediction mesh is transformed with saved alignment metadata.
Use --no-alignment to compare native coordinates. The first shared frame is used
unless --frame-index is given; --gt-frame-offset handles datasets whose GT frame
filenames start at a different index than prediction frames.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.metric_utils import load_mesh_or_scene, scene_to_single_mesh  # noqa: E402
from src.utils.render_utils import (  # noqa: E402
    compute_global_center_and_radius,
    create_camera_pose_on_sphere,
    get_offscreen_renderer,
    render,
)


PRED_FRAME_RE = re.compile(r"dynamic_scene_frame_(\d+)\.glb$")
GT_FRAME_RE = re.compile(r"frame_(\d+)\.glb$")


def deterministic_vertex_sample(vertices: np.ndarray, max_points: int = 8192) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) <= max_points:
        return vertices
    order = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
    indices = np.linspace(0, len(order) - 1, max_points, dtype=np.int64)
    return vertices[order[indices]]


def crop_mesh_at_native_z_max(mesh: trimesh.Trimesh, z_max: float) -> dict[str, int]:
    """Drop predicted triangles crossing or beyond a native-coordinate Z cutoff."""
    vertices_before = len(mesh.vertices)
    faces_before = len(mesh.faces)
    if faces_before:
        face_vertices_z = np.asarray(mesh.vertices, dtype=np.float64)[mesh.faces, 2]
        mesh.update_faces(np.all(face_vertices_z <= z_max, axis=1))
        mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) < 3 or len(mesh.faces) == 0:
        raise ValueError(f"Prediction z cutoff {z_max} removed all usable mesh geometry")
    return {
        "vertices_before": vertices_before,
        "vertices_after": int(len(mesh.vertices)),
        "faces_before": faces_before,
        "faces_after": int(len(mesh.faces)),
    }


def largest_mesh_component(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, dict[str, int | float]]:
    """Return the largest-area connected component for fitting only."""
    components = mesh.split(only_watertight=False)
    if not components:
        if len(mesh.faces) == 0:
            raise ValueError("Cannot select a prediction component from a mesh without faces")
        return mesh.copy(), {
            "components_found": 1,
            "faces_total": int(len(mesh.faces)),
            "faces_selected": int(len(mesh.faces)),
            "vertices_total": int(len(mesh.vertices)),
            "vertices_selected": int(len(mesh.vertices)),
            "surface_area_total": float(mesh.area),
            "surface_area_selected": float(mesh.area),
        }
    selected = max(components, key=lambda component: (float(component.area), len(component.faces)))
    return selected, {
        "components_found": int(len(components)),
        "faces_total": int(len(mesh.faces)),
        "faces_selected": int(len(selected.faces)),
        "vertices_total": int(len(mesh.vertices)),
        "vertices_selected": int(len(selected.vertices)),
        "surface_area_total": float(mesh.area),
        "surface_area_selected": float(selected.area),
    }


def translation_only_icp(
    source_scaled: np.ndarray,
    target: np.ndarray,
    trim_fraction: float = 0.85,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
    initial_translation_offset: np.ndarray | None = None,
    initial_translation: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Fit translation only, keeping source scale and orientation fixed."""
    source_scaled = np.asarray(source_scaled, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if len(source_scaled) < 3 or len(target) < 3:
        raise ValueError("Translation-only ICP needs at least three points in each cloud")
    target_tree = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(target)
    if initial_translation is None:
        translation = target.mean(axis=0) - source_scaled.mean(axis=0)
    else:
        translation = np.asarray(initial_translation, dtype=np.float64).copy()
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("Initial translation must be a finite XYZ vector")
    if initial_translation_offset is not None:
        offset = np.asarray(initial_translation_offset, dtype=np.float64)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Initial translation offset must be a finite XYZ vector")
        translation += offset
    previous_rmse = float("inf")
    converged = False
    kept_count = 0
    rmse = float("nan")
    for iteration in range(max_iterations):
        distances, indices = target_tree.kneighbors(source_scaled + translation)
        distances = distances[:, 0]
        indices = indices[:, 0]
        kept_count = min(len(distances), max(3, int(np.ceil(len(distances) * trim_fraction))))
        keep = np.argpartition(distances, kept_count - 1)[:kept_count]
        updated = np.mean(target[indices[keep]] - source_scaled[keep], axis=0)
        residual = source_scaled[keep] + updated - target[indices[keep]]
        rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        delta = float(np.linalg.norm(updated - translation))
        translation = updated
        if delta <= tolerance and abs(previous_rmse - rmse) <= tolerance:
            converged = True
            break
        previous_rmse = rmse
    return translation, {
        "iterations": iteration + 1,
        "num_correspondences": int(kept_count),
        "final_rmse": rmse,
        "converged": converged,
        "rotation_constraint": "fixed_identity_update",
        "scale_constraint": "fixed",
        "trim_fraction_kept": float(trim_fraction),
    }


def frame_map(directory: Path, pattern: re.Pattern[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in directory.glob("*.glb"):
        match = pattern.search(path.name)
        if match:
            result[int(match.group(1))] = path
    return result


def grouped_track_frame_map(directory: Path, pattern: re.Pattern[str]) -> dict[int, dict[str, Path]]:
    """Map frame indices to one path per track under a dynamic/ directory."""
    result: dict[int, dict[str, Path]] = {}
    if not directory.is_dir():
        return result
    for track_dir in sorted(path for path in directory.iterdir() if path.is_dir()):
        for frame, path in frame_map(track_dir, pattern).items():
            result.setdefault(frame, {})[track_dir.name] = path
    return result


def load_frame_mesh(paths: Path | dict[str, Path], *, allow_empty_tracks: bool = False) -> trimesh.Trimesh:
    """Load one mesh or merge all tracks for a frame without fitting per-track transforms."""
    path_list = [paths[name] for name in sorted(paths)] if isinstance(paths, dict) else [paths]
    if not path_list:
        raise FileNotFoundError("No mesh paths were provided for this frame")
    meshes = []
    for path in path_list:
        try:
            mesh = scene_to_single_mesh(load_mesh_or_scene(path)).copy()
        except ValueError:
            if not allow_empty_tracks:
                raise
            continue
        if len(mesh.vertices) < 3 or len(mesh.faces) == 0:
            if not allow_empty_tracks:
                raise ValueError(f"Mesh has no usable faces: {path}")
            continue
        meshes.append(mesh)
    if not meshes:
        raise ValueError("Prediction frame contains no usable mesh geometry")
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


def load_prediction_frame_mesh(paths: Path | dict[str, Path]) -> trimesh.Trimesh:
    """Load available prediction tracks, ignoring tracks exported without geometry."""
    return load_frame_mesh(paths, allow_empty_tracks=True)


def load_alignment(path: Path) -> np.ndarray:
    with path.open() as stream:
        data = json.load(stream)
    transform = data.get("summary", {}).get("pred_to_gt_transform")
    if transform is None:
        transform = data.get("pred_to_gt_transform")
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"No finite 4x4 pred_to_gt_transform in {path}")
    return matrix


def colored_mesh(mesh: trimesh.Trimesh, color: tuple[int, int, int]) -> trimesh.Trimesh:
    mesh = mesh.copy()
    rgba = np.asarray([*color, 255], dtype=np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.tile(rgba, (len(mesh.vertices), 1)),
    )
    return mesh


def faded_overlay(prediction: Image.Image, ground_truth: Image.Image) -> Image.Image:
    prediction = prediction.convert("RGB")
    ground_truth = ground_truth.convert("RGB")
    faded_prediction = Image.blend(Image.new("RGB", prediction.size, "white"), prediction, 0.72)
    gt_array = np.asarray(ground_truth, dtype=np.uint8)
    coverage = (255 - gt_array.min(axis=2)).astype(np.float32) / 255.0
    mask = Image.fromarray(np.clip(coverage * (255.0 * 0.43), 0, 255).astype(np.uint8))
    return Image.composite(ground_truth, faded_prediction, mask)


def projected(point: np.ndarray, pose: np.ndarray, image_size: int, yfov: float) -> tuple[float, float] | None:
    camera_point = pose[:3, :3].T @ (point - pose[:3, 3])
    depth = -camera_point[2]
    if depth <= 1e-5:
        return None
    focal = image_size / (2.0 * math.tan(yfov / 2.0))
    x = image_size / 2.0 + focal * camera_point[0] / depth
    y = image_size / 2.0 - focal * camera_point[1] / depth
    return float(x), float(y)


def fmt_meter(value: float) -> str:
    if abs(value) < 5e-4:
        value = 0.0
    return f"{value:.1f}"


def draw_axes(
    image: Image.Image,
    pose: np.ndarray,
    world_low: np.ndarray,
    world_high: np.ndarray,
    center: np.ndarray,
    step: float,
    yfov: float,
    unit_label: str = "m",
) -> None:
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    colors = ((210, 45, 35), (20, 145, 55), (40, 75, 220))
    labels = tuple(f"{axis} ({unit_label})" for axis in ("X", "Y", "Z"))
    pad = max(0.08, 0.06 * float(np.max(world_high - world_low)))
    start_world = world_low - pad
    end_world = world_high + pad
    start = start_world - center

    for axis, (color, label) in enumerate(zip(colors, labels)):
        end_world_axis = end_world.copy()
        end_world_axis[[i for i in range(3) if i != axis]] = start_world[
            [i for i in range(3) if i != axis]
        ]
        p0 = projected(start, pose, image.width, yfov)
        p1 = projected(end_world_axis - center, pose, image.width, yfov)
        if p0 is None or p1 is None:
            continue
        draw.line((p0, p1), fill=color, width=3)

        delta = np.array(p1, dtype=float) - np.array(p0, dtype=float)
        length = float(np.linalg.norm(delta))
        if length > 1:
            direction = delta / length
            perpendicular = np.array([-direction[1], direction[0]])
            tip = np.array(p1)
            left = tip - 11 * direction + 5 * perpendicular
            right = tip - 11 * direction - 5 * perpendicular
            draw.polygon([tuple(tip), tuple(left), tuple(right)], fill=color)
            draw.text((p1[0] + 3, p1[1] - 8), label, fill=color, font=font)

        first_tick = math.ceil(world_low[axis] / step - 1e-9) * step
        last_tick = math.floor(world_high[axis] / step + 1e-9) * step
        other_axes = [i for i in range(3) if i != axis]
        for value in np.arange(first_tick, last_tick + step * 0.25, step):
            tick_world = start_world.copy()
            tick_world[axis] = value
            tick = projected(tick_world - center, pose, image.width, yfov)
            tick_end_world = tick_world.copy()
            tick_end_world[other_axes] += pad * 0.035
            tick_end = projected(tick_end_world - center, pose, image.width, yfov)
            if tick is None or tick_end is None:
                continue
            draw.line((tick, tick_end), fill=color, width=1)
            draw.text((tick[0] + 2, tick[1] - 9), fmt_meter(value), fill=(20, 20, 20), font=font)


def overlay_frame(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    center: np.ndarray,
    world_low: np.ndarray,
    world_high: np.ndarray,
    azimuth: float,
    elevation: float,
    camera_radius: float,
    size: int,
    tick_step: float,
    renderer: pyrender.OffscreenRenderer,
    title_prefix: str = "Yaw Umeyama overlay",
    prediction_label: str = "Prediction (aligned)",
    axis_unit_label: str = "m",
) -> Image.Image:
    yfov = math.radians(55.0)
    camera = pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=1.0, znear=0.01, zfar=max(100.0, camera_radius * 20))
    pose = create_camera_pose_on_sphere(azimuth, elevation, camera_radius)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)
    pred_scene = pyrender.Scene.from_trimesh_scene(trimesh.Scene(colored_mesh(pred, (185, 65, 48))))
    gt_scene = pyrender.Scene.from_trimesh_scene(trimesh.Scene(colored_mesh(gt, (0, 190, 245))))
    pred_scene.bg_color = np.ones(4, dtype=np.float32)
    gt_scene.bg_color = np.ones(4, dtype=np.float32)
    pred_image, _ = render(pred_scene, renderer, camera, pose, light, return_type="pil")
    gt_image, _ = render(gt_scene, renderer, camera, pose, light, return_type="pil")
    image = faded_overlay(pred_image, gt_image)

    draw_axes(image, pose, world_low, world_high, center, tick_step, yfov, axis_unit_label)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((9, 8), f"{title_prefix} · view {azimuth % 360:03.0f}°", fill=(20, 20, 20), font=font)
    draw.rectangle((9, 27, 20, 38), fill=(185, 65, 48))
    draw.text((26, 27), prediction_label, fill=(20, 20, 20), font=font)
    draw.rectangle((9, 43, 20, 54), fill=(0, 190, 245))
    draw.text((26, 43), "Ground truth", fill=(20, 20, 20), font=font)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--alignment-metadata", type=Path, default=None)
    parser.add_argument(
        "--saved-transforms-json", type=Path, default=None,
        help="Apply prediction_transform and ground_truth_transform from a saved first-frame fit sidecar without refitting.",
    )
    parser.add_argument(
        "--no-alignment",
        action="store_true",
        help="Render prediction and GT in their native coordinates without applying a fitted transform.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--transforms-only",
        action="store_true",
        help="Compute and save the alignment sidecar without creating the optional rendered overlay.",
    )
    parser.add_argument("--frame-index", type=int, default=None, help="Default: first shared frame")
    parser.add_argument(
        "--animate-sequence", action="store_true",
        help="Render every shared prediction/GT frame with one fixed camera and transform.",
    )
    parser.add_argument(
        "--gt-frame-offset",
        type=int,
        default=0,
        help="Subtract this value from GT filename frame indices before matching prediction frames.",
    )
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--view-step-degrees", type=int, default=10)
    parser.add_argument("--hold-ms", type=int, default=660)
    parser.add_argument("--tick-step-m", type=float, default=0.2)
    parser.add_argument("--azimuth-start", type=float, default=35.0)
    parser.add_argument("--elevation", type=float, default=20.0)
    parser.add_argument("--camera-scale", type=float, default=2.2)
    parser.add_argument("--title-prefix", default="Yaw Umeyama overlay", help="Text shown in the upper-left corner.")
    parser.add_argument("--pred-track", default=None, help="Render one prediction track such as object_000, or 'all' to merge every dynamic track and apply one global fit.")
    parser.add_argument("--gt-track", default=None, help="Render one GT track such as object_000, or 'all' to merge every GT dynamic track.")
    parser.add_argument(
        "--normalize-from-first-gt-frame",
        action="store_true",
        help=("Flip/center/normalize the first shared human GT frame, choose prediction scale from the "
              "GT-to-predicted extent ratio on --height-axis, then fit translation only with first-frame ICP."),
    )
    parser.add_argument(
        "--gt-yaw-degrees", type=float, default=0.0,
        help="Rotate GT about Y before optional first-frame GT normalization (e.g. 180).",
    )
    parser.add_argument("--normalization-max-extent", type=float, default=1.9,
                        help="Longest first-frame GT bbox extent after normalization (default: 1.9; ignored with --preserve-gt-scale).")
    parser.add_argument(
        "--preserve-gt-scale", action="store_true",
        help="Only center GT; retain its existing scale and match prediction scale-axis extent to it.",
    )
    parser.add_argument("--scale-multiplier", type=float, default=1.0,
                        help="Manual multiplier applied to the automatic GT/prediction scale-axis extent ratio.")
    parser.add_argument("--height-scale-override", type=float, default=None,
                        help="Use this direct prediction/GT scale-axis extent ratio instead of the automatic ratio.")
    parser.add_argument("--height-axis", choices=("x", "y", "z"), default="y",
                        help="Axis used to measure prediction/GT extent for automatic scale selection (default: y).")
    parser.add_argument(
        "--fit-prediction-component",
        choices=("largest", "all"),
        default="largest",
        help=("Prediction geometry used for automatic scale and translation ICP. "
              "Default: largest-surface-area connected component. The full prediction "
              "remains visible in the overlay; use 'all' to fit every component."),
    )
    parser.add_argument("--translation-icp-initial-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"),
                        help="XYZ offset added to centroid-based translation before translation-only ICP.")
    parser.add_argument("--translation-icp-initial-translation", type=float, nargs=3, default=None,
                        metavar=("X", "Y", "Z"),
                        help="Absolute XYZ translation seed for translation-only ICP; replaces centroid initialization.")
    parser.add_argument("--pred-native-z-max", type=float, default=None,
                        help="Discard predicted mesh faces crossing or beyond this native-coordinate Z cutoff before fitting and rendering.")
    parser.add_argument("--pred-icp-native-z-max", type=float, default=None,
                        help="Discard predicted mesh faces crossing or beyond this native-coordinate Z cutoff for fitting only; render the full prediction.")
    parser.add_argument("--post-translation-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"),
                        help="XYZ translation added after ICP has converged; does not affect ICP correspondences.")
    parser.add_argument("--translation-icp-trim-fraction", type=float, default=0.85,
                        help="Fraction of nearest-neighbor pairs retained by translation-only ICP.")
    args = parser.parse_args()

    if args.no_alignment and (args.alignment_metadata is not None or args.saved_transforms_json is not None):
        parser.error("--no-alignment cannot be combined with alignment metadata or saved transforms")
    if args.alignment_metadata is not None and args.saved_transforms_json is not None:
        parser.error("--alignment-metadata and --saved-transforms-json are mutually exclusive")
    if not args.no_alignment and args.alignment_metadata is None and args.saved_transforms_json is None:
        parser.error("--alignment-metadata or --saved-transforms-json is required unless --no-alignment is set")
    if args.normalize_from_first_gt_frame and not args.no_alignment:
        parser.error("--normalize-from-first-gt-frame requires --no-alignment")
    if args.saved_transforms_json is not None and args.normalize_from_first_gt_frame:
        parser.error("--saved-transforms-json cannot be combined with --normalize-from-first-gt-frame")
    if args.animate_sequence and args.frame_index is not None:
        parser.error("--animate-sequence cannot be combined with --frame-index")
    if args.normalization_max_extent <= 0:
        parser.error("--normalization-max-extent must be positive")
    if args.scale_multiplier <= 0:
        parser.error("--scale-multiplier must be positive")
    if args.height_scale_override is not None and args.height_scale_override <= 0:
        parser.error("--height-scale-override must be positive")
    if not 0.0 < args.translation_icp_trim_fraction <= 1.0:
        parser.error("--translation-icp-trim-fraction must be in (0, 1]")

    if args.view_step_degrees <= 0 or 360 % args.view_step_degrees:
        parser.error("--view-step-degrees must be a positive divisor of 360")
    if args.tick_step_m <= 0 or args.hold_ms <= 0:
        parser.error("tick step and hold duration must be positive")

    track_frame_re = re.compile(r"frame_(\d+)\.glb$")
    if args.pred_track == "all":
        pred_tracks = grouped_track_frame_map(args.pred_dir / "dynamic", track_frame_re)
    else:
        pred_frame_dir = args.pred_dir / "dynamic" / args.pred_track if args.pred_track else args.pred_dir / "dynamic"
        pred_tracks = frame_map(pred_frame_dir, track_frame_re if args.pred_track else PRED_FRAME_RE)
    if args.gt_track == "all":
        gt_tracks = grouped_track_frame_map(args.gt_dir / "dynamic", track_frame_re)
    else:
        gt_frame_dir = args.gt_dir / "dynamic" / args.gt_track if args.gt_track else args.gt_dir
        gt_tracks = frame_map(gt_frame_dir, track_frame_re if args.gt_track else GT_FRAME_RE)
    if args.gt_frame_offset:
        gt_tracks = {frame - args.gt_frame_offset: path for frame, path in gt_tracks.items()}
    common = sorted(set(pred_tracks) & set(gt_tracks))
    if not common:
        raise FileNotFoundError(f"No shared prediction/GT frame under {args.pred_dir} and {args.gt_dir}")

    usable_common = []
    prediction_meshes = {}
    for candidate in common:
        try:
            prediction_meshes[candidate] = load_prediction_frame_mesh(pred_tracks[candidate])
        except (OSError, ValueError) as exc:
            print(f"Skipping prediction frame {candidate}: {exc}", file=sys.stderr)
            continue
        usable_common.append(candidate)
    if not usable_common:
        raise ValueError(f"No shared prediction frame has usable geometry under {args.pred_dir}")

    if args.frame_index is None:
        frame_index = usable_common[0]
    else:
        frame_index = args.frame_index
        if frame_index not in pred_tracks or frame_index not in gt_tracks:
            raise FileNotFoundError(f"Frame {frame_index} is not present in both prediction and GT")
        if frame_index not in prediction_meshes:
            raise ValueError(f"Prediction frame {frame_index} contains no usable mesh geometry")

    gt_transform = None
    prediction_transform = None
    translation_icp_diagnostics = None
    prediction_z_cutoff_diagnostics = None
    prediction_component_diagnostics = None
    gt_rotation = np.eye(4, dtype=np.float64)
    if args.gt_yaw_degrees:
        angle = math.radians(args.gt_yaw_degrees)
        cosine, sine = math.cos(angle), math.sin(angle)
        gt_rotation[:3, :3] = np.asarray(
            [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
            dtype=np.float64,
        )
    if args.normalize_from_first_gt_frame:
        fit_frame = usable_common[0]
        fit_gt = load_frame_mesh(gt_tracks[fit_frame])
        fit_gt.apply_transform(gt_rotation)
        fit_low, fit_high = np.asarray(fit_gt.bounds, dtype=np.float64)
        gt_fit_center = 0.5 * (fit_low + fit_high)
        fit_z_cutoff = (
            args.pred_icp_native_z_max
            if args.pred_icp_native_z_max is not None
            else args.pred_native_z_max
        )
        fit_prediction_paths = pred_tracks[fit_frame]
        if isinstance(fit_prediction_paths, dict):
            fit_components = []
            per_track_component_diagnostics = {}
            per_track_cutoff_diagnostics = {}
            for track_name in sorted(fit_prediction_paths):
                try:
                    track_mesh = load_frame_mesh(fit_prediction_paths[track_name])
                except (OSError, ValueError):
                    print(f"Skipping empty prediction track {track_name} at fit frame {fit_frame}", file=sys.stderr)
                    continue
                if fit_z_cutoff is not None:
                    per_track_cutoff_diagnostics[track_name] = crop_mesh_at_native_z_max(track_mesh, fit_z_cutoff)
                if args.fit_prediction_component == "largest":
                    track_mesh, component_info = largest_mesh_component(track_mesh)
                else:
                    component_info = {
                        "components_found": int(len(track_mesh.split(only_watertight=False))),
                        "faces_total": int(len(track_mesh.faces)),
                        "faces_selected": int(len(track_mesh.faces)),
                        "vertices_total": int(len(track_mesh.vertices)),
                        "vertices_selected": int(len(track_mesh.vertices)),
                        "surface_area_total": float(track_mesh.area),
                        "surface_area_selected": float(track_mesh.area),
                    }
                per_track_component_diagnostics[track_name] = component_info
                fit_components.append(track_mesh)
            if not fit_components:
                raise ValueError(f"No prediction tracks have usable geometry at fit frame {fit_frame}")
            fit_pred = fit_components[0] if len(fit_components) == 1 else trimesh.util.concatenate(fit_components)
            prediction_component_diagnostics = {
                "selection_scope": "largest_component_per_prediction_track",
                "tracks": per_track_component_diagnostics,
            }
            if per_track_cutoff_diagnostics:
                prediction_z_cutoff_diagnostics = per_track_cutoff_diagnostics
        else:
            fit_pred = prediction_meshes[fit_frame].copy()
            if fit_z_cutoff is not None:
                prediction_z_cutoff_diagnostics = crop_mesh_at_native_z_max(fit_pred, fit_z_cutoff)
            if args.fit_prediction_component == "largest":
                fit_pred, prediction_component_diagnostics = largest_mesh_component(fit_pred)
            else:
                prediction_component_diagnostics = {
                    "components_found": int(len(fit_pred.split(only_watertight=False))),
                    "faces_total": int(len(fit_pred.faces)),
                    "faces_selected": int(len(fit_pred.faces)),
                    "vertices_total": int(len(fit_pred.vertices)),
                    "vertices_selected": int(len(fit_pred.vertices)),
                    "surface_area_total": float(fit_pred.area),
                    "surface_area_selected": float(fit_pred.area),
                }
        gt_vertices = np.asarray(fit_gt.vertices, dtype=np.float64)
        pred_vertices = np.asarray(fit_pred.vertices, dtype=np.float64)
        height_axis_index = {"x": 0, "y": 1, "z": 2}[args.height_axis]
        gt_height = float(np.max(gt_vertices[:, height_axis_index]) - np.min(gt_vertices[:, height_axis_index]))
        pred_height = float(np.max(pred_vertices[:, height_axis_index]) - np.min(pred_vertices[:, height_axis_index]))
        if not np.isfinite(gt_height) or not np.isfinite(pred_height) or min(gt_height, pred_height) <= 1e-12:
            raise ValueError(
                f"Invalid first-frame human {args.height_axis.upper()} heights (GT={gt_height}, prediction={pred_height})"
            )
        automatic_height_scale = gt_height / pred_height
        selected_height_scale = (
            automatic_height_scale if args.height_scale_override is None
            else args.height_scale_override
        )
        applied_height_scale = selected_height_scale * args.scale_multiplier

        gt_extent = float(np.max(fit_high - fit_low))
        if not np.isfinite(gt_extent) or gt_extent <= 1e-12:
            raise ValueError(f"Invalid first-frame GT extent in {gt_tracks[fit_frame]}: {gt_extent}")
        gt_normalization_scale = (
            1.0 if args.preserve_gt_scale
            else args.normalization_max_extent / gt_extent
        )
        gt_transform = np.eye(4, dtype=np.float64)
        gt_transform[:3, :3] *= gt_normalization_scale
        gt_transform[:3, 3] = -gt_normalization_scale * gt_fit_center

        pred_points = deterministic_vertex_sample(pred_vertices) * (
            gt_normalization_scale * applied_height_scale
        )
        normalized_gt_vertices = (gt_vertices - gt_fit_center) * gt_normalization_scale
        gt_points = deterministic_vertex_sample(normalized_gt_vertices)
        prediction_translation, translation_icp_diagnostics = translation_only_icp(
            pred_points,
            gt_points,
            trim_fraction=args.translation_icp_trim_fraction,
            initial_translation_offset=np.asarray(args.translation_icp_initial_offset, dtype=np.float64),
            initial_translation=(
                None if args.translation_icp_initial_translation is None
                else np.asarray(args.translation_icp_initial_translation, dtype=np.float64)
            ),
        )
        icp_translation = prediction_translation.copy()
        post_translation_offset = np.asarray(args.post_translation_offset, dtype=np.float64)
        if post_translation_offset.shape != (3,) or not np.isfinite(post_translation_offset).all():
            raise ValueError("Post-translation offset must be a finite XYZ vector")
        prediction_translation = icp_translation + post_translation_offset
        prediction_transform = np.eye(4, dtype=np.float64)
        prediction_transform[:3, :3] *= gt_normalization_scale * applied_height_scale
        prediction_transform[:3, 3] = prediction_translation
        sidecar = args.output.with_suffix(".transforms.json")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(
            json.dumps(
                {
                    "fit_frame_index": int(fit_frame),
                    "fit_gt_frame": str(gt_tracks[fit_frame]),
                    "fit_prediction_frame": str(pred_tracks[fit_frame]),
                    "fit_prediction_tracks": (
                        sorted(pred_tracks[fit_frame])
                        if isinstance(pred_tracks[fit_frame], dict)
                        else [args.pred_track] if args.pred_track else ["dynamic_scene"]
                    ),
                    "prediction_transform_scope": (
                        "one_global_transform_for_all_dynamic_tracks"
                        if args.pred_track == "all"
                        else "one_global_transform_for_selected_prediction"
                    ),
                    "gt_yaw_degrees": float(args.gt_yaw_degrees),
                    "scale_selection_axis": args.height_axis,
                    "prediction_native_z_max_cutoff": args.pred_native_z_max,
                    "prediction_icp_native_z_max_cutoff": fit_z_cutoff,
                    "prediction_render_native_z_max_cutoff": args.pred_native_z_max,
                    "prediction_z_cutoff_mesh_counts": prediction_z_cutoff_diagnostics,
                    "fit_prediction_component_policy": args.fit_prediction_component,
                    "prediction_component_diagnostics": prediction_component_diagnostics,
                    "normalization_max_extent": float(args.normalization_max_extent),
                    "preserve_gt_scale": bool(args.preserve_gt_scale),
                    "first_frame_gt_bbox_center_after_yaw": gt_fit_center.tolist(),
                    "first_frame_gt_scale_axis_extent_after_yaw": gt_height,
                    "first_frame_prediction_scale_axis_extent": pred_height,
                    "automatic_prediction_height_scale": automatic_height_scale,
                    "prediction_height_scale_override": args.height_scale_override,
                    "selected_prediction_height_scale": selected_height_scale,
                    "prediction_height_scale_source": "manual_override" if args.height_scale_override is not None else "automatic_extent_ratio",
                    "manual_scale_multiplier": float(args.scale_multiplier),
                    "applied_prediction_height_scale": applied_height_scale,
                    "gt_normalization_scale": float(gt_normalization_scale),
                    "prediction_scale_in_normalized_coordinates": float(gt_normalization_scale * applied_height_scale),
                    "prediction_translation_icp_xyz": prediction_translation.tolist(),
                    "prediction_translation_icp_fit_xyz": icp_translation.tolist(),
                    "translation_icp_initial_offset_xyz": [float(v) for v in args.translation_icp_initial_offset],
                    "translation_icp_initial_translation_xyz": (
                        None if args.translation_icp_initial_translation is None
                        else [float(v) for v in args.translation_icp_initial_translation]
                    ),
                    "post_translation_offset_xyz": post_translation_offset.tolist(),
                    "translation_icp_diagnostics": translation_icp_diagnostics,
                    "prediction_transform": prediction_transform.tolist(),
                    "ground_truth_transform": (gt_transform @ gt_rotation).tolist(),
                    "note": "GT first-frame bbox defines centering and scene normalization. Prediction scale is the first-frame GT/prediction height ratio on the selected axis times the manual multiplier; translation-only ICP fits the first frame using the selected component, or the largest component from each track when all dynamic tracks are selected. One global prediction transform is applied to the full prediction scene for display. GT yaw is applied to GT only.",
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    if args.transforms_only:
        sidecar = args.output.with_suffix(".transforms.json")
        if sidecar.is_file():
            print(f"Wrote alignment transforms without rendering: {sidecar}")
        else:
            print("No fitted transform sidecar was requested; skipping overlay rendering")
        return

    transform = None if args.no_alignment or args.saved_transforms_json is not None else load_alignment(args.alignment_metadata)
    saved_prediction_transform = None
    saved_gt_transform = None
    if args.saved_transforms_json is not None:
        saved_transforms = json.loads(args.saved_transforms_json.expanduser().read_text(encoding="utf-8"))
        saved_prediction_transform = np.asarray(saved_transforms["prediction_transform"], dtype=np.float64)
        saved_gt_transform = np.asarray(saved_transforms["ground_truth_transform"], dtype=np.float64)
        for name, matrix in (("prediction_transform", saved_prediction_transform), ("ground_truth_transform", saved_gt_transform)):
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(f"{name} in {args.saved_transforms_json} must be a finite 4x4 matrix")
    def transformed_pair(index: int) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
        pred_mesh = prediction_meshes[index].copy()
        if args.pred_native_z_max is not None:
            crop_mesh_at_native_z_max(pred_mesh, args.pred_native_z_max)
        gt_mesh = load_frame_mesh(gt_tracks[index])
        if transform is not None:
            pred_mesh.apply_transform(transform)
        if gt_transform is not None:
            pred_mesh.apply_transform(prediction_transform)
            gt_mesh.apply_transform(gt_transform @ gt_rotation)
        elif saved_prediction_transform is not None:
            pred_mesh.apply_transform(saved_prediction_transform)
            gt_mesh.apply_transform(saved_gt_transform)
        elif args.gt_yaw_degrees:
            gt_mesh.apply_transform(gt_rotation)
        return pred_mesh, gt_mesh

    frame_indices = usable_common if args.animate_sequence else [frame_index]
    mesh_pairs = [transformed_pair(index) for index in frame_indices]
    all_meshes = [mesh for pair in mesh_pairs for mesh in pair]
    original_bounds = np.concatenate([mesh.bounds for mesh in all_meshes], axis=0)
    world_low, world_high = original_bounds.min(axis=0), original_bounds.max(axis=0)
    center, radius = compute_global_center_and_radius(all_meshes)
    for mesh in all_meshes:
        mesh.apply_translation(-center)

    frames = []
    renderer = get_offscreen_renderer(args.image_size, args.image_size)
    prediction_label = (
        "Prediction (height-scaled, translation ICP)" if gt_transform is not None
        else "Prediction (saved first-frame transform)" if saved_prediction_transform is not None
        else "Prediction (native coordinates)" if args.no_alignment
        else "Prediction (aligned)"
    )
    axis_unit_label = "normalized" if gt_transform is not None or saved_prediction_transform is not None else "m"
    if args.animate_sequence:
        for index, (pred_mesh, gt_mesh) in zip(frame_indices, mesh_pairs):
            frames.append(
                overlay_frame(
                    pred_mesh, gt_mesh, center, world_low, world_high,
                    args.azimuth_start, args.elevation, args.camera_scale * radius,
                    args.image_size, args.tick_step_m, renderer,
                    f"Frame {index}: {args.title_prefix}", prediction_label, axis_unit_label,
                )
            )
    else:
        pred_mesh, gt_mesh = mesh_pairs[0]
        view_count = 360 // args.view_step_degrees
        for index in range(view_count):
            azimuth = args.azimuth_start + index * args.view_step_degrees
            frames.append(
                overlay_frame(
                    pred_mesh, gt_mesh, center, world_low, world_high, azimuth,
                    args.elevation, args.camera_scale * radius, args.image_size,
                    args.tick_step_m, renderer, args.title_prefix, prediction_label, axis_unit_label,
                )
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    png_path = args.output.with_name(f"{args.output.stem}_frame0.png")
    frames[0].save(png_path)
    paletted = [frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for frame in frames]
    paletted[0].save(
        args.output,
        save_all=True,
        append_images=paletted[1:],
        duration=args.hold_ms,
        loop=0,
        optimize=False,
    )
    if args.animate_sequence:
        print(f"Rendered {len(frame_indices)} shared sequence frames; wrote {args.output} and {png_path}")
    else:
        print(f"Used frame {frame_index}; wrote {args.output} and {png_path}")


if __name__ == "__main__":
    main()
