#!/usr/bin/env python3
"""Render separate HUMOTO GT/prediction views with TripoSG bounds.

GT and prediction are saved as separate, unlabelled images for front and side
views. Named GT meshes use the COM4D part palette; prediction retains its
exported colors and receives a wireframe [-1, 1]^3 box. Frames and views are
processed one at a time.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyrender
import trimesh
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.render_utils import (  # noqa: E402
    create_camera_pose_on_sphere,
    get_offscreen_renderer,
    render,
)


DEFAULT_BASE = Path(
    "/mnt/mocap_b/work/com4d/outputs/thesis_eval/"
    "humoto_late_sequences/inference_part_motion"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT.parent / "outputs/thesis_eval/qualitative_eval/sam3d"
PART_PALETTE = (
    (82, 170, 220, 255),
    (215, 91, 78, 255),
    (45, 136, 117, 255),
    (247, 172, 83, 255),
    (124, 121, 121, 255),
    (127, 171, 209, 255),
    (243, 152, 101, 255),
    (145, 204, 192, 255),
    (150, 59, 121, 255),
    (181, 206, 78, 255),
    (189, 119, 149, 255),
    (199, 193, 222, 255),
    (200, 151, 54, 255),
    (236, 110, 102, 255),
    (238, 182, 212, 255),
)
MODEL_NAMES = {
    "deform_base10k_matrix_teacher_refine10k": (
        "deform_base10k_matrix_teacher_refine8k",
        "deform_base10k_matrix_teacher_refine10k",
    ),
}
DEFAULT_MODELS = (
    "baseline",
    "deform_base10k_df_refine10k",
    "deform_base10k_df_tripo_refine10k",
    "deform_base10k_matrix_teacher_refine10k",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", default="move_flower_from_basket_90_to_vase-399",
        help="HUMOTO sample name.",
    )
    parser.add_argument(
        "--prediction-root", type=Path, action="append", default=None,
        help=("Prediction sample directory. Repeat for multiple roots. Defaults to "
              "the native and SAM3D-assisted sample directories."),
    )
    parser.add_argument(
        "--gt-root", type=Path, default=None,
        help="Directory containing frame_0000.glb; defaults to the matching humoto_gt directory.",
    )
    parser.add_argument(
        "--metadata", type=Path, default=None,
        help="HUMOTO metadata JSON; defaults to humoto_input/<sample>/humoto_metadata.json.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
        help=("Root for rendered images. When set, images go under "
              "<output-root>/<sample>/{native,sam3d_assisted}; GT is saved once in the sample directory."),
    )
    parser.add_argument(
        "--model", default="all",
        help="Model variant to render, or 'all'. Defaults to all four known variants.",
    )
    parser.add_argument("--frame", type=int, default=0,
                        help="Zero-based frame index to render (default: 0).")
    parser.add_argument("--list-frames", action="store_true",
                        help="List GT/prediction frame availability, then exit.")
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--wire-count", type=int, default=10,
                        help="Interior wire count per side face and per top/bottom grid direction.")
    parser.add_argument("--wire-radius", type=float, default=0.0065,
                        help="Wire radius in prediction coordinates.")
    parser.add_argument("--camera-distance", type=float, default=4.0,
                        help="Shared camera distance unless overridden below (default: 4).")
    parser.add_argument("--gt-camera-distance", type=float, default=None,
                        help="GT camera distance; defaults to --camera-distance.")
    parser.add_argument("--prediction-camera-distance", type=float, default=None,
                        help="Prediction camera distance; defaults to --camera-distance.")
    parser.add_argument("--side-azimuth", type=float, default=90.0,
                        help="Azimuth for the rotated side view in degrees (default: 90).")
    return parser.parse_args()


def model_dir_name(pretty_name: str, root: Path) -> str:
    override = MODEL_NAMES.get(pretty_name)
    if override is None:
        return pretty_name
    # A native root uses the 10k checkpoint; SAM3D outputs use the 8k tag.
    return override[1] if "predictions_sam3d" not in str(root) else override[0]


def load_scene(path: Path) -> trimesh.Scene:
    loaded = trimesh.load(path, force="scene", process=False)
    return loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)


def available_indices(directory: Path, pattern: str) -> set[int]:
    regex = re.compile(pattern)
    return {
        int(match.group(1))
        for path in directory.glob("*.glb")
        if (match := regex.fullmatch(path.name)) is not None
    }


def summarize_indices(indices: set[int]) -> str:
    if not indices:
        return "none"
    ordered = sorted(indices)
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"{ordered[0]}-{ordered[-1]} ({len(ordered)} frames)"
    return ", ".join(str(index) for index in ordered)


def load_part_colors(metadata_path: Path) -> dict[str, tuple[int, int, int, int]]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    static_parts = sorted(metadata.get("static_parts", []), key=lambda part: int(part["index"]))
    dynamic_parts = sorted(metadata.get("dynamic_parts", []), key=lambda part: int(part["index"]))
    ordered_parts = static_parts + dynamic_parts
    if not ordered_parts:
        raise ValueError(f"No static_parts or dynamic_parts in {metadata_path}")
    return {
        str(part["name"]).lower(): PART_PALETTE[index % len(PART_PALETTE)]
        for index, part in enumerate(ordered_parts)
    }


def recolor_gt(
    scene: trimesh.Scene,
    part_colors: dict[str, tuple[int, int, int, int]],
) -> trimesh.Scene:
    for node in list(scene.graph.nodes_geometry):
        _, geometry_name = scene.graph[node]
        lower_name = geometry_name.lower()
        if lower_name.startswith("mixamorig:"):
            key = "human"
        else:
            key = next(
                (part for part in part_colors if lower_name.startswith(part)), None
            )
        if key is None:
            continue
        mesh = scene.geometry[geometry_name]
        rgba = np.asarray(part_colors[key], dtype=np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(
            mesh=mesh,
            vertex_colors=np.tile(rgba, (len(mesh.vertices), 1)),
            face_colors=np.tile(rgba, (len(mesh.faces), 1)),
        )
    return scene


def cylinder_between(start: np.ndarray, end: np.ndarray, radius: float) -> trimesh.Trimesh:
    delta = end - start
    length = float(np.linalg.norm(delta))
    rod = trimesh.creation.cylinder(radius=radius, height=length, sections=6)
    rod.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], delta / length))
    rod.apply_translation((start + end) * 0.5)
    return rod


def cube_wireframe(
    count: int, radius: float, center: np.ndarray
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Create 12 cube edges, horizontal wires on four sides, and top/bottom grids."""
    if count < 1:
        raise ValueError("wire-count must be positive")
    outer_rods: list[trimesh.Trimesh] = []
    inner_rods: list[trimesh.Trimesh] = []
    low, high = -1.0, 1.0
    levels = np.linspace(low, high, count + 2, dtype=np.float64)[1:-1]

    # Cube edges.
    for y in (low, high):
        for z in (low, high):
            outer_rods.append(cylinder_between(np.array([low, y, z]), np.array([high, y, z]), radius))
        for x in (low, high):
            outer_rods.append(cylinder_between(np.array([x, y, low]), np.array([x, y, high]), radius))
    for x in (low, high):
        for z in (low, high):
            outer_rods.append(cylinder_between(np.array([x, low, z]), np.array([x, high, z]), radius))

    # Ten horizontal wires per vertical side face, evenly spaced in height.
    for y in levels:
        inner_rods.append(cylinder_between(np.array([low, y, low]), np.array([high, y, low]), radius))
        inner_rods.append(cylinder_between(np.array([low, y, high]), np.array([high, y, high]), radius))
        inner_rods.append(cylinder_between(np.array([low, y, low]), np.array([low, y, high]), radius))
        inner_rods.append(cylinder_between(np.array([high, y, low]), np.array([high, y, high]), radius))

    # Top and bottom faces get ten parallel lines; their orientation is secondary.
    for y in (low, high):
        for t in levels:
            inner_rods.append(cylinder_between(np.array([low, y, t]), np.array([high, y, t]), radius))

    def combine(rods: list[trimesh.Trimesh], color: tuple[int, int, int, int]) -> trimesh.Trimesh:
        mesh = trimesh.util.concatenate(rods)
        rgba = np.array(color, dtype=np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(
            mesh=mesh,
            vertex_colors=np.tile(rgba, (len(mesh.vertices), 1)),
            face_colors=np.tile(rgba, (len(mesh.faces), 1)),
        )
        mesh.apply_translation(center)
        return mesh

    return combine(outer_rods, (0, 0, 0, 255)), combine(inner_rods, (0, 0, 0, 51))


def render_comparison(
    prediction_path: Path,
    gt_path: Path,
    output_dir: Path,
    gt_output_dir: Path,
    frame_index: int,
    size: int,
    wire_count: int,
    wire_radius: float,
    pred_center: np.ndarray,
    gt_center: np.ndarray,
    gt_camera_distance: float,
    prediction_camera_distance: float,
    side_azimuth: float,
    part_colors: dict[str, tuple[int, int, int, int]],
    prediction_name: str,
    save_gt: bool,
) -> None:
    prediction = load_scene(prediction_path)
    gt = recolor_gt(load_scene(gt_path), part_colors)
    # Anchor prediction at the normalized cube origin; GT uses one fixed frame-0 center.
    prediction.apply_translation(-pred_center)
    gt.apply_translation(-gt_center)
    outer_wires, inner_wires = cube_wireframe(wire_count, wire_radius, center=-pred_center)

    prediction_scene = pyrender.Scene.from_trimesh_scene(prediction)
    prediction_scene.bg_color = np.array([1.0, 1.0, 1.0, 1.0])
    wire_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.0, 0.0, 0.0, 1.0],
        emissiveFactor=[0.0, 0.0, 0.0],
        metallicFactor=0.0,
        roughnessFactor=0.75,
        alphaMode="OPAQUE",
        doubleSided=True,
    )
    prediction_scene.add(
        pyrender.Mesh.from_trimesh(outer_wires, material=wire_material, smooth=True),
        name="triposg_normalized_cube_outer_edges",
    )
    inner_wire_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.0, 0.0, 0.0, 0.20],
        emissiveFactor=[0.0, 0.0, 0.0],
        metallicFactor=0.0, roughnessFactor=0.75, alphaMode="BLEND", doubleSided=True,
    )
    prediction_scene.add(
        pyrender.Mesh.from_trimesh(inner_wires, material=inner_wire_material, smooth=True),
        name="triposg_normalized_cube_intermediate_wires",
    )
    gt_scene = pyrender.Scene.from_trimesh_scene(gt)
    gt_scene.bg_color = np.array([1.0, 1.0, 1.0, 1.0])

    camera = pyrender.PerspectiveCamera(
        yfov=np.deg2rad(55.0), aspectRatio=1.0, znear=0.1, zfar=100.0
    )
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)
    renderer = get_offscreen_renderer(size, size)
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_output_dir.mkdir(parents=True, exist_ok=True)
    for azimuth, view_name in ((0.0, "front"), (side_azimuth, "side")):
        gt_pose = create_camera_pose_on_sphere(
            azimuth=azimuth, elevation=0.0, radius=gt_camera_distance
        )
        pred_pose = create_camera_pose_on_sphere(
            azimuth=azimuth, elevation=0.0, radius=prediction_camera_distance
        )
        gt_image, _ = render(gt_scene, renderer, camera, gt_pose, light, return_type="pil")
        pred_image, _ = render(prediction_scene, renderer, camera, pred_pose, light, return_type="pil")
        gt_out = gt_output_dir / f"GT_{view_name}_frame{frame_index}.png"
        pred_out = output_dir / f"pred_{prediction_name}_{view_name}_frame{frame_index}.png"
        if save_gt:
            gt_image.convert("RGB").save(gt_out)
        pred_image.convert("RGB").save(pred_out)
        print(f"  saved {pred_out.name}" + (f" and {gt_out.name}" if save_gt else ""), flush=True)
        del gt_image, pred_image
    del prediction, gt, outer_wires, inner_wires, prediction_scene, gt_scene
    gc.collect()


def main() -> None:
    args = parse_args()
    if args.render_size < 64:
        raise ValueError("render-size must be at least 64")
    if not np.isfinite(args.side_azimuth):
        raise ValueError("side-azimuth must be a finite angle")
    gt_camera_distance = (
        args.camera_distance if args.gt_camera_distance is None else args.gt_camera_distance
    )
    prediction_camera_distance = (
        args.camera_distance
        if args.prediction_camera_distance is None
        else args.prediction_camera_distance
    )
    for option, value in (
        ("camera-distance", args.camera_distance),
        ("gt-camera-distance", gt_camera_distance),
        ("prediction-camera-distance", prediction_camera_distance),
    ):
        if value <= 0:
            raise ValueError(f"{option} must be positive")
    base = DEFAULT_BASE
    roots = args.prediction_root or [
        base / "predictions" / args.sample,
        base / "predictions_sam3d_first_frame_auto_no_room" / args.sample,
    ]
    gt_root = args.gt_root or (base / "humoto_gt" / args.sample)
    metadata_path = args.metadata or (
        base / "humoto_input" / args.sample / "humoto_metadata.json"
    )
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"HUMOTO metadata not found at {metadata_path}; pass --metadata explicitly."
        )
    part_colors = load_part_colors(metadata_path)
    if args.model != "all" and args.model not in DEFAULT_MODELS:
        raise ValueError(
            f"Unknown model {args.model!r}; choose 'all' or one of {', '.join(DEFAULT_MODELS)}"
        )
    models = list(DEFAULT_MODELS) if args.model == "all" else [args.model]
    gt_indices = available_indices(gt_root, r"frame_(\d+)\.glb")
    selected: list[tuple[Path, str, set[int]]] = []
    for root in roots:
        for pretty_name in models:
            model = root / model_dir_name(pretty_name, root)
            indices = available_indices(
                model / "dynamic", r"dynamic_scene_frame_(\d+)\.glb"
            )
            selected.append((root, pretty_name, indices))

    render_selected = [item for item in selected if item[2]]
    common_indices = set(gt_indices)
    for _, _, indices in render_selected:
        common_indices.intersection_update(indices)

    if args.list_frames:
        print(f"GT: {summarize_indices(gt_indices)}")
        for root, pretty_name, indices in selected:
            model_name = model_dir_name(pretty_name, root)
            state = summarize_indices(indices) if indices else "no dynamic scene frames; skipped"
            print(f"{root.name}/{model_name}: {state}")
        print(f"Common available frame indices: {summarize_indices(common_indices)}")
        return
    if not render_selected:
        raise ValueError("No selected model/root combination contains dynamic scene frames.")
    if args.frame not in common_indices:
        raise ValueError(
            f"Frame {args.frame} is unavailable for the selected inputs. "
            f"Common available indices: {summarize_indices(common_indices)}"
        )

    gt_path = gt_root / f"frame_{args.frame:04d}.glb"
    anchor_frame = min(common_indices)
    gt_anchor = load_scene(gt_root / f"frame_{anchor_frame:04d}.glb")
    gt_center = np.asarray(gt_anchor.bounds, dtype=np.float64).mean(axis=0)
    del gt_anchor
    jobs: list[tuple[Path, Path, Path, Path, np.ndarray, str]] = []
    for root, pretty_name, _ in render_selected:
        model = root / model_dir_name(pretty_name, root)
        pred_path = model / "dynamic" / f"dynamic_scene_frame_{args.frame:03d}.glb"
        pred_center = np.zeros(3, dtype=np.float64)
        source_name = "sam3d_assisted" if "predictions_sam3d" in str(root) else "native"
        output_dir = args.output_root / args.sample / source_name
        gt_output_dir = args.output_root / args.sample
        jobs.append((pred_path, gt_path, output_dir, gt_output_dir, pred_center, model.name))

    print(
        f"Rendering frame {args.frame} for {len(jobs)} model/root combination(s) "
        f"at {args.render_size}px with a fixed cube-centered camera; "
        f"GT distance={gt_camera_distance:g}, prediction distance={prediction_camera_distance:g}; "
        f"side azimuth={args.side_azimuth:g}; "
        f"common available indices: {summarize_indices(common_indices)}.",
        flush=True,
    )
    for root, pretty_name, indices in selected:
        if not indices:
            print(
                f"Skipping {root.name}/{model_dir_name(pretty_name, root)}: "
                "no dynamic scene frames.",
                flush=True,
            )
    output_dirs: set[Path] = set()
    for index, (pred_path, gt_path, output_dir, gt_output_dir, pred_center, prediction_name) in enumerate(jobs, start=1):
        render_comparison(
            pred_path,
            gt_path,
            output_dir,
            gt_output_dir,
            args.frame,
            args.render_size,
            args.wire_count,
            args.wire_radius,
            pred_center,
            gt_center,
            gt_camera_distance,
            prediction_camera_distance,
            args.side_azimuth,
            part_colors,
            prediction_name,
            save_gt=(index == 1),
        )
        output_dirs.add(output_dir)
        print(f"[{index}/{len(jobs)}] complete: {output_dir}", flush=True)

    # Remove obsolete side-by-side images produced by earlier script versions.
    removed = 0
    for output_dir in output_dirs:
        for old_image in output_dir.glob("gt_vs_prediction_triposg_extent_*.png"):
            old_image.unlink()
            removed += 1
    print(f"Removed {removed} obsolete side-by-side image(s).", flush=True)


if __name__ == "__main__":
    main()
