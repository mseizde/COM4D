#!/usr/bin/env python3
"""Collect separate GT/prediction views for selected HUMOTO samples and frames."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pyrender
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.visualization.render_humoto_gt_extent_comparisons import (  # noqa: E402
    DEFAULT_BASE,
    DEFAULT_MODELS,
    cube_wireframe,
    available_indices,
    load_part_colors,
    load_scene,
    model_dir_name,
    recolor_gt,
    summarize_indices,
)
from src.utils.render_utils import (  # noqa: E402
    create_camera_pose_on_sphere,
    get_offscreen_renderer,
    render,
)


SAMPLES = (
    "drying_head_and_soaking_imaginary_towel_in_wash_tub-436",
    "grasp_and_transfer_woven_basket_from_ground_to_top_shelf_while_stretch-482",
    "move_flower_from_basket_90_to_vase-399",
    "putting_mug_on_side_table_reading_notebook_under_floor_lamp_on_low_chair-080",
    "using_lint_roller_to_prepare_cloth-636",
)
ROOTS = {
    "native": DEFAULT_BASE / "predictions",
    "sam3d_assisted": DEFAULT_BASE / "predictions_sam3d_first_frame_auto_no_room",
}
OUTPUT_ROOT = Path("/data/mseizde/com4d/outputs/thesis_eval/qualitative_eval/sam3d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="append", default=None,
                        help="Sample name; repeat to select multiple. Defaults to the five requested samples.")
    parser.add_argument("--frame", action="append", type=int, default=None,
                        help="Stored zero-based frame index; repeat. Defaults to 0, 1, 32, 63 (64th frame).")
    parser.add_argument("--model", default="all",
                        help="Model variant to include, or 'all'.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--wire-count", type=int, default=8)
    parser.add_argument("--wire-radius", type=float, default=0.0065)
    parser.add_argument("--gt-camera-distance", type=float, default=5.0)
    parser.add_argument("--prediction-camera-distance", type=float, default=3.0)
    parser.add_argument("--side-azimuth", type=float, default=-90.0)
    return parser.parse_args()


def renderer_scene(
    mesh_scene: trimesh.Scene,
    *,
    prediction: bool,
    wire_count: int,
    wire_radius: float,
) -> pyrender.Scene:
    scene = pyrender.Scene.from_trimesh_scene(mesh_scene)
    scene.bg_color = np.array([1.0, 1.0, 1.0, 1.0])
    if prediction:
        wire = cube_wireframe(wire_count, wire_radius, center=np.zeros(3, dtype=np.float64))
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.02, 0.26, 1.0, 1.0],
            emissiveFactor=[0.02, 0.08, 0.30],
            metallicFactor=0.0,
            roughnessFactor=0.75,
            alphaMode="OPAQUE",
            doubleSided=True,
        )
        scene.add(
            pyrender.Mesh.from_trimesh(wire, material=material, smooth=True),
            name="triposg_normalized_cube_wireframe",
        )
    return scene


def render_views(
    scene: pyrender.Scene,
    output_dir: Path,
    prefix: str,
    frame: int,
    distance: float,
    side_azimuth: float,
    camera: pyrender.Camera,
    light: pyrender.Light,
    renderer: pyrender.OffscreenRenderer,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for azimuth, view in ((0.0, "front"), (side_azimuth, "side")):
        pose = create_camera_pose_on_sphere(azimuth=azimuth, elevation=0.0, radius=distance)
        image, _ = render(scene, renderer, camera, pose, light, return_type="pil")
        image.convert("RGB").save(output_dir / f"{prefix}_{view}_frame{frame}.png")
        del image


def main() -> None:
    args = parse_args()
    samples = args.sample or list(SAMPLES)
    frames = args.frame or [0, 1, 32, 63]
    models = list(DEFAULT_MODELS) if args.model == "all" else [args.model]
    if any(model not in DEFAULT_MODELS for model in models):
        raise ValueError(f"Models must be 'all' or one of: {', '.join(DEFAULT_MODELS)}")
    if min(args.render_size, args.wire_count) <= 0:
        raise ValueError("render-size and wire-count must be positive")
    if min(args.gt_camera_distance, args.prediction_camera_distance) <= 0:
        raise ValueError("Camera distances must be positive")
    for sample in samples:
        sample_dir = args.output_root / sample
        gt_root = DEFAULT_BASE / "humoto_gt" / sample
        metadata_path = DEFAULT_BASE / "humoto_input" / sample / "humoto_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        part_colors = load_part_colors(metadata_path)
        gt_indices = available_indices(gt_root, r"frame_(\d+)\.glb")

        selected: list[tuple[str, str, Path, set[int]]] = []
        for source, root in ROOTS.items():
            for model in models:
                actual_model = model_dir_name(model, root / sample)
                prediction_dir = root / sample / actual_model
                indices = available_indices(
                    prediction_dir / "dynamic", r"dynamic_scene_frame_(\d+)\.glb"
                )
                if indices:
                    selected.append((source, model, prediction_dir, indices))
                else:
                    print(f"Skipping {sample}/{source}/{actual_model}: no dynamic frames.", flush=True)

        common = set(gt_indices)
        for _, _, _, indices in selected:
            common.intersection_update(indices)
        unavailable = [frame for frame in frames if frame not in common]
        if unavailable:
            raise ValueError(
                f"{sample}: requested frame indices {unavailable} are unavailable; "
                f"common indices are {summarize_indices(common)}"
            )
        if not selected:
            raise ValueError(f"{sample}: no prediction outputs found")

        # Keep a fixed GT center based on frame 0; predictions remain in normalized coordinates.
        gt_anchor = load_scene(gt_root / "frame_0000.glb")
        gt_center = np.asarray(gt_anchor.bounds, dtype=np.float64).mean(axis=0)
        del gt_anchor
        print(
            f"{sample}: frames={frames}, common={summarize_indices(common)}, "
            f"prediction combinations={len(selected)}",
            flush=True,
        )

        sample_dir.mkdir(parents=True, exist_ok=True)
        camera = pyrender.PerspectiveCamera(
            yfov=np.deg2rad(55.0), aspectRatio=1.0, znear=0.1, zfar=100.0
        )
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)
        renderer = get_offscreen_renderer(args.render_size, args.render_size)
        for frame in frames:
            gt_path = gt_root / f"frame_{frame:04d}.glb"
            gt_scene = recolor_gt(load_scene(gt_path), part_colors)
            gt_scene.apply_translation(-gt_center)
            gt_render_scene = renderer_scene(
                gt_scene, prediction=False,
                wire_count=args.wire_count,
                wire_radius=args.wire_radius,
            )
            render_views(
                gt_render_scene, sample_dir, "GT", frame,
                args.gt_camera_distance, args.side_azimuth,
                camera, light, renderer,
            )
            del gt_scene, gt_render_scene
            gc.collect()

            for source, model, prediction_dir, _ in selected:
                prediction_path = prediction_dir / "dynamic" / f"dynamic_scene_frame_{frame:03d}.glb"
                prediction = load_scene(prediction_path)
                pred_render_scene = renderer_scene(
                    prediction, prediction=True,
                    wire_count=args.wire_count,
                    wire_radius=args.wire_radius,
                )
                out_dir = sample_dir / source / model
                render_views(
                    pred_render_scene, out_dir, "pred", frame,
                    args.prediction_camera_distance, args.side_azimuth,
                    camera, light, renderer,
                )
                del prediction, pred_render_scene
                gc.collect()
            print(f"  frame {frame} complete", flush=True)
        manifest = {
            "sample": sample,
            "requested_frame_labels": [0, 1, 32, 64],
            "stored_frame_indices": frames,
            "frame_64_mapping": "stored frame index 63 (64th frame)",
            "one_gt_render_per_frame_and_view": True,
            "sources": list(ROOTS),
            "models": models,
            "gt_camera_distance": args.gt_camera_distance,
            "prediction_camera_distance": args.prediction_camera_distance,
            "side_azimuth_degrees": args.side_azimuth,
            "wire_count": args.wire_count,
        }
        (sample_dir / "bundle_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
