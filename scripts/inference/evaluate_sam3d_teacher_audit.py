#!/usr/bin/env python3
"""Evaluate SAM 3D object poses against prepared 3D-FRONT audit samples.

The SAM GLB is z-up, while its predicted pose acts on a y-up local frame.
This script applies SAM's own fixed GLB-to-local rotation before the predicted
local-to-PyTorch3D-camera pose.  It also estimates a metric scale from masked
GT depth and exports the prediction in the 3D-FRONT render/world frame.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import trimesh
from PIL import Image


# SAM layout_post_optimization_utils.get_mesh(): (x, y, z) -> (x, -z, y).
GLB_TO_SAM_LOCAL = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
# PyTorch3D camera (x left, y up, z forward) -> Blender camera
# (x right, y up, z backward; the camera looks along -z).
SAM_CAMERA_TO_BLENDER_CAMERA = np.diag([-1.0, 1.0, -1.0])
# 3D-FRONT scene GLBs and the render metadata do not use the same basis for
# this audit export.  This proper rotation maps original 3D-FRONT mesh
# coordinates into the Blender/OpenGL render world used by camera_to_world.
FRONT_TO_RENDER_WORLD = np.array(
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample", action="append", help="Only evaluate this sample ID.")
    return p.parse_args()


def quaternion_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix4(linear: np.ndarray, translation: np.ndarray | None = None) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = linear
    if translation is not None:
        out[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return out


def load_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(f"Could not read GT depth: {path}")
    if depth.ndim == 3:
        # The 3D-FRONT files repeat depth in all three channels.
        depth = depth[..., 0]
    return depth.astype(np.float64)


def infer_depth_path(image_path: Path) -> Path:
    suffix = image_path.stem.split("_")[-1]
    return image_path.with_name(f"depth_{suffix}.exr")


def intrinsic(angle_x: float, width: int, height: int) -> np.ndarray:
    fx = 0.5 * width / math.tan(0.5 * angle_x)
    # These audit renders are square-pixel, square-resolution renders.
    fy = fx
    return np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]])


def resize_nearest(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)


def estimate_metric_scale(gt_depth: np.ndarray, pointmap: np.ndarray, mask: np.ndarray) -> dict:
    if pointmap.shape[:2] != gt_depth.shape:
        pointmap = resize_nearest(pointmap, gt_depth.shape)
    if mask.shape != gt_depth.shape:
        mask = resize_nearest(mask.astype(np.uint8), gt_depth.shape).astype(bool)
    pred_z = pointmap[..., 2].astype(np.float64)
    valid = (
        mask
        & np.isfinite(gt_depth)
        & np.isfinite(pred_z)
        & (gt_depth > 0.0)
        & (gt_depth < 1.0e4)
        & (pred_z > 0.0)
    )
    if not valid.any():
        raise ValueError("No valid masked GT/predicted depth correspondences")
    gt = gt_depth[valid]
    pred = pred_z[valid]
    ratios = gt / pred
    alpha = float(np.median(ratios))
    affine_a, affine_b = np.linalg.lstsq(
        np.stack([pred, np.ones_like(pred)], axis=1), gt, rcond=None
    )[0]
    scaled_residual = alpha * pred - gt
    return {
        "valid_pixels": int(valid.sum()),
        "alpha_median_pixel_ratio": alpha,
        "alpha_ratio_of_medians": float(np.median(gt) / np.median(pred)),
        "ratio_p05_p50_p95": [float(x) for x in np.quantile(ratios, [0.05, 0.5, 0.95])],
        "gt_depth_median": float(np.median(gt)),
        "predicted_z_median": float(np.median(pred)),
        "scaled_depth_mae": float(np.mean(np.abs(scaled_residual))),
        "scaled_depth_rmse": float(np.sqrt(np.mean(scaled_residual**2))),
        "affine_scale": float(affine_a),
        "affine_shift": float(affine_b),
        "note": "Metric pose uses the scalar alpha, not the affine fit; a nonzero affine shift cannot be represented by one rigid similarity transform.",
    }


def scene_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene")
    meshes = []
    for node in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node]
        mesh = loaded.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError(f"No mesh geometry in {path}")
    return trimesh.util.concatenate(meshes)


def project_sam_camera(points: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = points[:, 2]
    uv = np.empty((len(points), 2), dtype=np.float64)
    uv[:, 0] = k[0, 2] - k[0, 0] * points[:, 0] / z
    uv[:, 1] = k[1, 2] - k[1, 1] * points[:, 1] / z
    return uv, z


def project_blender_camera(points: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    depth = -points[:, 2]
    uv = np.empty((len(points), 2), dtype=np.float64)
    uv[:, 0] = k[0, 2] + k[0, 0] * points[:, 0] / depth
    uv[:, 1] = k[1, 2] - k[1, 1] * points[:, 1] / depth
    return uv, depth


def rasterize_silhouette(
    vertices: np.ndarray, faces: np.ndarray, k: np.ndarray, shape: tuple[int, int], convention: str
) -> np.ndarray:
    uv, depth = (
        project_sam_camera(vertices, k)
        if convention == "sam"
        else project_blender_camera(vertices, k)
    )
    h, w = shape
    output = np.zeros((h, w), dtype=np.uint8)
    for face in faces:
        if not np.all(np.isfinite(uv[face])) or np.any(depth[face] <= 1.0e-6):
            continue
        polygon = np.rint(uv[face]).astype(np.int32)
        if polygon[:, 0].max() < 0 or polygon[:, 0].min() >= w:
            continue
        if polygon[:, 1].max() < 0 or polygon[:, 1].min() >= h:
            continue
        cv2.fillConvexPoly(output, polygon, 1)
    return output.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def save_overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray, path: Path) -> None:
    out = image.astype(np.float32)
    green = np.array([0.0, 255.0, 0.0], dtype=np.float32)
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    out[gt] = 0.55 * out[gt] + 0.45 * green
    out[pred] = 0.55 * out[pred] + 0.45 * red
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    wanted = set(args.sample or [])
    samples = {s["id"]: s for s in manifest["samples"] if not wanted or s["id"] in wanted}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for prediction_path in sorted(args.predictions.glob("*/*/*/prediction.json")):
        prediction = json.loads(prediction_path.read_text())
        sample_id = prediction["sample_id"]
        if sample_id not in samples:
            continue
        sample = samples[sample_id]
        gt_meta = sample["gt"]
        image = np.asarray(Image.open(sample["image"]).convert("RGB"))
        gt_mask = np.asarray(Image.open(sample["mask"]).convert("L")) > 127
        h, w = gt_mask.shape
        k = intrinsic(float(gt_meta["camera_angle_x"]), w, h)
        gt_depth = load_depth(infer_depth_path(Path(sample["image"])))
        pointmap = np.load(prediction["pointmap"])
        calibration = estimate_metric_scale(gt_depth, pointmap, gt_mask)
        alpha = calibration["alpha_median_pixel_ratio"]

        mesh = scene_mesh(Path(prediction["mesh"]))
        rotation = quaternion_wxyz_to_matrix(np.asarray(prediction["rotation_wxyz"]))
        translation = np.asarray(prediction["translation"], dtype=np.float64).reshape(3)
        scale = np.asarray(prediction["scale"], dtype=np.float64).reshape(3)
        # PyTorch3D Transform3d applies row-vector points as p @ (S R) + t.
        # The equivalent column-vector matrix used by trimesh is R^T S.
        local_to_sam = matrix4(rotation.T @ np.diag(scale) @ GLB_TO_SAM_LOCAL, translation)
        sam_mesh = mesh.copy()
        sam_mesh.apply_transform(local_to_sam)
        pred_mask = rasterize_silhouette(sam_mesh.vertices, sam_mesh.faces, k, (h, w), "sam")

        # A global monocular scale multiplies both object size and camera-space translation.
        metric_local_to_sam = matrix4(
            rotation.T @ np.diag(alpha * scale) @ GLB_TO_SAM_LOCAL, alpha * translation
        )
        c2w = np.asarray(gt_meta["camera_to_world"], dtype=np.float64)
        sam_to_world = c2w @ matrix4(SAM_CAMERA_TO_BLENDER_CAMERA)
        local_to_world = sam_to_world @ metric_local_to_sam
        world_mesh = mesh.copy()
        world_mesh.apply_transform(local_to_world)

        out_dir = args.output_dir / sample_id / prediction["variant"] / prediction_path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = out_dir / "corrected_overlay.png"
        world_mesh_path = out_dir / "predicted_metric_world.glb"
        transform_path = out_dir / "transforms.json"
        save_overlay(image, gt_mask, pred_mask, overlay_path)
        world_mesh.export(world_mesh_path)

        # Independently test whether the prepared GT world mesh and camera share a frame.
        gt_world = scene_mesh(Path(gt_meta["world_mesh"]))
        gt_world.apply_transform(matrix4(FRONT_TO_RENDER_WORLD))
        world_to_camera = np.linalg.inv(c2w)
        gt_camera = gt_world.copy()
        gt_camera.apply_transform(world_to_camera)
        gt_world_projection = rasterize_silhouette(
            gt_camera.vertices, gt_camera.faces, k, (h, w), "blender"
        )
        gt_projection_path = out_dir / "gt_world_camera_overlay.png"
        save_overlay(image, gt_mask, gt_world_projection, gt_projection_path)

        record = {
            "sample_id": sample_id,
            "variant": prediction["variant"],
            "seed": prediction_path.parent.name,
            "metric_scale_calibration": calibration,
            "corrected_image_iou": mask_iou(gt_mask, pred_mask),
            "gt_world_mesh_camera_iou": mask_iou(gt_mask, gt_world_projection),
            "glb_to_sam_local": matrix4(GLB_TO_SAM_LOCAL).tolist(),
            "sam_camera_to_blender_camera": matrix4(SAM_CAMERA_TO_BLENDER_CAMERA).tolist(),
            "front_to_render_world": matrix4(FRONT_TO_RENDER_WORLD).tolist(),
            "raw_glb_to_sam_camera": local_to_sam.tolist(),
            "metric_glb_to_world": local_to_world.tolist(),
            "outputs": {
                "corrected_overlay": str(overlay_path.resolve()),
                "gt_world_camera_overlay": str(gt_projection_path.resolve()),
                "predicted_metric_world_mesh": str(world_mesh_path.resolve()),
            },
        }
        transform_path.write_text(json.dumps(record, indent=2) + "\n")
        summary.append(record)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Evaluated {len(summary)} predictions; wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
