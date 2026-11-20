#!/usr/bin/env python3
"""Evaluate SAM3D predictions against GT meshes in deterministic camera space.

This avoids world-frame ambiguity by comparing meshes after both are expressed
in SAM/PyTorch3D camera coordinates:

* GT: 3D-FRONT/render world mesh -> Blender/OpenGL camera via inv(camera_to_world)
      -> SAM camera via diag([-1, 1, -1]).
* SAM: raw predicted GLB -> SAM camera using the SAM prediction transform, with
       optional metric scale from the pointmap/depth calibration.

No brute-force basis search is performed by this script.  The GT world basis is
an explicit option so assumptions are visible in the output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# SAM layout_post_optimization_utils.get_mesh(): (x, y, z) -> (x, -z, y).
GLB_TO_SAM_LOCAL = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
# SAM/PyTorch3D camera (x left, y up, z forward) <-> Blender/OpenGL camera
# (x right, y up, z backward). The matrix is its own inverse.
SAM_TO_BLENDER_CAMERA = np.diag([-1.0, 1.0, -1.0])
BLENDER_TO_SAM_CAMERA = SAM_TO_BLENDER_CAMERA
# Explicit hypothesis only, not searched here.
FRONT_TO_RENDER_WORLD = np.array(
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample", action="append")
    p.add_argument("--variant", default="external_raw")
    p.add_argument("--seed", default="seed_42")
    p.add_argument(
        "--gt-world-basis",
        choices=("raw", "front_to_render"),
        default="raw",
        help="Explicit GT world basis assumption before applying inv(camera_to_world). No search is performed.",
    )
    p.add_argument("--num-samples", type=int, default=10000)
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--render-size", type=int, default=384)
    p.add_argument("--render-views", type=int, default=12)
    return p.parse_args()


def matrix4(linear: np.ndarray, translation: np.ndarray | None = None) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = np.asarray(linear, dtype=np.float64)
    if translation is not None:
        out[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return out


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


def load_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(f"Could not read GT depth: {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float64)


def infer_depth_path(image_path: Path) -> Path:
    suffix = image_path.stem.split("_")[-1]
    return image_path.with_name(f"depth_{suffix}.exr")


def resize_nearest(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)


def estimate_metric_scale(gt_depth: np.ndarray, pointmap: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if pointmap.shape[:2] != gt_depth.shape:
        pointmap = resize_nearest(pointmap, gt_depth.shape)
    if mask.shape != gt_depth.shape:
        mask = resize_nearest(mask.astype(np.uint8), gt_depth.shape).astype(bool)
    pred_z = pointmap[..., 2].astype(np.float64)
    valid = mask & np.isfinite(gt_depth) & np.isfinite(pred_z) & (gt_depth > 0.0) & (pred_z > 0.0)
    if not valid.any():
        raise ValueError("No valid masked GT/predicted depth correspondences")
    ratios = gt_depth[valid] / pred_z[valid]
    alpha = float(np.median(ratios))
    return {
        "valid_pixels": int(valid.sum()),
        "alpha_median_pixel_ratio": alpha,
        "ratio_p05_p50_p95": [float(x) for x in np.quantile(ratios, [0.05, 0.5, 0.95])],
        "gt_depth_median": float(np.median(gt_depth[valid])),
        "predicted_z_median": float(np.median(pred_z[valid])),
    }


def deterministic_points(mesh: trimesh.Trimesh, max_points: int) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) <= max_points:
        return vertices
    order = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
    return vertices[order[np.linspace(0, len(order) - 1, max_points, dtype=np.int64)]]


def chamfer_fscore(pred: np.ndarray, gt: np.ndarray, threshold: float) -> tuple[float, float]:
    from scipy.spatial import cKDTree

    if len(pred) == 0 or len(gt) == 0:
        return float("nan"), float("nan")
    pred_to_gt = cKDTree(gt).query(pred, k=1)[0]
    gt_to_pred = cKDTree(pred).query(gt, k=1)[0]
    chamfer = float(np.mean(pred_to_gt**2) + np.mean(gt_to_pred**2))
    precision = float(np.mean(pred_to_gt < threshold))
    recall = float(np.mean(gt_to_pred < threshold))
    fscore = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return chamfer, fscore


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    inter = np.maximum(hi - lo, 0.0)
    inter_vol = float(np.prod(inter))
    a_vol = float(np.prod(np.maximum(a[1] - a[0], 0.0)))
    b_vol = float(np.prod(np.maximum(b[1] - b[0], 0.0)))
    union = a_vol + b_vol - inter_vol
    return inter_vol / union if union > 0 else 0.0


def transform_gt_to_sam_camera(gt_mesh: trimesh.Trimesh, gt_meta: dict[str, Any], basis: str) -> tuple[trimesh.Trimesh, np.ndarray]:
    c2w = np.asarray(gt_meta["camera_to_world"], dtype=np.float64)
    # camera_to_world maps Blender/OpenGL camera coordinates into render world;
    # for world vertices we must use its inverse.
    world_to_blender_camera = np.linalg.inv(c2w)
    pre_basis = matrix4(FRONT_TO_RENDER_WORLD) if basis == "front_to_render" else np.eye(4, dtype=np.float64)
    blender_camera_to_sam = matrix4(BLENDER_TO_SAM_CAMERA)
    transform = blender_camera_to_sam @ world_to_blender_camera @ pre_basis
    out = gt_mesh.copy()
    out.apply_transform(transform)
    return out, transform


def transform_sam_to_sam_camera(prediction: dict[str, Any], metric_scale: float) -> tuple[trimesh.Trimesh, np.ndarray]:
    mesh = scene_mesh(Path(prediction["mesh"]))
    rotation = quaternion_wxyz_to_matrix(np.asarray(prediction["rotation_wxyz"], dtype=np.float64))
    translation = np.asarray(prediction["translation"], dtype=np.float64).reshape(3)
    scale = np.asarray(prediction["scale"], dtype=np.float64).reshape(3)
    # PyTorch3D Transform3d row-vector equivalent converted to trimesh column-vector matrix.
    transform = matrix4(rotation.T @ np.diag(metric_scale * scale) @ GLB_TO_SAM_LOCAL, metric_scale * translation)
    out = mesh.copy()
    out.apply_transform(transform)
    return out, transform


def project_sam_camera(points: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = points[:, 2]
    uv = np.empty((len(points), 2), dtype=np.float64)
    uv[:, 0] = k[0, 2] - k[0, 0] * points[:, 0] / z
    uv[:, 1] = k[1, 2] - k[1, 1] * points[:, 1] / z
    return uv, z


def intrinsic(angle_x: float, width: int, height: int) -> np.ndarray:
    fx = 0.5 * width / math.tan(0.5 * angle_x)
    return np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]])


def rasterize_sam(vertices: np.ndarray, faces: np.ndarray, k: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    uv, depth = project_sam_camera(vertices, k)
    h, w = shape
    output = np.zeros((h, w), dtype=np.uint8)
    for face in faces:
        if not np.all(np.isfinite(uv[face])) or np.any(depth[face] <= 1e-6):
            continue
        poly = np.rint(uv[face]).astype(np.int32)
        if poly[:, 0].max() < 0 or poly[:, 0].min() >= w or poly[:, 1].max() < 0 or poly[:, 1].min() >= h:
            continue
        cv2.fillConvexPoly(output, poly, 1)
    return output.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def save_overlay(image: np.ndarray, gt_mask: np.ndarray, gt_proj: np.ndarray, sam_proj: np.ndarray, path: Path) -> None:
    out = image.astype(np.float32)
    out[gt_mask] = 0.55 * out[gt_mask] + 0.45 * np.array([0, 255, 0], dtype=np.float32)
    out[gt_proj] = 0.55 * out[gt_proj] + 0.45 * np.array([255, 200, 0], dtype=np.float32)
    out[sam_proj] = 0.55 * out[sam_proj] + 0.45 * np.array([255, 0, 0], dtype=np.float32)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)


def color_mesh(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
    out = mesh.copy()
    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=np.tile(np.asarray(rgba, dtype=np.uint8), (len(out.vertices), 1)))
    return out


def render_overlay_gif(gt_mesh: trimesh.Trimesh, sam_mesh: trimesh.Trimesh, out_path: Path, render_size: int, render_views: int) -> None:
    from src.utils.render_utils import export_renderings, render_views_around_mesh

    scene = trimesh.Scene()
    scene.add_geometry(color_mesh(gt_mesh, (40, 200, 80, 170)), geom_name="gt_camera")
    scene.add_geometry(color_mesh(sam_mesh, (230, 60, 50, 170)), geom_name="sam_camera")
    frames = render_views_around_mesh(
        scene,
        num_views=render_views,
        image_size=(render_size, render_size),
        light_intensity=5.0,
        bg_color=(255, 255, 255, 255),
        return_type="pil",
    )
    labeled = []
    for frame in frames:
        image = frame.convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, image.width, 24], fill=(255, 255, 255))
        draw.text((8, 6), "Camera-space overlay: GT green, SAM3D red", fill=(0, 0, 0))
        labeled.append(image)
    export_renderings(labeled, str(out_path), fps=12)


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


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    wanted = set(args.sample or [])
    samples = {s["id"]: s for s in manifest["samples"] if not wanted or s["id"] in wanted}
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for prediction_path in sorted(args.predictions.glob("*/*/*/prediction.json")):
        prediction = json.loads(prediction_path.read_text())
        sample_id = prediction["sample_id"]
        if sample_id not in samples:
            continue
        if prediction.get("variant") != args.variant or prediction_path.parent.name != args.seed:
            continue
        sample = samples[sample_id]
        gt_meta = sample["gt"]
        image_path = Path(sample["image"])
        local_rgba = REPO_ROOT / "assets/sam3d_teacher_audit_3dfront/samples" / sample_id / "gt_image_rgba.png"
        image = np.asarray(Image.open(local_rgba if local_rgba.exists() else image_path).convert("RGB"))
        gt_mask = np.asarray(Image.open(sample["mask"]).convert("L")) > 127
        h, w = gt_mask.shape
        k = intrinsic(float(gt_meta["camera_angle_x"]), w, h)
        depth = load_depth(infer_depth_path(image_path))
        pointmap = np.load(prediction["pointmap"])
        calibration = estimate_metric_scale(depth, pointmap, gt_mask)
        alpha = calibration["alpha_median_pixel_ratio"]

        gt_mesh = scene_mesh(Path(gt_meta["world_mesh"]))
        gt_camera, gt_camera_transform = transform_gt_to_sam_camera(gt_mesh, gt_meta, args.gt_world_basis)
        sam_camera, sam_camera_transform = transform_sam_to_sam_camera(prediction, alpha)

        pred_pts = deterministic_points(sam_camera, args.num_samples)
        gt_pts = deterministic_points(gt_camera, args.num_samples)
        raw_chamfer, raw_fscore = chamfer_fscore(pred_pts, gt_pts, args.threshold)
        gt_bounds = np.asarray(gt_camera.bounds, dtype=np.float64)
        sam_bounds = np.asarray(sam_camera.bounds, dtype=np.float64)
        center_delta = sam_bounds.mean(axis=0) - gt_bounds.mean(axis=0)
        row = {
            "sample_id": sample_id,
            "variant": prediction.get("variant"),
            "seed": prediction_path.parent.name,
            "gt_world_basis": args.gt_world_basis,
            "metric_scale_alpha": alpha,
            "raw_camera_chamfer": raw_chamfer,
            "raw_camera_f_score": raw_fscore,
            "raw_camera_bbox_iou": bbox_iou(sam_bounds, gt_bounds),
            "raw_camera_center_error": float(np.linalg.norm(center_delta)),
            "raw_camera_center_dx_sam": float(center_delta[0]),
            "raw_camera_center_dy_sam": float(center_delta[1]),
            "raw_camera_center_dz_sam": float(center_delta[2]),
            "gt_center_sam_x": float(gt_bounds.mean(axis=0)[0]),
            "gt_center_sam_y": float(gt_bounds.mean(axis=0)[1]),
            "gt_center_sam_z": float(gt_bounds.mean(axis=0)[2]),
            "sam_center_sam_x": float(sam_bounds.mean(axis=0)[0]),
            "sam_center_sam_y": float(sam_bounds.mean(axis=0)[1]),
            "sam_center_sam_z": float(sam_bounds.mean(axis=0)[2]),
        }
        rows.append(row)

        out_dir = args.output_dir / sample_id / args.variant / args.seed / args.gt_world_basis
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_out = out_dir / "gt_sam_camera.glb"
        sam_out = out_dir / "sam_metric_sam_camera.glb"
        overlay_png = out_dir / "camera_projection_overlay.png"
        overlay_gif = out_dir / "camera_overlay_orbit.gif"
        gt_camera.export(gt_out)
        sam_camera.export(sam_out)
        gt_proj = rasterize_sam(gt_camera.vertices, gt_camera.faces, k, (h, w))
        sam_proj = rasterize_sam(sam_camera.vertices, sam_camera.faces, k, (h, w))
        save_overlay(image, gt_mask, gt_proj, sam_proj, overlay_png)
        render_overlay_gif(gt_camera, sam_camera, overlay_gif, args.render_size, args.render_views)

        record = dict(row)
        record.update(
            {
                "gt_camera_projection_iou_with_mask": mask_iou(gt_mask, gt_proj),
                "sam_camera_projection_iou_with_mask": mask_iou(gt_mask, sam_proj),
                "gt_world_to_sam_camera": gt_camera_transform.tolist(),
                "sam_glb_to_metric_sam_camera": sam_camera_transform.tolist(),
                "outputs": {
                    "gt_sam_camera_mesh": str(gt_out.resolve()),
                    "sam_metric_sam_camera_mesh": str(sam_out.resolve()),
                    "camera_projection_overlay": str(overlay_png.resolve()),
                    "camera_overlay_orbit": str(overlay_gif.resolve()),
                },
                "notes": {
                    "world_to_camera_direction": "GT vertices use inv(camera_to_world), because camera_to_world maps camera coordinates to render world.",
                    "gt_world_basis": "raw means use gt_world_mesh as exported from 3D-FRONT scene; front_to_render is an explicit hypothesis, not a fitted transform.",
                    "sam_camera_convention": "SAM/PyTorch3D camera is x-left, y-up, z-forward.",
                },
            }
        )
        (out_dir / "camera_space_metrics.json").write_text(json.dumps(record, indent=2) + "\n")
        summary.append(record)

    write_csv(args.output_dir / "camera_space_metrics.csv", rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {args.output_dir / 'camera_space_metrics.csv'}")
    print(f"Wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
