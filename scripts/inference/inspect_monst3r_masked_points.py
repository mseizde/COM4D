#!/usr/bin/env python3
"""Inspect MonST3R depth/camera outputs under COM4D object masks.

The script backprojects MonST3R depth maps with the saved intrinsics and
camera-to-world trajectory, filters points by GT/SAM object masks, and writes
small point-cloud GLBs plus simple geometry-fit diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--monst3r-dir", type=Path, required=True)
    ap.add_argument("--masks-dir", type=Path, required=True)
    ap.add_argument("--static-masks-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--conf-min", type=float, default=0.0)
    ap.add_argument("--ignore-conf", action="store_true", help="Use masked positive-depth pixels without confidence filtering.")
    ap.add_argument("--mask-threshold", type=int, default=127)
    ap.add_argument("--max-points-per-frame", type=int, default=2500)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=13)
    return ap.parse_args()


def frame_index(path: Path) -> int:
    match = re.search(r"frame_(\d+)", path.name)
    if match is None:
        raise ValueError(f"Could not parse frame index from {path}")
    return int(match.group(1))


def object_index(path: Path) -> str:
    match = re.search(r"object_(\d+)", path.name)
    if match is None:
        raise ValueError(f"Could not parse object index from {path}")
    return match.group(1)


def load_tum_c2w(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None]
    poses = []
    for row in data:
        # TUM rows are timestamp tx ty tz qw qx qy qz.
        _, tx, ty, tz, qw, qx, qy, qz = row
        q = np.asarray([qw, qx, qy, qz], dtype=np.float64)
        q = q / max(np.linalg.norm(q), 1e-12)
        qw, qx, qy, qz = q
        rot = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = [tx, ty, tz]
        poses.append(mat)
    return np.stack(poses, axis=0)


def load_intrinsics(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None]
    return data.reshape(-1, 3, 3)


def resize_mask(mask_path: Path, shape: tuple[int, int], threshold: int) -> np.ndarray:
    mask = Image.open(mask_path).convert("L")
    if mask.size != (shape[1], shape[0]):
        mask = mask.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return np.asarray(mask, dtype=np.uint8) > threshold


def backproject(
    depth: np.ndarray,
    conf: np.ndarray | None,
    mask: np.ndarray,
    K: np.ndarray,
    c2w: np.ndarray,
    conf_min: float,
    ignore_conf: bool = False,
) -> np.ndarray:
    valid = mask & np.isfinite(depth) & (depth > 0)
    if conf is not None and not ignore_conf:
        valid &= np.isfinite(conf) & (conf >= conf_min)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32)
    z = depth[ys, xs].astype(np.float64)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    pts_cam = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    pts_world = (c2w[:3, :3] @ pts_cam.T).T + c2w[:3, 3]
    return pts_world.astype(np.float32)


def deterministic_sample(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = rng.choice(len(points), size=max_points, replace=False)
    return points[idx]


def pca_stats(points: np.ndarray) -> dict[str, float]:
    if len(points) < 3:
        return {"pca_std0": math.nan, "pca_std1": math.nan, "pca_std2": math.nan, "flatness": math.nan}
    centered = points - points.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(1, len(points) - 1)
    vals = np.linalg.eigvalsh(cov)[::-1]
    vals = np.maximum(vals, 0.0)
    std = np.sqrt(vals)
    return {
        "pca_std0": float(std[0]),
        "pca_std1": float(std[1]),
        "pca_std2": float(std[2]),
        "flatness": float(std[2] / max(std[0], 1e-12)),
    }


def sphere_stats(points: np.ndarray) -> dict[str, float]:
    if len(points) < 4:
        return {"sphere_radius": math.nan, "sphere_resid_median": math.nan, "sphere_resid_p95": math.nan}
    center = points.mean(axis=0)
    radii = np.linalg.norm(points - center[None], axis=1)
    radius = float(np.median(radii))
    resid = np.abs(radii - radius)
    return {
        "sphere_radius": radius,
        "sphere_resid_median": float(np.median(resid)),
        "sphere_resid_p95": float(np.percentile(resid, 95)),
    }


def plane_stats(points: np.ndarray) -> dict[str, float]:
    if len(points) < 3:
        return {"plane_resid_median": math.nan, "plane_resid_p95": math.nan, "plane_normal_x": math.nan, "plane_normal_y": math.nan, "plane_normal_z": math.nan}
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    resid = np.abs(centered @ normal)
    return {
        "plane_resid_median": float(np.median(resid)),
        "plane_resid_p95": float(np.percentile(resid, 95)),
        "plane_normal_x": float(normal[0]),
        "plane_normal_y": float(normal[1]),
        "plane_normal_z": float(normal[2]),
    }


def colored_point_cloud(points: np.ndarray, color: tuple[int, int, int]) -> trimesh.points.PointCloud:
    colors = np.tile(np.asarray([*color, 255], dtype=np.uint8), (len(points), 1))
    return trimesh.points.PointCloud(points, colors=colors)


def discover_object_masks(masks_dir: Path) -> dict[str, dict[int, Path]]:
    out: dict[str, dict[int, Path]] = defaultdict(dict)
    for path in sorted(masks_dir.glob("frame_*_object_*.png")):
        out[object_index(path)][frame_index(path)] = path
    return dict(out)


def discover_static_masks(static_masks_dir: Path | None) -> dict[str, dict[int, Path]]:
    if static_masks_dir is None or not static_masks_dir.is_dir():
        return {}
    return discover_object_masks(static_masks_dir)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = args.output_dir or (args.monst3r_dir / "masked_point_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    Ks = load_intrinsics(args.monst3r_dir / "pred_intrinsics.txt")
    c2ws = load_tum_c2w(args.monst3r_dir / "pred_traj.txt")
    depth_paths = sorted(args.monst3r_dir.glob("frame_*.npy"), key=frame_index)
    if args.max_frames is not None:
        depth_paths = depth_paths[: args.max_frames]
    object_masks = discover_object_masks(args.masks_dir)
    static_masks = discover_static_masks(args.static_masks_dir)

    frame_rows: list[dict[str, object]] = []
    object_points: dict[str, list[np.ndarray]] = defaultdict(list)
    static_points: dict[str, list[np.ndarray]] = defaultdict(list)

    for depth_path in depth_paths:
        frame = frame_index(depth_path)
        if frame >= len(Ks) or frame >= len(c2ws):
            continue
        depth = np.load(depth_path).astype(np.float32)
        conf_path = args.monst3r_dir / f"conf_{frame}.npy"
        conf = np.load(conf_path).astype(np.float32) if conf_path.is_file() else None

        for obj_id, by_frame in object_masks.items():
            mask_path = by_frame.get(frame)
            if mask_path is None:
                continue
            mask = resize_mask(mask_path, depth.shape, args.mask_threshold)
            pts = backproject(depth, conf, mask, Ks[frame], c2ws[frame], args.conf_min, args.ignore_conf)
            pts_sample = deterministic_sample(pts, args.max_points_per_frame, rng)
            if len(pts_sample):
                object_points[obj_id].append(pts_sample)
            row = {
                "kind": "object",
                "object_id": obj_id,
                "frame": frame,
                "num_points": int(len(pts)),
            }
            if len(pts):
                bounds = np.stack([pts.min(axis=0), pts.max(axis=0)], axis=0)
                row.update({
                    "bbox_x": float(bounds[1, 0] - bounds[0, 0]),
                    "bbox_y": float(bounds[1, 1] - bounds[0, 1]),
                    "bbox_z": float(bounds[1, 2] - bounds[0, 2]),
                })
                row.update(pca_stats(pts_sample))
                row.update(sphere_stats(pts_sample))
            frame_rows.append(row)

        for obj_id, by_frame in static_masks.items():
            mask_path = by_frame.get(frame)
            if mask_path is None:
                continue
            mask = resize_mask(mask_path, depth.shape, args.mask_threshold)
            pts = backproject(depth, conf, mask, Ks[frame], c2ws[frame], args.conf_min, args.ignore_conf)
            pts_sample = deterministic_sample(pts, args.max_points_per_frame, rng)
            if len(pts_sample):
                static_points[obj_id].append(pts_sample)
            row = {"kind": "static", "object_id": obj_id, "frame": frame, "num_points": int(len(pts))}
            if len(pts):
                row.update(plane_stats(pts_sample))
                row.update(pca_stats(pts_sample))
            frame_rows.append(row)

    summary_rows: list[dict[str, object]] = []
    scene = trimesh.Scene()
    palette = [
        (230, 80, 70), (80, 170, 240), (90, 200, 120), (240, 180, 70),
        (180, 120, 240), (70, 220, 220), (240, 110, 170), (160, 160, 160),
    ]
    for idx, (obj_id, chunks) in enumerate(sorted(object_points.items())):
        pts = np.concatenate(chunks, axis=0)
        pts = deterministic_sample(pts, args.max_points_per_frame * 8, rng)
        stats = {"kind": "object", "object_id": obj_id, "num_points_sampled": int(len(pts))}
        stats.update(pca_stats(pts))
        stats.update(sphere_stats(pts))
        summary_rows.append(stats)
        scene.add_geometry(colored_point_cloud(pts, palette[idx % len(palette)]), geom_name=f"object_{obj_id}")

    static_scene = trimesh.Scene()
    for idx, (obj_id, chunks) in enumerate(sorted(static_points.items())):
        pts = np.concatenate(chunks, axis=0)
        pts = deterministic_sample(pts, args.max_points_per_frame * 8, rng)
        stats = {"kind": "static", "object_id": obj_id, "num_points_sampled": int(len(pts))}
        stats.update(pca_stats(pts))
        stats.update(plane_stats(pts))
        summary_rows.append(stats)
        static_scene.add_geometry(colored_point_cloud(pts, palette[(idx + 4) % len(palette)]), geom_name=f"static_{obj_id}")

    if len(scene.geometry):
        scene.export(out_dir / "object_masked_points.glb")
    if len(static_scene.geometry):
        static_scene.export(out_dir / "static_masked_points.glb")
    write_csv(out_dir / "frame_metrics.csv", frame_rows)
    write_csv(out_dir / "summary_metrics.csv", summary_rows)
    with (out_dir / "summary_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2)
    print(f"Wrote diagnostics to {out_dir}")
    if summary_rows:
        for row in summary_rows:
            print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
