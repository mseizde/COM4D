#!/usr/bin/env python3
"""Run SAM 3D on 3D-FRONT holdout object masks and score with MIDI metrics.

This uses the rendered semantic maps as oracle instance masks and the matching
rendered depth for SAM's metric scale calibration. It does not encode/decode
meshes with the TripoSG VAE. Run in the ``sam3d-objects`` environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "inference"))
from run_sam3d_teacher_audit import tensor_json  # noqa: E402
from evaluate_sam3d_teacher_audit import (  # noqa: E402
    GLB_TO_SAM_LOCAL,
    SAM_CAMERA_TO_BLENDER_CAMERA,
    estimate_metric_scale,
    infer_depth_path,
    matrix4,
    quaternion_wxyz_to_matrix,
    scene_mesh,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=REPO / "dataset_json/3dfront_midi_test_holdout_no_train_overlap.json")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sam3d-repo", type=Path, default=Path("/data/mseizde/com4d/sam-3d-objects"))
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--views-per-room", type=int, default=1, help="0 runs every valid view in the manifest")
    p.add_argument("--max-rooms", type=int, default=0, help="Optional smoke-run limit; 0 means all rooms")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variant", choices=("internal_raw", "internal_layout"), default="internal_raw")
    p.add_argument("--force", action="store_true")
    p.add_argument("--metric-points", type=int, default=20480)
    p.add_argument("--fscore-threshold", type=float, default=0.1)
    p.add_argument("--voxel-iou-resolution", type=int, default=64)
    p.add_argument("--gpu-ids", default=None,
                   help="Comma-separated physical GPU IDs; starts one independent worker per GPU.")
    p.add_argument("--worker-shard", nargs=2, type=int, metavar=("INDEX", "COUNT"),
                   help=argparse.SUPPRESS)
    return p.parse_args()


def room_id(record: dict[str, Any]) -> str:
    return Path(str(record["file"])).stem


def select_records(records: list[dict[str, Any]], views_per_room: int) -> list[dict[str, Any]]:
    rooms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("valid", True):
            rooms[room_id(record)].append(record)
    selected = []
    for rid in sorted(rooms):
        views = sorted(rooms[rid], key=lambda r: (
            int(re.findall(r"(\d+)", Path(str(r.get("image_path", ""))).stem)[-1])
            if re.findall(r"(\d+)", Path(str(r.get("image_path", ""))).stem) else -1,
            str(r.get("image_path", "")),
        ))
        selected.extend(views if views_per_room <= 0 else views[:views_per_room])
    return selected


def load_gt_part_points(surface_path: str, points_per_part: int, seed: int) -> list[np.ndarray]:
    data = np.load(surface_path, allow_pickle=True).item()
    parts = data.get("parts") or []
    if not parts:
        raise ValueError(f"MIDI metrics need per-part GT surfaces in {surface_path}")
    rng = np.random.default_rng(seed)
    result = []
    for part in parts:
        arr = np.asarray(part["surface_points"] if isinstance(part, dict) else part)
        if arr.ndim != 2 or arr.shape[1] < 3:
            continue
        points = arr[:, :3].astype(np.float32, copy=False)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            continue
        if len(points) > points_per_part:
            points = points[rng.choice(len(points), points_per_part, replace=False)]
        elif len(points) < points_per_part:
            points = points[rng.choice(len(points), points_per_part, replace=True)]
        result.append(points)
    if not result:
        raise ValueError(f"No valid per-part GT samples found in {surface_path}")
    return result


def align_scene_icp(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    aligned = np.asarray(source, dtype=np.float64).copy()
    target = np.asarray(target, dtype=np.float64)
    tree = cKDTree(target)
    previous_error = math.inf
    for _ in range(50):
        distances, indices = tree.query(aligned, k=1, workers=-1)
        correspondences = target[indices]
        source_center, target_center = aligned.mean(axis=0), correspondences.mean(axis=0)
        u, _, vt = np.linalg.svd((aligned - source_center).T @ (correspondences - target_center), full_matrices=False)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1, :] *= -1
            rotation = vt.T @ u.T
        translation = target_center - rotation @ source_center
        aligned = aligned @ rotation.T + translation
        error = float(np.linalg.norm(aligned - correspondences, axis=1).mean())
        if abs(previous_error - error) < 1e-5:
            break
        previous_error = error
    return aligned.astype(np.float32, copy=False)


def metrics(pred: np.ndarray, gt: np.ndarray, threshold: float, squared_chamfer: bool = True) -> dict[str, float]:
    if len(pred) == 0 or len(gt) == 0:
        return {"chamfer_distance": math.nan, "fscore": math.nan, "precision": math.nan, "recall": math.nan}
    pred_to_gt = cKDTree(gt).query(pred, k=1, workers=-1)[0]
    gt_to_pred = cKDTree(pred).query(gt, k=1, workers=-1)[0]
    precision, recall = float(np.mean(pred_to_gt < threshold)), float(np.mean(gt_to_pred < threshold))
    denom = precision + recall
    if squared_chamfer:
        pred_to_gt, gt_to_pred = pred_to_gt**2, gt_to_pred**2
    return {"chamfer_distance": float(pred_to_gt.mean() + gt_to_pred.mean()),
            "fscore": float(0 if denom == 0 else 2 * precision * recall / denom),
            "precision": precision, "recall": recall}


def pairwise_part_iou(meshes: list[trimesh.Trimesh], num_grids: int = 64, scale: float = 2.0) -> float:
    if len(meshes) < 2:
        return math.nan
    pitch = scale / num_grids
    occupied = [set(map(tuple, np.round(m.voxelized(pitch=pitch).fill().points / pitch).astype(np.int64))) for m in meshes]
    ious = []
    for i, a in enumerate(occupied):
        for b in occupied[i + 1:]:
            union = a | b
            ious.append(len(a & b) / len(union) if union else 0.0)
    return float(np.mean(ious)) if ious else math.nan


def launch_gpu_workers(args: argparse.Namespace, gpu_ids: list[str]) -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs_dir = output / "worker_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cleaned = []
    i = 0
    argv = sys.argv[1:]
    while i < len(argv):
        if argv[i] in ("--gpu-ids", "--output-dir"):
            i += 2
            continue
        if argv[i] == "--worker-shard":
            i += 3
            continue
        cleaned.append(argv[i])
        i += 1
    processes = []
    log_handles = []
    for rank, gpu_id in enumerate(gpu_ids):
        worker_output = output / "workers" / f"gpu_{gpu_id}"
        worker_output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(Path(__file__).resolve()), *cleaned,
            "--output-dir", str(worker_output), "--worker-shard", str(rank), str(len(gpu_ids)),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_handle = (logs_dir / f"gpu_{gpu_id}.log").open("w")
        log_handles.append(log_handle)
        processes.append(subprocess.Popen(command, env=env, stdout=log_handle, stderr=subprocess.STDOUT))

    failures = []
    for gpu_id, process in zip(gpu_ids, processes):
        code = process.wait()
        if code != 0:
            failures.append((gpu_id, code))
    for handle in log_handles:
        handle.close()
    if failures:
        raise RuntimeError(f"SAM3D workers failed: {failures}. See logs in {logs_dir}")

    view_rows = []
    for gpu_id in gpu_ids:
        csv_path = output / "workers" / f"gpu_{gpu_id}" / "view_metrics.csv"
        with csv_path.open(newline="") as f:
            view_rows.extend(dict(row) for row in csv.DictReader(f))
    view_rows.sort(key=lambda row: (row["room_id"], row["image_path"]))
    fields = ["room_id", "image_path", "surface_path", "num_parts_pred", "chamfer_distance",
              "fscore", "precision", "recall", "pairwise_iou"]
    with (output / "view_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(view_rows)

    by_room: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in view_rows:
        by_room[row["room_id"]].append(row)
    metric_names = ("chamfer_distance", "fscore", "precision", "recall", "pairwise_iou")
    room_rows = []
    for rid, values in sorted(by_room.items()):
        means = {}
        for key in metric_names:
            numbers = [float(item[key]) for item in values if item.get(key, "") not in ("", "nan")]
            means[key] = float(np.mean(numbers)) if numbers else math.nan
        room_rows.append({"room_id": rid, "num_views": len(values), **means})
    with (output / "room_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["room_id", "num_views", *metric_names])
        writer.writeheader()
        writer.writerows(room_rows)

    aggregate = {}
    for key in metric_names:
        view_values = [float(row[key]) for row in view_rows if row.get(key, "") not in ("", "nan")]
        room_values = [float(row[key]) for row in room_rows if math.isfinite(float(row[key]))]
        aggregate[key] = {
            "mean_over_views": float(np.mean(view_values)) if view_values else math.nan,
            "mean_over_rooms": float(np.mean(room_values)) if room_values else math.nan,
        }
    summary = {
        "metric_protocol": "midi", "variant": args.variant, "seed": args.seed,
        "num_gpus": len(gpu_ids), "gpu_ids": gpu_ids,
        "num_views": len(view_rows), "num_rooms": len(room_rows), "aggregate_metrics": aggregate,
        "view_metrics": str(output / "view_metrics.csv"),
        "room_metrics": str(output / "room_metrics.csv"),
        "worker_logs": str(logs_dir),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def image_metadata(image_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = json.loads((image_path.parent / "meta.json").read_text())
    image_name = image_path.name
    camera = next((loc for loc in meta.get("locations", [])
                   if any(frame.get("name") == image_name for frame in loc.get("frames", []))), None)
    if camera is None or not camera.get("transform_matrix"):
        raise ValueError(f"No camera transform for {image_path}")
    return meta, camera


def object_samples(record: dict[str, Any], masks_root: Path) -> list[dict[str, Any]]:
    image_path = Path(record["image_path"])
    suffix = image_path.stem.split("_")[-1]
    semantic_path = image_path.with_name(f"semantic_{suffix}.png")
    if not semantic_path.is_file():
        raise FileNotFoundError(f"Missing semantic instance map: {semantic_path}")
    semantic = np.asarray(Image.open(semantic_path))
    if semantic.ndim == 3:
        semantic = semantic[..., 0]
    meta, camera = image_metadata(image_path)
    image = Image.open(image_path).convert("RGB")
    samples = []
    skipped_tiny = 0
    for label in sorted(int(v) for v in np.unique(semantic) if int(v) > 0):
        mask = semantic == label
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        # SAM3D validates max_index - min_index (without +1) as the bbox size,
        # so a mask must span at least 2 pixels on both axes (3 pixels wide/high).
        if xs.max() - xs.min() < 2 or ys.max() - ys.min() < 2:
            skipped_tiny += 1
            continue
        sample_id = f"{room_id(record)}_{image_path.stem}_obj{label:04d}"
        mask_path = masks_root / f"{sample_id}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
        samples.append({
            "id": sample_id,
            "image": str(image_path),
            "mask": str(mask_path),
            "semantic_id": label,
            "camera_to_world": camera["transform_matrix"],
            "camera_angle_x": meta["camera_angle_x"],
            "image_size": [int(semantic.shape[1]), int(semantic.shape[0])],
        })
    if skipped_tiny:
        print(f"Skipping {skipped_tiny} object mask(s) with bbox smaller than 2x2 in {semantic_path}", flush=True)
    return samples


def pose_to_render_world(pred: dict[str, Any], sample: dict[str, Any], depth_path: Path) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    pointmap = np.load(pred["pointmap"])
    depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(f"Cannot read rendered depth {depth_path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    mask = np.asarray(Image.open(sample["mask"]).convert("L")) > 127
    calibration = estimate_metric_scale(depth.astype(np.float64), pointmap, mask)
    alpha = calibration["alpha_median_pixel_ratio"]

    mesh = scene_mesh(Path(pred["mesh"]))
    rotation = quaternion_wxyz_to_matrix(np.asarray(pred["rotation_wxyz"]))
    translation = np.asarray(pred["translation"], dtype=np.float64).reshape(3)
    scale = np.asarray(pred["scale"], dtype=np.float64).reshape(3)
    metric_pose = matrix4(rotation.T @ np.diag(alpha * scale) @ GLB_TO_SAM_LOCAL,
                          alpha * translation)
    camera_to_world = np.asarray(sample["camera_to_world"], dtype=np.float64)
    sam_to_render_world = camera_to_world @ matrix4(SAM_CAMERA_TO_BLENDER_CAMERA)
    local_to_render_world = sam_to_render_world @ metric_pose
    mesh.apply_transform(local_to_render_world)
    return mesh, {"scale_calibration": calibration, "local_to_render_world": local_to_render_world.tolist()}


def main() -> None:
    args = parse_args()
    if args.views_per_room < 0 or args.metric_points < 1:
        raise SystemExit("--views-per-room must be >= 0 and --metric-points must be positive")
    if args.gpu_ids:
        gpu_ids = [value.strip() for value in args.gpu_ids.split(",") if value.strip()]
        if not gpu_ids or any(not value.isdigit() for value in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            raise SystemExit("--gpu-ids must be unique comma-separated non-negative integers")
        launch_gpu_workers(args, gpu_ids)
        return
    rows = json.loads(args.manifest.read_text())
    records = select_records(rows, args.views_per_room)
    rooms = sorted({room_id(r) for r in records})
    if args.max_rooms > 0:
        keep = set(rooms[:args.max_rooms])
        records = [r for r in records if room_id(r) in keep]
    if args.worker_shard:
        shard_index, shard_count = args.worker_shard
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise SystemExit("Invalid internal worker shard")
        shard_rooms = sorted({room_id(r) for r in records})
        owned_rooms = {rid for index, rid in enumerate(shard_rooms) if index % shard_count == shard_index}
        records = [r for r in records if room_id(r) in owned_rooms]

    sam_repo = args.sam3d_repo.resolve()
    sys.path[:0] = [str(sam_repo), str(sam_repo / "notebook")]
    from inference import Inference

    config = (args.config or sam_repo / "checkpoints/hf/pipeline.yaml").resolve()
    model = Inference(str(config))
    variant_layout = args.variant.endswith("layout")
    output = args.output_dir.resolve()
    predictions_root = output / "sam3d_objects"
    masks_root = output / "instance_masks"
    metric_points = args.metric_points
    view_rows: list[dict[str, Any]] = []
    gt_cache: dict[str, np.ndarray] = {}
    for index, record in enumerate(records, start=1):
        rid = room_id(record)
        image_path = Path(record["image_path"])
        scene_key = f"{rid}/{image_path.stem}"
        scene_dir = predictions_root / scene_key
        scene_dir.mkdir(parents=True, exist_ok=True)
        meshes: list[trimesh.Trimesh] = []
        object_rows = []
        image = np.asarray(Image.open(image_path).convert("RGB"))
        samples = object_samples(record, masks_root)
        for sample in samples:
            sid = sample["id"]
            object_dir = scene_dir / sid
            metadata_path = object_dir / "prediction.json"
            if metadata_path.is_file() and not args.force:
                pred = json.loads(metadata_path.read_text())
            else:
                mask = np.asarray(Image.open(sample["mask"]).convert("L")) > 127
                rgba = model.merge_mask_to_rgba(image, mask)
                with torch.no_grad():
                    result = model._pipeline.run(
                        rgba, None, args.seed, stage1_only=False,
                        with_mesh_postprocess=False, with_texture_baking=False,
                        with_layout_postprocess=variant_layout, use_vertex_color=True,
                        pointmap=None,
                    )
                glb = result.get("glb")
                if glb is None:
                    raise RuntimeError(f"SAM3D returned no mesh for {sid}")
                object_dir.mkdir(parents=True, exist_ok=True)
                mesh_path = object_dir / "mesh.glb"
                pointmap_path = object_dir / "pointmap.npy"
                glb.export(mesh_path)
                np.save(pointmap_path, tensor_json(result["pointmap"]))
                pred = {
                    "sample_id": sid, "mesh": str(mesh_path), "pointmap": str(pointmap_path),
                    "rotation_wxyz": tensor_json(result.get("rotation")),
                    "translation": tensor_json(result.get("translation")),
                    "scale": tensor_json(result.get("scale")), "variant": args.variant,
                }
                metadata_path.write_text(json.dumps(pred, indent=2) + "\n")

            posed_mesh, transform_info = pose_to_render_world(
                pred, sample, infer_depth_path(image_path)
            )
            meshes.append(posed_mesh)
            object_rows.append({"id": sid, "semantic_id": sample["semantic_id"], **transform_info})
            torch.cuda.empty_cache()

        # Keep individual parts as separate meshes for MIDI's per-part sampling.
        parts_dir = scene_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        part_paths = []
        for part_index, mesh in enumerate(meshes):
            path = parts_dir / f"part_{part_index:04d}.glb"
            mesh.export(path)
            part_paths.append(str(path))
        prediction_record = {
            "room_id": rid, "image_path": str(image_path), "surface_path": record["surface_path"],
            "seed": args.seed, "part_meshes": part_paths, "num_parts_semantic": len(part_paths),
            "variant": args.variant, "objects": object_rows,
        }
        metric_dir = scene_dir / "metrics"
        metric_dir.mkdir(parents=True, exist_ok=True)
        (metric_dir / "prediction.json").write_text(json.dumps(prediction_record, indent=2) + "\n")

        pred_points = np.concatenate([
            trimesh.sample.sample_surface(mesh, metric_points, seed=args.seed + 1)[0].astype(np.float32)
            for mesh in meshes
        ], axis=0) if meshes else np.empty((0, 3), dtype=np.float32)
        surface = str(record["surface_path"])
        if surface not in gt_cache:
            gt_cache[surface] = np.concatenate(
                load_gt_part_points(surface, metric_points, args.seed), axis=0
            )
        pred_points = align_scene_icp(pred_points, gt_cache[surface]) if len(pred_points) else pred_points
        values = metrics(pred_points, gt_cache[surface], args.fscore_threshold, squared_chamfer=True)
        values["pairwise_iou"] = pairwise_part_iou(meshes, args.voxel_iou_resolution) if len(meshes) > 1 else math.nan
        view_row = {**prediction_record, "num_parts_pred": len(meshes), "metric_protocol": "midi",
                    "metric_points_per_part": metric_points,
                    "num_parts_semantic": len(samples), **values}
        (metric_dir / "metrics.json").write_text(json.dumps(view_row, indent=2, allow_nan=True) + "\n")
        view_rows.append(view_row)
        print(f"[{index}/{len(records)}] {scene_key}: {len(meshes)} objects, CD={values['chamfer_distance']:.6g}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    fields = ["room_id", "image_path", "surface_path", "num_parts_pred", "chamfer_distance", "fscore", "precision", "recall", "pairwise_iou"]
    with (output / "view_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(view_rows)
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in view_rows:
        by_room[row["room_id"]].append(row)
    room_rows = []
    for rid, vals in sorted(by_room.items()):
        room_rows.append({"room_id": rid, "num_views": len(vals), **{
            key: float(np.nanmean([float(v[key]) for v in vals]))
            for key in ("chamfer_distance", "fscore", "precision", "recall", "pairwise_iou")
        }})
    with (output / "room_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["room_id", "num_views", "chamfer_distance", "fscore", "precision", "recall", "pairwise_iou"])
        writer.writeheader(); writer.writerows(room_rows)
    summary = {"metric_protocol": "midi", "variant": args.variant, "seed": args.seed,
               "num_views": len(view_rows), "num_rooms": len(room_rows),
               "metrics": {key: float(np.nanmean([float(v[key]) for v in view_rows])) if view_rows else math.nan
                           for key in ("chamfer_distance", "fscore", "precision", "recall", "pairwise_iou")},
               "view_metrics": str(output / "view_metrics.csv"), "room_metrics": str(output / "room_metrics.csv")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
