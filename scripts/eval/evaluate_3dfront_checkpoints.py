#!/usr/bin/env python3
"""Evaluate image-conditioned COM4D checkpoints on a filtered 3D-FRONT manifest.

The manifest is expected to contain ``file``, ``num_parts``, ``valid``,
``surface_path`` and ``image_path`` fields.  The script uses the part count in
the manifest as an oracle, matching COM4D's existing 3D validation protocol.
Metrics can use either the original local protocol or MIDI's released 3D-FRONT
scene protocol (per-part surface sampling followed by scene-level ICP).

Example:
  python scripts/eval/evaluate_3dfront_checkpoints.py \
    --manifest dataset_json/3dfront_midi_test_holdout_no_train_overlap.json \
    --output-dir outputs/eval/3dfront_midi_holdout --stage predict

  python scripts/eval/evaluate_3dfront_checkpoints.py \
    --manifest dataset_json/3dfront_midi_test_holdout_no_train_overlap.json \
    --output-dir outputs/eval/3dfront_midi_holdout --stage metrics --device cpu

By default the first sorted image per room is used (887 inferences for the
current holdout). Pass ``--views-per-room 0`` to run every image row. The
default stage is ``predict``; run ``--stage metrics`` afterward to evaluate the
saved GLBs without loading a model or using a GPU. Add ``--resume-metrics`` to
reuse completed per-view metrics whose inputs and settings have not changed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.transformers import PartFrameCrafterDiTModel
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
from src.utils.inference import _resolve_repo_or_dir, build_pipeline


DEFAULT_BASE = os.environ.get(
    "TRIPOSG_WEIGHTS_DIR", str(REPO_ROOT / "pretrained_weights/TripoSG")
)
DEFAULT_CHECKPOINTS = {
    "com4d_pretrained": os.environ.get(
        "COM4D_PRETRAINED_CHECKPOINT",
        str(REPO_ROOT / "pretrained_weights/COM4D/transformer_ema"),
    ),
    "matrix_teacher": os.environ.get(
        "COM4D_MATRIX_TEACHER_CHECKPOINT",
        str(REPO_ROOT / "outputs/ckpts/deform_base10k_matrix_teacher_refine10k/checkpoints/010000/transformer_ema"),
    ),
    "df_tripo": os.environ.get(
        "COM4D_DF_TRIPO_CHECKPOINT",
        str(REPO_ROOT / "outputs/ckpts/deform_base10k_df_tripo_refine10k/checkpoints/010000/transformer_ema"),
    ),
    "df_refine": os.environ.get(
        "COM4D_DF_REFINE_CHECKPOINT",
        str(REPO_ROOT / "outputs/ckpts/deform_base10k_df_refine10k/checkpoints/010000/transformer_ema"),
    ),
}


def _room_id(record: dict[str, Any]) -> str:
    """Room identity is the manifest's scene file stem."""
    return Path(str(record["file"])).stem


def _image_order(record: dict[str, Any]) -> tuple[int, str]:
    path = str(record.get("image_path", ""))
    matches = re.findall(r"(\d+)", Path(path).stem)
    return (int(matches[-1]) if matches else -1, path)


def select_records(records: list[dict[str, Any]], views_per_room: int) -> list[dict[str, Any]]:
    rooms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("valid", True):
            rooms[_room_id(record)].append(record)
    selected = []
    for room in sorted(rooms):
        views = sorted(rooms[room], key=_image_order)
        selected.extend(views if views_per_room <= 0 else views[:views_per_room])
    return selected


def load_gt_points(surface_path: str, max_points: int, seed: int) -> np.ndarray:
    data = np.load(surface_path, allow_pickle=True).item()
    # mesh_to_point.py stores `object` as samples from the combined scene
    # mesh, while `parts` contains the same fixed number of points per part.
    # Use the combined surface so parts are weighted by surface area, as when
    # sampling a concatenated scene mesh.
    object_surface = data.get("object")
    candidates = [object_surface] if object_surface is not None else []
    if not candidates:
        candidates.extend(data.get("parts") or [])

    arrays = []
    for part in candidates:
        arr = np.asarray(part["surface_points"] if isinstance(part, dict) else part)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            points = arr[:, :3].astype(np.float32, copy=False)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                arrays.append(points)
    # Older or malformed files may contain an empty object sample but valid
    # individual parts; retain a fallback for those files.
    if not arrays:
        for part in data.get("parts") or []:
            arr = np.asarray(part["surface_points"] if isinstance(part, dict) else part)
            if arr.ndim == 2 and arr.shape[1] >= 3:
                points = arr[:, :3].astype(np.float32, copy=False)
                points = points[np.isfinite(points).all(axis=1)]
                if len(points):
                    arrays.append(points)
    if not arrays:
        raise ValueError(f"No valid XYZ samples found in {surface_path}")
    points = np.concatenate(arrays, axis=0)
    if len(points) > max_points:
        rng = np.random.default_rng(seed)
        points = points[rng.choice(len(points), max_points, replace=False)]
    return points


def load_gt_part_points(surface_path: str, points_per_part: int,
                        seed: int) -> list[np.ndarray]:
    """Load/snapshot each GT part separately, as MIDI does for 3D-FRONT."""
    data = np.load(surface_path, allow_pickle=True).item()
    parts = data.get("parts") or []
    if not parts:
        raise ValueError(
            f"MIDI metrics require per-part GT surfaces, but none were found in {surface_path}"
        )
    rng = np.random.default_rng(seed)
    result = []
    for index, part in enumerate(parts):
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
        raise ValueError(f"No valid per-part XYZ samples found in {surface_path}")
    return result


def normalize_mesh_list(meshes: list[Any]) -> list[trimesh.Trimesh]:
    valid = []
    for mesh in meshes:
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values())) if mesh.geometry else None
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) and len(mesh.faces):
            valid.append(mesh)
    return valid


def meshes_to_points(meshes: list[Any], count: int, seed: int) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    valid = normalize_mesh_list(meshes)
    if not valid:
        return [], np.empty((0, 3), dtype=np.float32)
    areas = np.asarray([max(float(mesh.area), 1e-8) for mesh in valid])
    allocations = np.maximum(1, np.floor(count * areas / areas.sum()).astype(int))
    while allocations.sum() > count:
        idx = int(np.argmax(allocations))
        if allocations[idx] <= 1:
            break
        allocations[idx] -= 1
    rng = np.random.default_rng(seed)
    sampled = []
    for mesh, num in zip(valid, allocations):
        vertices, _ = trimesh.sample.sample_surface(mesh, int(num), seed=int(rng.integers(2**31 - 1)))
        sampled.append(vertices.astype(np.float32, copy=False))
    points = np.concatenate(sampled, axis=0)
    if len(points) > count:
        points = points[:count]
    elif len(points) < count:
        indices = rng.choice(len(points), count - len(points), replace=True)
        points = np.concatenate([points, points[indices]], axis=0)
    return valid, points


def meshes_to_points_per_part(meshes: list[Any], count: int,
                              seed: int) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Sample exactly ``count`` surface points from each object mesh."""
    valid = normalize_mesh_list(meshes)
    if not valid:
        return [], np.empty((0, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    sampled = []
    for mesh in valid:
        points, _ = trimesh.sample.sample_surface(
            mesh, int(count), seed=int(rng.integers(2**31 - 1))
        )
        sampled.append(points.astype(np.float32, copy=False))
    return valid, np.concatenate(sampled, axis=0)


def align_scene_icp(source: np.ndarray, target: np.ndarray,
                    max_iterations: int = 50, tolerance: float = 1e-5) -> np.ndarray:
    """MIDI's point-to-point rigid ICP, implemented with NumPy/SciPy."""
    aligned = np.asarray(source, dtype=np.float64).copy()
    target = np.asarray(target, dtype=np.float64)
    target_tree = cKDTree(target)
    previous_error = math.inf
    for _ in range(max_iterations):
        distances, indices = target_tree.query(aligned, k=1, workers=-1)
        correspondences = target[indices]
        source_center = aligned.mean(axis=0)
        target_center = correspondences.mean(axis=0)
        covariance = (aligned - source_center).T @ (correspondences - target_center)
        u, _, vt = np.linalg.svd(covariance, full_matrices=False)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1, :] *= -1
            rotation = vt.T @ u.T
        translation = target_center - rotation @ source_center
        aligned = aligned @ rotation.T + translation
        mean_error = float(np.linalg.norm(aligned - correspondences, axis=1).mean())
        if abs(previous_error - mean_error) < tolerance:
            break
        previous_error = mean_error
    return aligned.astype(np.float32, copy=False)


def metrics(pred: np.ndarray, gt: np.ndarray, threshold: float,
            squared_chamfer: bool = False) -> dict[str, float]:
    if len(pred) == 0 or len(gt) == 0:
        return {"chamfer_distance": math.nan, "fscore": math.nan, "precision": math.nan, "recall": math.nan}
    pred_to_gt = cKDTree(gt).query(pred, k=1, workers=-1)[0]
    gt_to_pred = cKDTree(pred).query(gt, k=1, workers=-1)[0]
    precision = float(np.mean(pred_to_gt < threshold))
    recall = float(np.mean(gt_to_pred < threshold))
    denom = precision + recall
    chamfer_pred_to_gt = np.square(pred_to_gt) if squared_chamfer else pred_to_gt
    chamfer_gt_to_pred = np.square(gt_to_pred) if squared_chamfer else gt_to_pred
    return {
        "chamfer_distance": float(np.mean(chamfer_pred_to_gt) + np.mean(chamfer_gt_to_pred)),
        "fscore": float(0.0 if denom == 0 else 2 * precision * recall / denom),
        "precision": precision,
        "recall": recall,
    }


def pairwise_part_iou(meshes: list[trimesh.Trimesh], num_grids: int = 64,
                      scale: float = 2.0) -> float:
    """Mean pairwise occupied-voxel IoU on a shared, origin-aligned grid.

    The pitch and coordinate convention match ``src.utils.metric_utils``:
    normalized coordinates use a fixed extent of ``scale`` and grid indices
    are quantized relative to the shared origin, not to each part's bounds.
    """
    if len(meshes) < 2:
        return math.nan
    pitch = scale / num_grids
    voxel_sets = []
    for mesh in meshes:
        voxels = mesh.voxelized(pitch=pitch).fill()
        voxel_sets.append(set(map(tuple, np.round(voxels.points / pitch).astype(np.int64))))
    pair_ious = []
    for i, voxels_a in enumerate(voxel_sets):
        for voxels_b in voxel_sets[i + 1:]:
            union = voxels_a | voxels_b
            pair_ious.append(len(voxels_a & voxels_b) / len(union) if union else 0.0)
    return float(np.mean(pair_ious)) if pair_ious else math.nan


def resolve_prediction_mesh_paths(prediction: dict[str, Any], result_dir: Path) -> list[Path]:
    """Resolve stored mesh paths, falling back to the colocated prediction files.

    Prediction metadata can be moved between mounts, making its absolute paths
    stale even though the GLBs are still beside ``prediction.json``.
    """
    resolved = []
    missing = []
    for stored_path in prediction.get("part_meshes", []):
        path = Path(stored_path)
        if not path.is_file():
            local_path = result_dir / path.name
            if local_path.is_file():
                path = local_path
            else:
                missing.append(str(stored_path))
                continue
        resolved.append(path)
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} predicted part mesh(es) for {result_dir}; "
            f"first missing path: {missing[0]}"
        )
    return resolved


def prediction_is_complete(prediction_path: Path) -> bool:
    """Only resume predictions whose expected part meshes were all exported."""
    try:
        prediction = json.loads(prediction_path.read_text())
        expected = int(prediction["num_parts_gt"])
        predicted = int(prediction["num_parts_pred"])
        if expected <= 0 or predicted != expected:
            return False
        meshes = resolve_prediction_mesh_paths(prediction, prediction_path.parent)
        return len(meshes) == expected and all(path.is_file() and path.stat().st_size > 0 for path in meshes)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, FileNotFoundError):
        return False


def metric_cache_signature(prediction: dict[str, Any], mesh_paths: list[Path],
                           surface_path: str, args: argparse.Namespace) -> str:
    """Fingerprint the inputs and options that determine one view's metrics."""
    def file_state(path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    payload = {
        "prediction": {
            key: prediction.get(key)
            for key in ("room_id", "image_path", "surface_path", "seed", "part_meshes")
        },
        "mesh_files": [file_state(path) for path in mesh_paths],
        "surface_file": file_state(Path(surface_path)),
        "metric_protocol": args.metric_protocol,
        "metric_points_per_part" if args.metric_protocol == "midi" else "metric_points": args.metric_points,
        "fscore_threshold": args.fscore_threshold,
        "voxel_iou_resolution": args.voxel_iou_resolution,
        "voxel_iou_extent": 2.0,
        "gt_sampling_seed": args.seed,
        "gt_sampling_mode": "per_part" if args.metric_protocol == "midi" else "combined_object_surface_preferred",
        "scene_icp_iterations": 50 if args.metric_protocol == "midi" else 0,
        "chamfer_distance_mode": "squared_euclidean" if args.metric_protocol == "midi" else "euclidean",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def pairwise_iou_cache_signature(mesh_paths: list[Path], num_grids: int,
                                 scale: float = 2.0) -> str:
    """Fingerprint only the inputs that affect the pairwise IoU metric."""
    mesh_state = []
    for path in mesh_paths:
        stat = path.stat()
        mesh_state.append({
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    payload = {"mesh_files": mesh_state, "num_grids": num_grids, "scale": scale}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reusable_pairwise_iou(cached_row: Any, prediction: dict[str, Any],
                          mesh_paths: list[Path], cache_signature: str,
                          legacy_settings_match: bool) -> float | None:
    """Return a cached pairwise IoU only when it matches this prediction."""
    if not isinstance(cached_row, dict) or "pairwise_iou" not in cached_row:
        return None
    identity_matches = all(
        cached_row.get(key) == prediction.get(key)
        for key in ("checkpoint", "room_id", "image_path", "surface_path", "seed", "part_meshes")
    )
    if not identity_matches or cached_row.get("num_parts_pred") != len(mesh_paths):
        return None
    if cached_row.get("pairwise_iou_signature") != cache_signature and not (
        "pairwise_iou_signature" not in cached_row and legacy_settings_match
    ):
        return None
    try:
        value = float(cached_row["pairwise_iou"])
    except (TypeError, ValueError):
        return None
    if len(mesh_paths) >= 2 and not math.isfinite(value):
        return None
    return value


def stable_seed(base_seed: int, room: str, image_path: str) -> int:
    digest = hashlib.sha1(f"{room}|{image_path}".encode()).digest()
    return (base_seed + int.from_bytes(digest[:4], "little")) % (2**31 - 1)


def parse_checkpoint(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must use NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("checkpoint must use NAME=PATH")
    return name, path


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")


def _predict_worker(worker_id: int, worker_count: int, checkpoint_name: str,
                    checkpoint_dir: str, records: list[dict[str, Any]],
                    options: dict[str, Any]) -> None:
    """Load a private pipeline copy and predict this worker's disjoint room shard."""
    worker_started = time.perf_counter()
    rooms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        rooms[_room_id(record)].append(record)
    worker_records = [
        record
        for room_index, room in enumerate(sorted(rooms))
        if room_index % worker_count == worker_id
        for record in rooms[room]
    ]
    checkpoint_root = Path(options["output_dir"]) / checkpoint_name
    run_id = options["run_id"]
    device = torch.device(options["device"])
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[options["dtype"]]
    try:
        print(f"[{checkpoint_name} worker {worker_id + 1}/{worker_count}] loading {checkpoint_dir}", flush=True)
        load_started = time.perf_counter()
        base_dir = _resolve_repo_or_dir(options["base_weights_dir"], REPO_ROOT / "pretrained_weights")
        pipe = build_pipeline(
            PartFrameCrafterDiTModel, PartCrafterPipeline,
            str(base_dir), str(Path(checkpoint_dir).expanduser()), device, dtype,
            use_dino_multi=False,
        )
        model_load_seconds = time.perf_counter() - load_started
        pipe.set_progress_bar_config(disable=True)
        pipe.transformer.eval()
        spatial_ids = list(getattr(pipe.transformer, "spatial_global_attn_block_ids", []))
        if hasattr(pipe.transformer, "set_global_attn_block_ids"):
            pipe.transformer.set_global_attn_block_ids(spatial_ids)

        inference_seconds = []
        skipped = 0
        for index, rec in enumerate(worker_records, start=1):
            room = _room_id(rec)
            image_path = str(rec["image_path"])
            result_dir = checkpoint_root / room / Path(image_path).stem
            prediction_path = result_dir / "prediction.json"
            if options["resume"] and prediction_path.is_file():
                if prediction_is_complete(prediction_path):
                    skipped += 1
                    continue
                print(
                    f"[{checkpoint_name} worker {worker_id + 1}/{worker_count}] "
                    f"rerunning incomplete prediction: {room}/{Path(image_path).stem}",
                    flush=True,
                )
            result_dir.mkdir(parents=True, exist_ok=True)
            image = Image.open(image_path).convert("RGB")
            image = image.resize((options["image_load_size"], options["image_load_size"]), Image.Resampling.BILINEAR)
            num_parts = int(rec["num_parts"])
            target_size = {"height": options["dino_preprocess_size"], "width": options["dino_preprocess_size"]}
            pixel_values = pipe.feature_extractor_dinov2(
                images=[image], return_tensors="pt", size=target_size,
                crop_size=target_size, do_resize=True, do_center_crop=False,
            ).pixel_values
            if pixel_values.shape[-2:] != (options["dino_preprocess_size"], options["dino_preprocess_size"]):
                pixel_values = torch.nn.functional.interpolate(
                    pixel_values, size=(options["dino_preprocess_size"], options["dino_preprocess_size"]),
                    mode="bilinear", align_corners=False,
                )
            pixel_values = pixel_values.repeat(num_parts, 1, 1, 1)
            sample_seed = stable_seed(options["seed"], room, image_path)
            generator = torch.Generator(device=device).manual_seed(sample_seed)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_started = time.perf_counter()
            with torch.inference_mode():
                output = pipe(
                    pixel_values,
                    num_inference_steps=options["num_inference_steps"],
                    num_tokens=options["num_tokens"],
                    guidance_scale=options["guidance_scale"],
                    attention_kwargs={"num_parts": num_parts, "num_frames": 1},
                    generator=generator,
                    hierarchical_octree_depth=options["mesh_depth"],
                    use_flash_decoder=True,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_elapsed = time.perf_counter() - inference_started
            inference_seconds.append(inference_elapsed)
            meshes = normalize_mesh_list(list(output.meshes or []))
            part_paths = []
            for part_index, mesh in enumerate(meshes):
                part_path = result_dir / f"part_{part_index:02d}.glb"
                mesh.export(part_path)
                part_paths.append(str(part_path))
            if meshes:
                try:
                    trimesh.util.concatenate(meshes).export(result_dir / "scene.glb")
                except Exception:
                    scene = trimesh.Scene()
                    for part_index, mesh in enumerate(meshes):
                        scene.add_geometry(mesh, node_name=f"part_{part_index:02d}")
                    scene.export(result_dir / "scene.glb")
            write_json(prediction_path, {
                "checkpoint": checkpoint_name,
                "room_id": room,
                "file": rec["file"],
                "image_path": image_path,
                "surface_path": rec["surface_path"],
                "num_parts_gt": num_parts,
                "num_parts_pred": len(meshes),
                "seed": sample_seed,
                "inference_seconds": inference_elapsed,
                "prediction_dir": str(result_dir),
                "part_meshes": part_paths,
            })
            print(
                f"[{checkpoint_name} worker {worker_id + 1}/{worker_count}] "
                f"{index}/{len(worker_records)} {room}: {inference_elapsed:.1f}s",
                flush=True,
            )
        summary = {
            "worker_id": worker_id,
            "run_id": run_id,
            "num_views_assigned": len(worker_records),
            "predictions_run": len(inference_seconds),
            "predictions_skipped": skipped,
            "model_load_seconds": model_load_seconds,
            "inference_seconds_sum": float(sum(inference_seconds)),
            "mean_inference_seconds": float(np.mean(inference_seconds)) if inference_seconds else math.nan,
            "worker_elapsed_seconds": time.perf_counter() - worker_started,
        }
        write_json(checkpoint_root / f"worker_{run_id}_{worker_id:02d}_summary.json", summary)
        del pipe
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[{checkpoint_name} worker {worker_id + 1}/{worker_count}] done: {json.dumps(summary)}", flush=True)
    except BaseException:
        error_path = checkpoint_root / f"worker_{run_id}_{worker_id:02d}_error.txt"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(traceback.format_exc())
        raise


def run_prediction_workers(checkpoint_name: str, checkpoint_dir: str,
                           records: list[dict[str, Any]], options: dict[str, Any],
                           requested_workers: int,
                           gpu_ids: list[int] | None = None) -> dict[str, Any]:
    if gpu_ids:
        worker_devices = [f"cuda:{gpu_id}" for gpu_id in gpu_ids for _ in range(requested_workers)]
    else:
        worker_devices = [options["device"]] * requested_workers
    worker_count = min(max(1, len(worker_devices)), len({_room_id(record) for record in records}))
    checkpoint_root = Path(options["output_dir"]) / checkpoint_name
    run_id = options["run_id"]
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if worker_count == 1:
        worker_options = dict(options, device=worker_devices[0])
        _predict_worker(0, 1, checkpoint_name, checkpoint_dir, records, worker_options)
    else:
        context = mp.get_context("spawn")
        processes = [
            context.Process(
                target=_predict_worker,
                args=(worker_id, worker_count, checkpoint_name, checkpoint_dir, records,
                      dict(options, device=worker_devices[worker_id])),
                name=f"eval-{checkpoint_name}-{worker_id}",
            )
            for worker_id in range(worker_count)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        failures = [(p.name, p.exitcode) for p in processes if p.exitcode != 0]
        if failures:
            raise RuntimeError(f"Prediction workers failed: {failures}; inspect worker_*_error.txt in {checkpoint_root}")

    worker_summaries = [
        json.loads((checkpoint_root / f"worker_{run_id}_{worker_id:02d}_summary.json").read_text())
        for worker_id in range(worker_count)
    ]
    run_summary = {
        "checkpoint": checkpoint_name,
        "num_rooms": len({_room_id(r) for r in records}),
        "num_views": len(records),
        "worker_count": worker_count,
        "workers_per_gpu": requested_workers,
        "gpu_ids": gpu_ids,
        "worker_devices": worker_devices[:worker_count],
        "model_load_seconds_sum": float(sum(s["model_load_seconds"] for s in worker_summaries)),
        "prediction_stage_seconds": time.perf_counter() - started,
        "inference_seconds_sum": float(sum(s["inference_seconds_sum"] for s in worker_summaries)),
        "mean_inference_seconds": (
            float(sum(s["inference_seconds_sum"] for s in worker_summaries) /
                  sum(s["predictions_run"] for s in worker_summaries))
            if sum(s["predictions_run"] for s in worker_summaries) else math.nan
        ),
        "predictions_run_this_invocation": sum(s["predictions_run"] for s in worker_summaries),
        "predictions_skipped_this_invocation": sum(s["predictions_skipped"] for s in worker_summaries),
        "worker_summaries": [str(checkpoint_root / f"worker_{run_id}_{i:02d}_summary.json") for i in range(worker_count)],
    }
    write_json(checkpoint_root / "prediction_summary.json", run_summary)
    return run_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "dataset_json/3dfront_midi_test_holdout_no_train_overlap.json")
    parser.add_argument("--base-weights-dir", default=DEFAULT_BASE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("predict", "metrics", "both"), default="predict",
                        help="Run inference only, compute metrics from saved GLBs, or do both. Default: predict.")
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, default=[], metavar="NAME=PATH",
                        help="Checkpoint transformer_ema directory. Repeat to override the four defaults.")
    parser.add_argument("--views-per-room", type=int, default=1,
                        help="Sorted views per room; 0 evaluates every valid manifest row.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--num-tokens", type=int, default=512)
    parser.add_argument("--mesh-depth", type=int, default=9)
    parser.add_argument("--image-load-size", type=int, default=518,
                        help="Square resize before DINO preprocessing, matching the training dataset loader.")
    parser.add_argument("--dino-preprocess-size", type=int, default=518,
                        help="DINO processor output size, matching COM4D validation.")
    parser.add_argument("--metric-protocol", choices=("com4d", "midi"), default="com4d",
                        help="Metrics protocol. 'midi' uses 20,480 samples per part, scene ICP, and MIDI squared-distance CD.")
    parser.add_argument("--metric-points", type=int, default=None,
                        help="Point samples: per scene for com4d, per part for midi. Defaults to 10000 or 20480 respectively.")
    parser.add_argument("--fscore-threshold", type=float, default=0.1)
    parser.add_argument("--voxel-iou-resolution", type=int, default=64,
                        help="Grid resolution per axis for pairwise part IoU (default: 64; fixed normalized extent 2.0).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--workers-per-gpu", type=int, default=1,
                        help="Independent inference processes sharing this GPU; each worker loads its own model copy. Start with 2 and increase only if GPU memory allows.")
    parser.add_argument("--gpu-ids", default=None,
                        help="Comma-separated CUDA device indices visible to this process. With --workers-per-gpu, launches that many workers on each listed GPU.")
    parser.add_argument("--resume", action="store_true", help="Prediction stage: skip views with existing prediction.json files.")
    parser.add_argument("--resume-metrics", action="store_true",
                        help="Metrics stage: reuse per-view metrics when inputs and metric settings match; rebuild aggregate files.")
    parser.add_argument("--metrics-suffix", default="",
                        help="Optional suffix for metrics outputs, e.g. 'fixed' writes metrics_fixed.json and matching aggregate files.")
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be at least 1")
    if args.voxel_iou_resolution < 1:
        parser.error("--voxel-iou-resolution must be at least 1")
    if args.metric_points is None:
        args.metric_points = 20480 if args.metric_protocol == "midi" else 10000
    if args.metric_points < 1:
        parser.error("--metric-points must be at least 1")
    gpu_ids = None
    if args.gpu_ids:
        try:
            gpu_ids = [int(value) for value in args.gpu_ids.split(",")]
        except ValueError:
            parser.error("--gpu-ids must be comma-separated non-negative integers")
        if not gpu_ids or any(value < 0 for value in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            parser.error("--gpu-ids must contain unique non-negative indices")
    if args.metrics_suffix and not re.fullmatch(r"[A-Za-z0-9_-]+", args.metrics_suffix):
        parser.error("--metrics-suffix may contain only letters, digits, underscores, and hyphens")

    checkpoints = args.checkpoint or list(DEFAULT_CHECKPOINTS.items())
    records = json.loads(args.manifest.read_text())
    records = select_records(records, args.views_per_room)
    if not records:
        raise RuntimeError(f"No valid records selected from {args.manifest}")
    for rec in records:
        required = ("image_path",) if args.stage == "predict" else ("surface_path",)
        if args.stage == "both":
            required = ("image_path", "surface_path")
        for key in required:
            if not Path(rec[key]).is_file():
                raise FileNotFoundError(f"Missing {key} for {_room_id(rec)}: {rec[key]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    if args.stage in ("predict", "both") and device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.stage in ("predict", "both") and gpu_ids:
        visible_gpus = torch.cuda.device_count()
        if any(gpu_id >= visible_gpus for gpu_id in gpu_ids):
            raise ValueError(f"--gpu-ids {gpu_ids} exceed the {visible_gpus} visible CUDA device(s)")
    run_metadata = {
        "manifest": str(args.manifest.resolve()),
        "selected_views": len(records),
        "selected_rooms": len({_room_id(r) for r in records}),
        "views_per_room": args.views_per_room,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "num_tokens": args.num_tokens,
        "image_load_size": args.image_load_size,
        "dino_preprocess_size": args.dino_preprocess_size,
        "fscore_threshold_normalized_units": args.fscore_threshold,
        "metric_protocol": args.metric_protocol,
        "metric_points": args.metric_points,
        "gt_sampling_mode": "per_part" if args.metric_protocol == "midi" else "combined_object_surface_preferred",
        "voxel_iou_resolution": args.voxel_iou_resolution,
        "voxel_iou_extent": 2.0,
        "coordinate_protocol": (
            "MIDI scene-level rigid ICP before CD/F-score; no scaling"
            if args.metric_protocol == "midi"
            else "preprocessed normalized coordinates; no GT alignment"
        ),
        "part_count_protocol": "oracle manifest num_parts",
        "seed": args.seed,
        "workers_per_gpu": args.workers_per_gpu,
        "gpu_ids": gpu_ids,
        "checkpoints": [{"name": name, "path": path} for name, path in checkpoints],
    }
    run_config_path = args.output_dir / "run_config.json"
    try:
        previous_run_metadata = json.loads(run_config_path.read_text())
    except (OSError, json.JSONDecodeError):
        previous_run_metadata = {}
    legacy_metric_settings = {
        "metric_points": args.metric_points,
        "gt_sampling_mode": "per_part" if args.metric_protocol == "midi" else "combined_object_surface_preferred",
        "metric_protocol": args.metric_protocol,
        "fscore_threshold_normalized_units": args.fscore_threshold,
        "voxel_iou_resolution": args.voxel_iou_resolution,
        "voxel_iou_extent": 2.0,
        "seed": args.seed,
    }
    legacy_settings_match = all(
        previous_run_metadata.get(key) == value
        for key, value in legacy_metric_settings.items()
    )
    legacy_iou_settings_match = (
        previous_run_metadata.get("voxel_iou_resolution") == args.voxel_iou_resolution
        and previous_run_metadata.get("voxel_iou_extent") == 2.0
    )
    write_json(args.output_dir / "run_config.json", run_metadata)

    for checkpoint_name, checkpoint_dir in checkpoints:
        checkpoint_root = args.output_dir / checkpoint_name
        if args.stage in ("predict", "both"):
            if gpu_ids:
                print(f"\n[{checkpoint_name}] Starting predictions with {args.workers_per_gpu} worker(s) on each GPU {gpu_ids}", flush=True)
            else:
                print(f"\n[{checkpoint_name}] Starting predictions with {args.workers_per_gpu} worker(s) on the visible GPU", flush=True)
            worker_options = {
                "output_dir": str(args.output_dir),
                "base_weights_dir": args.base_weights_dir,
                "device": args.device,
                "dtype": args.dtype,
                "resume": args.resume,
                "image_load_size": args.image_load_size,
                "dino_preprocess_size": args.dino_preprocess_size,
                "seed": args.seed,
                "num_inference_steps": args.num_inference_steps,
                "num_tokens": args.num_tokens,
                "guidance_scale": args.guidance_scale,
                "mesh_depth": args.mesh_depth,
                "run_id": str(time.time_ns()),
            }
            prediction_summary = run_prediction_workers(
                checkpoint_name, checkpoint_dir, records, worker_options, args.workers_per_gpu,
                gpu_ids=gpu_ids,
            )
            print(json.dumps(prediction_summary, indent=2), flush=True)

        if args.stage in ("metrics", "both"):
            metric_started = time.perf_counter()
            gt_cache: dict[str, np.ndarray] = {}
            rows: list[dict[str, Any]] = []
            metrics_reused = 0
            metrics_computed = 0
            for view_index, rec in enumerate(records, start=1):
                room = _room_id(rec)
                result_dir = checkpoint_root / room / Path(str(rec["image_path"])).stem
                prediction_path = result_dir / "prediction.json"
                if not prediction_path.is_file():
                    raise FileNotFoundError(
                        f"Missing prediction metadata {prediction_path}; run --stage predict first."
                    )
                prediction = json.loads(prediction_path.read_text())
                mesh_paths = resolve_prediction_mesh_paths(prediction, result_dir)
                cache_signature = metric_cache_signature(
                    prediction, mesh_paths, str(rec["surface_path"]), args
                )
                iou_cache_signature = pairwise_iou_cache_signature(
                    mesh_paths, args.voxel_iou_resolution
                )
                output_suffix = f"_{args.metrics_suffix}" if args.metrics_suffix else ""
                metrics_path = result_dir / f"metrics{output_suffix}.json"
                base_metrics_path = result_dir / "metrics.json"
                if args.resume_metrics and metrics_path.is_file():
                    try:
                        cached_row = json.loads(metrics_path.read_text())
                    except (OSError, json.JSONDecodeError):
                        cached_row = None
                    required_metric_keys = (
                        "chamfer_distance", "fscore", "precision", "recall", "pairwise_iou"
                    )
                    cache_matches = (
                        isinstance(cached_row, dict)
                        and cached_row.get("metrics_signature") == cache_signature
                        and all(key in cached_row for key in required_metric_keys)
                    )
                    if (not cache_matches and isinstance(cached_row, dict)
                            and "metrics_signature" not in cached_row and legacy_settings_match):
                        identity_matches = all(
                            cached_row.get(key) == prediction.get(key)
                            for key in ("room_id", "image_path", "surface_path", "seed", "part_meshes")
                        )
                        try:
                            base_metrics_are_valid = (
                                len(mesh_paths) == 0
                                or all(math.isfinite(float(cached_row[key])) for key in
                                       ("chamfer_distance", "fscore", "precision", "recall"))
                            ) and (
                                len(mesh_paths) < 2
                                or math.isfinite(float(cached_row["pairwise_iou"]))
                            )
                        except (KeyError, TypeError, ValueError):
                            base_metrics_are_valid = False
                        cache_matches = (
                            identity_matches
                            and cached_row.get("num_parts_pred") == len(mesh_paths)
                            and all(key in cached_row for key in required_metric_keys)
                            and base_metrics_are_valid
                        )
                    if cache_matches:
                        cached_row["metrics_signature"] = cache_signature
                        write_json(metrics_path, cached_row)
                        rows.append(cached_row)
                        metrics_reused += 1
                        if view_index % 25 == 0 or view_index == len(records):
                            print(f"[{checkpoint_name}] metrics {view_index}/{len(records)} "
                                  f"(reused {metrics_reused}, computed {metrics_computed})", flush=True)
                        continue
                cached_pairwise_iou = None
                cache_candidates = [metrics_path, base_metrics_path]
                for cache_path in cache_candidates:
                    if not cache_path.is_file():
                        continue
                    try:
                        candidate = json.loads(cache_path.read_text())
                    except (OSError, json.JSONDecodeError):
                        continue
                    cached_pairwise_iou = reusable_pairwise_iou(
                        candidate, prediction, mesh_paths, iou_cache_signature,
                        legacy_iou_settings_match,
                    )
                    if cached_pairwise_iou is not None:
                        break
                predicted_meshes = [
                    trimesh.load(path, force="mesh", process=False)
                    for path in mesh_paths
                ]
                if args.metric_protocol == "midi":
                    _, pred_points = meshes_to_points_per_part(
                        predicted_meshes, args.metric_points, int(prediction["seed"]) + 1
                    )
                else:
                    _, pred_points = meshes_to_points(
                        predicted_meshes, args.metric_points, int(prediction["seed"]) + 1
                    )
                surface_path = str(rec["surface_path"])
                if surface_path not in gt_cache:
                    if args.metric_protocol == "midi":
                        gt_parts = load_gt_part_points(
                            surface_path, args.metric_points, args.seed
                        )
                        gt_cache[surface_path] = np.concatenate(gt_parts, axis=0)
                    else:
                        gt_cache[surface_path] = load_gt_points(
                            surface_path, args.metric_points, args.seed
                        )
                if args.metric_protocol == "midi":
                    pred_points = align_scene_icp(pred_points, gt_cache[surface_path])
                values = metrics(
                    pred_points,
                    gt_cache[surface_path],
                    args.fscore_threshold,
                    squared_chamfer=args.metric_protocol == "midi",
                )
                values["pairwise_iou"] = (
                    cached_pairwise_iou
                    if cached_pairwise_iou is not None
                    else pairwise_part_iou(predicted_meshes, args.voxel_iou_resolution)
                )
                row = {
                    **prediction,
                    "num_parts_pred": len(predicted_meshes),
                    "metric_protocol": args.metric_protocol,
                    "metric_points_per_part" if args.metric_protocol == "midi" else "metric_points": args.metric_points,
                    "scene_icp_iterations": 50 if args.metric_protocol == "midi" else 0,
                    "chamfer_distance_mode": "squared_euclidean" if args.metric_protocol == "midi" else "euclidean",
                    **values,
                    "metrics_signature": cache_signature,
                    "pairwise_iou_signature": iou_cache_signature,
                }
                write_json(metrics_path, row)
                rows.append(row)
                metrics_computed += 1
                if view_index % 25 == 0 or view_index == len(records):
                    print(f"[{checkpoint_name}] metrics {view_index}/{len(records)} "
                          f"(reused {metrics_reused}, computed {metrics_computed})", flush=True)

            keys = ["chamfer_distance", "fscore", "precision", "recall", "pairwise_iou"]
            output_suffix = f"_{args.metrics_suffix}" if args.metrics_suffix else ""
            with (checkpoint_root / f"view_metrics{output_suffix}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_room[row["room_id"]].append(row)
            room_rows = []
            for room, room_views in sorted(by_room.items()):
                room_summary = {key: float(np.nanmean([v[key] for v in room_views])) for key in keys}
                room_rows.append({"checkpoint": checkpoint_name, "room_id": room, "num_views": len(room_views), **room_summary})
            with (checkpoint_root / f"room_metrics{output_suffix}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(room_rows[0].keys()))
                writer.writeheader()
                writer.writerows(room_rows)
            metric_summary = {
                "checkpoint": checkpoint_name,
                "metric_protocol": args.metric_protocol,
                "num_rooms": len(room_rows),
                "num_views": len(rows),
                "metric_points_per_part" if args.metric_protocol == "midi" else "metric_points": args.metric_points,
                "scene_icp_iterations": 50 if args.metric_protocol == "midi" else 0,
                "chamfer_distance_mode": "squared_euclidean" if args.metric_protocol == "midi" else "euclidean",
                "metrics_reused_this_invocation": metrics_reused,
                "metrics_computed_this_invocation": metrics_computed,
                "metric_seconds": time.perf_counter() - metric_started,
                **{key: float(np.nanmean([r[key] for r in room_rows])) for key in keys},
                "room_metrics": str(checkpoint_root / f"room_metrics{output_suffix}.csv"),
                "view_metrics": str(checkpoint_root / f"view_metrics{output_suffix}.csv"),
            }
            write_json(checkpoint_root / f"summary{output_suffix}.json", metric_summary)
            print(json.dumps(metric_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
