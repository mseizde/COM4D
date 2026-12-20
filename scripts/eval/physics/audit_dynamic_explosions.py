#!/usr/bin/env python3
"""Read-only sequence-macro audit of decoded dynamic geometry."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import time
from pathlib import Path

import numpy as np
import trimesh


MODELS = {
    "COM4D": ("baseline",),
    "ST1": ("deform_from_base_lr1e5", "deform_from_base_lr1e5_10k"),
    "ST+DF": ("deform_base10k_df_refine10k",),
    "ST+DF+RA": ("deform_base10k_df_tripo_refine10k",),
    "IA": ("deform_base10k_matrix_teacher_refine10k",),
}
FRAME_RE = re.compile(r"frame_(\d+)\.glb$")
BEHAVE_SHARED_SAMPLES = (
    "Date03_Sub03_chairblack_lift_k0_window00",
    "Date03_Sub03_suitcase_move_k0_window00",
    "Date05_Sub06_backpack_back_k0_video_016_021",
    "Date05_Sub06_tablesmall_lift_k0_video_002_012",
    "Date06_Sub07_monitor_move_k0_sec045_050",
    "Date06_Sub07_trashbin_k0_video_036_045",
    "Date06_Sub07_yogaball_play_k0_video_009_018",
    "Date07_Sub04_tablesquare_move_k0_sec029_036",
    "Date07_Sub04_toolbox_lift_k0_video_001_009",
)
PHYSICS_UNSUCCESSFUL_SHARED_CASES = {
    "cuboid_tip_eval_010024",  # invalid all-frame yaw fit
    "rigid_push_eval_010028",  # non-finite IoU
    "wall_impact_eval_010033",  # non-finite IoU
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behave-root", type=Path, default=Path("/data/mseizde/com4d/outputs/evaluation/behave_domain_gap"))
    parser.add_argument("--physics-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/outputs/thesis_eval/physics_eval"))
    parser.add_argument("--physics-camera-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/outputs/thesis_eval/physics_eval_camera_fit_v2"))
    parser.add_argument("--animals-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_animals"))
    parser.add_argument("--humanoids-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_humanoids"))
    parser.add_argument("--physics-manifest", type=Path, default=Path(__file__).with_name("physics_thesis_eval_samples.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/com4d_dynamic_explosion_audit"))
    parser.add_argument("--checkpoint-jsonl", type=Path, default=None,
                        help="Append completed model-sequence rows here and reuse them after a restart.")
    parser.add_argument("--box-extent-fraction", type=float, default=0.8, help="Flag an object-frame when its AABB spans at least this fraction of [-1,1] on every axis.")
    parser.add_argument("--cube-tolerance", type=float, default=1e-5, help="Tolerance for the expected [-1,1]^3 prediction bounds.")
    parser.add_argument("--component-threshold", type=int, default=10, help="Flag object-frames with more than this many disconnected mesh components.")
    parser.add_argument("--largest-component-area-share-threshold", type=float, default=0.8,
                        help="Flag a frame when any object's largest connected component has less than this share of total surface area.")
    return parser.parse_args()


def volume(bounds: np.ndarray | None) -> float | None:
    if bounds is None:
        return None
    extent = np.asarray(bounds[1] - bounds[0], dtype=np.float64)
    if extent.shape != (3,) or not np.isfinite(extent).all() or np.any(extent < 0):
        return None
    return float(np.prod(extent))


def mesh_component_areas(mesh: trimesh.Trimesh) -> list[float]:
    if len(mesh.faces) == 0:
        return []
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    try:
        adjacency = mesh.face_adjacency
        components = trimesh.graph.connected_components(adjacency, nodes=np.arange(len(mesh.faces)))
        return [float(face_areas[list(component)].sum()) for component in components]
    except Exception:
        # Preserve a usable area share when topology analysis itself fails.
        return [float(face_areas.sum())]


def inspect_glb(path: Path) -> tuple[np.ndarray, int, float | None]:
    loaded = trimesh.load(path, force="scene", process=False)
    scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
    bounds = np.asarray(scene.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("empty or non-finite bounds")
    component_count = 0
    component_areas: list[float] = []
    seen_nodes = set()
    for node in scene.graph.nodes_geometry:
        if node in seen_nodes:
            continue
        seen_nodes.add(node)
        geometry_name = scene.graph[node][1]
        geom = scene.geometry.get(geometry_name)
        if isinstance(geom, trimesh.Trimesh):
            transform = scene.graph[node][0]
            transformed = geom.copy()
            transformed.apply_transform(transform)
            areas = mesh_component_areas(transformed)
            component_count += len(areas)
            component_areas.extend(areas)
    total_area = float(sum(component_areas))
    largest_area_share = max(component_areas) / total_area if component_areas and total_area > 0 else None
    return bounds, component_count, largest_area_share


def discover_model_dir(parent: Path, aliases: tuple[str, ...]) -> tuple[str | None, Path | None]:
    for tag in aliases:
        path = parent / tag
        if path.is_dir():
            return tag, path
    return aliases[0], None


def physics_context(root: Path, sample: str) -> str:
    path = root / "gt_raw" / sample / "physics_metadata.json"
    try:
        metadata = json.loads(path.read_text())
        objects = metadata.get("objects", {})
        order = metadata.get("render_objects", list(objects))
        has_static = any(
            name != "floor" and name in objects and isinstance(objects[name], dict)
            and not bool(objects[name].get("dynamic", str(name).startswith("ball_")))
            for name in order
        )
        return "static" if has_static else "standard"
    except (OSError, ValueError, TypeError):
        return "standard"


def iou_status(path: Path | None) -> tuple[str, float | None]:
    if path is None or not path.is_file():
        return "summary_missing", None
    try:
        with path.open(newline="") as handle:
            row = next(csv.DictReader(handle))
        value = float(row.get("scene_aligned_voxel_iou_mean", "nan"))
        skipped = str(row.get("skip_voxel_iou", "")).strip().lower() in {"1", "true", "yes"}
        if skipped:
            return "skipped", value if math.isfinite(value) else None
        if not math.isfinite(value):
            return "nan_or_failed", None
        return "ok", value
    except (OSError, StopIteration, TypeError, ValueError):
        return "summary_unreadable", None


def metric_summary(dataset: str, root: Path, sample: str, model_tag: str, context: str | None) -> Path | None:
    if dataset == "BEHAVE":
        return root / "alignment_diagnostics" / "derived_metrics" / "reconstruction_human_fit_combined" / sample / model_tag / "summary.csv"
    if dataset.startswith("Physics"):
        assert context is not None
        return root / f"metrics_all_frame_yaw_umeyama_{context}" / sample / model_tag / "dynamic_reconstruction" / "summary.csv"
    if dataset == "DeformingThings4D humanoids":
        return root / "inference_part_motion" / "metrics_first_frame_fit" / sample / model_tag / "reconstruction" / "summary.csv"
    return root / "metrics_first_frame_fit" / sample / model_tag / "reconstruction" / "summary.csv"


def inspect_sequence(dataset: str, sample: str, pred_dir: Path | None, metric_path: Path | None,
                     extent_fraction: float, cube_tolerance: float, component_threshold: int,
                     largest_component_area_share_threshold: float) -> dict:
    status, iou = iou_status(metric_path)
    row = {
        "dataset": dataset,
        "sample": sample,
        "model": "",
        "prediction_dir": str(pred_dir) if pred_dir else "",
        "metric_summary": str(metric_path) if metric_path else "",
        "geometry_frames": 0,
        "object_frames": 0,
        "large_bbox_object_frame_rate": "",
        "large_bbox_frame_rate": "",
        "fragmented_frame_rate": "",
        "low_largest_component_area_share_frame_rate": "",
        "large_bbox_and_fragmented_frame_rate": "",
        "all_three_fragmentation_conditions_frame_rate": "",
        "out_of_cube_object_frame_rate": "",
        "mean_components_per_object_frame": "",
        "max_components": "",
        "large_bbox_object_frames": 0,
        "large_bbox_frames": 0,
        "fragmented_frames": 0,
        "low_largest_component_area_share_frames": 0,
        "large_bbox_and_fragmented_frames": 0,
        "all_three_fragmentation_conditions_frames": 0,
        "out_of_cube_object_frames": 0,
        "iou_status": status,
        "iou": iou if iou is not None else "",
        "geometry_parse_failures": 0,
        "prediction_missing": pred_dir is None,
    }
    if pred_dir is None:
        return row

    objects: dict[str, dict[int, Path]] = {}
    for object_dir in sorted((pred_dir / "dynamic").glob("object_*")):
        frames = {}
        for path in object_dir.glob("frame_*.glb"):
            match = FRAME_RE.search(path.name)
            if match:
                frames[int(match.group(1))] = path
        if frames:
            objects[object_dir.name] = frames

    frame_ids = sorted({frame for frames in objects.values() for frame in frames})
    if not frame_ids:
        row["prediction_missing"] = True
        return row

    components: list[int] = []
    total_object_frames = 0
    large_bbox_object_frames = out_of_cube_object_frames = 0
    large_bbox_frames = fragmented_frames = joint_frames = any_geometry_frames = valid_frames = 0
    low_largest_share_frames = all_three_frames = 0
    parse_failures = 0
    for frame_id in frame_ids:
        frame_bounds: dict[str, np.ndarray] = {}
        frame_components: dict[str, int] = {}
        frame_largest_area_share: dict[str, float | None] = {}
        for object_id, frame_map in objects.items():
            path = frame_map.get(frame_id)
            if path is None:
                continue
            try:
                bounds, count, largest_area_share = inspect_glb(path)
            except Exception:
                parse_failures += 1
                continue
            frame_bounds[object_id] = bounds
            frame_components[object_id] = count
            frame_largest_area_share[object_id] = largest_area_share
        if not frame_bounds:
            continue
        valid_frames += 1
        components.extend(frame_components.values())
        frame_large_bbox = frame_fragmented = frame_joint = frame_low_largest_share = frame_all_three = False
        for object_id, bounds in frame_bounds.items():
            total_object_frames += 1
            extent = bounds[1] - bounds[0]
            # [-1,1] has length 2 on each axis, so 80% corresponds to 1.6.
            large_bbox = bool(np.all(extent >= (2.0 * extent_fraction)))
            out_of_cube = bool(
                np.any(bounds[0] < -1.0 - cube_tolerance)
                or np.any(bounds[1] > 1.0 + cube_tolerance)
            )
            fragmented = frame_components[object_id] > component_threshold
            largest_share = frame_largest_area_share[object_id]
            low_largest_share = (largest_share is not None
                                 and largest_share < largest_component_area_share_threshold)
            large_bbox_object_frames += int(large_bbox)
            out_of_cube_object_frames += int(out_of_cube)
            frame_large_bbox = frame_large_bbox or large_bbox
            frame_fragmented = frame_fragmented or fragmented
            frame_joint = frame_joint or (large_bbox and fragmented)
            frame_low_largest_share = frame_low_largest_share or low_largest_share
            frame_all_three = frame_all_three or (large_bbox and fragmented and low_largest_share)
        large_bbox_frames += int(frame_large_bbox)
        fragmented_frames += int(frame_fragmented)
        joint_frames += int(frame_joint)
        low_largest_share_frames += int(frame_low_largest_share)
        all_three_frames += int(frame_all_three)
        any_geometry_frames += int(frame_large_bbox or frame_fragmented)

    row.update({
        "geometry_frames": valid_frames,
        "object_frames": total_object_frames,
        "large_bbox_object_frame_rate": large_bbox_object_frames / total_object_frames if total_object_frames else "",
        "large_bbox_frame_rate": large_bbox_frames / valid_frames if valid_frames else "",
        "fragmented_frame_rate": fragmented_frames / valid_frames if valid_frames else "",
        "low_largest_component_area_share_frame_rate": low_largest_share_frames / valid_frames if valid_frames else "",
        "large_bbox_and_fragmented_frame_rate": joint_frames / valid_frames if valid_frames else "",
        "all_three_fragmentation_conditions_frame_rate": all_three_frames / valid_frames if valid_frames else "",
        "out_of_cube_object_frame_rate": out_of_cube_object_frames / total_object_frames if total_object_frames else "",
        "mean_components_per_object_frame": statistics.mean(components) if components else "",
        "max_components": max(components) if components else "",
        "large_bbox_object_frames": large_bbox_object_frames,
        "large_bbox_frames": large_bbox_frames,
        "fragmented_frames": fragmented_frames,
        "low_largest_component_area_share_frames": low_largest_share_frames,
        "large_bbox_and_fragmented_frames": joint_frames,
        "all_three_fragmentation_conditions_frames": all_three_frames,
        "out_of_cube_object_frames": out_of_cube_object_frames,
        "any_geometry_explosion_frame_rate": any_geometry_frames / valid_frames if valid_frames else "",
        "geometry_parse_failures": parse_failures,
    })
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], group: str, label: str) -> dict:
    result = {"group": group, "model": label, "sequences": len(rows)}
    elapsed = [float(row["sequence_elapsed_seconds"]) for row in rows
               if row.get("sequence_elapsed_seconds", "") != ""]
    result["sequence_elapsed_seconds_macro_mean"] = statistics.mean(elapsed) if elapsed else ""
    result["sequence_elapsed_sequences_with_time"] = len(elapsed)
    for name in ("large_bbox_object_frame_rate", "large_bbox_frame_rate", "fragmented_frame_rate",
                 "low_largest_component_area_share_frame_rate", "large_bbox_and_fragmented_frame_rate",
                 "all_three_fragmentation_conditions_frame_rate", "out_of_cube_object_frame_rate",
                 "any_geometry_explosion_frame_rate", "mean_components_per_object_frame"):
        values = [float(row[name]) for row in rows if row[name] != ""]
        result[name + "_macro_mean"] = statistics.mean(values) if values else ""
        result[name + "_sequences_with_data"] = len(values)
    for status in ("ok", "skipped", "nan_or_failed", "summary_missing", "summary_unreadable"):
        result["iou_" + status] = sum(row["iou_status"] == status for row in rows)
    result["prediction_missing"] = sum(bool(row["prediction_missing"]) for row in rows)
    result["geometry_parse_failures"] = sum(int(row["geometry_parse_failures"]) for row in rows)
    return result


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.physics_manifest.read_text())
    physics_general = list(manifest["physics_eval"])
    physics_camera_all = list(manifest["physics_eval_camera_fit_v2"])
    if len(physics_general) != 13 or len(physics_camera_all) != 50:
        raise SystemExit(
            f"Expected the 13+50 evaluated Physics manifest, got "
            f"{len(physics_general)}+{len(physics_camera_all)} from {args.physics_manifest}"
        )
    if not PHYSICS_UNSUCCESSFUL_SHARED_CASES.issubset(set(physics_camera_all)):
        raise SystemExit("One or more documented unsuccessful Physics cases are absent from the manifest")
    physics_camera = [sample for sample in physics_camera_all if sample not in PHYSICS_UNSUCCESSFUL_SHARED_CASES]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    dataset_samples: list[tuple[str, Path, list[str], str]] = []
    behave_samples = list(BEHAVE_SHARED_SAMPLES)
    dataset_samples.append(("BEHAVE", args.behave_root, behave_samples, "behave"))
    # The shared successful set is 13 General + 47 camera-fit sequences,
    # excluding the invalid yaw case and two non-finite-IoU cases.
    dataset_samples.append(("Physics General (13 shared cases)", args.physics_root,
                            physics_general, "physics"))
    dataset_samples.append(("Physics camera-fit (47 shared cases)", args.physics_camera_root,
                            physics_camera, "physics"))
    animal_samples = sorted(path.name for path in (args.animals_root / "predictions").iterdir() if path.is_dir())
    dataset_samples.append(("DeformingThings4D animals", args.animals_root, animal_samples, "animals"))
    humanoid_pred_root = args.humanoids_root / "inference_part_motion" / "predictions"
    humanoid_samples = sorted(path.name for path in humanoid_pred_root.iterdir() if path.is_dir())
    dataset_samples.append(("DeformingThings4D humanoids", args.humanoids_root, humanoid_samples, "humanoids"))

    checkpoint_rows: dict[tuple[str, str, str], dict] = {}
    checkpoint_handle = None
    if args.checkpoint_jsonl is not None:
        args.checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
        signature = {
            "behave_root": str(args.behave_root.resolve()),
            "physics_root": str(args.physics_root.resolve()),
            "physics_camera_root": str(args.physics_camera_root.resolve()),
            "animals_root": str(args.animals_root.resolve()),
            "humanoids_root": str(args.humanoids_root.resolve()),
            "box_extent_fraction": args.box_extent_fraction,
            "cube_tolerance": args.cube_tolerance,
            "component_threshold": args.component_threshold,
            "largest_component_area_share_threshold": args.largest_component_area_share_threshold,
            "metric_schema": 2,
        }
        if args.checkpoint_jsonl.exists() and args.checkpoint_jsonl.stat().st_size:
            metadata_seen = False
            with args.checkpoint_jsonl.open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if item.get("record_type") == "metadata":
                        if item.get("signature") != signature:
                            raise SystemExit("Checkpoint parameters or data roots differ from this run")
                        metadata_seen = True
                    elif item.get("record_type") == "sequence":
                        key = (item["dataset"], item["model"], item["sample"])
                        checkpoint_rows[key] = {name: value for name, value in item.items()
                                                if name != "record_type"}
            if not metadata_seen:
                raise SystemExit("Checkpoint JSONL is missing its metadata header")
        else:
            with args.checkpoint_jsonl.open("w") as handle:
                handle.write(json.dumps({"record_type": "metadata", "signature": signature}) + "\n")
        checkpoint_handle = args.checkpoint_jsonl.open("a")

    for dataset, root, samples, kind in dataset_samples:
        print(f"Scanning {dataset}: {len(samples)} sequence directories", flush=True)
        for display, aliases in MODELS.items():
            model_rows = []
            for sample in samples:
                checkpoint_key = (dataset, display, sample)
                if checkpoint_key in checkpoint_rows:
                    row = checkpoint_rows[checkpoint_key]
                    model_rows.append(row)
                    all_rows.append(row)
                    print(f"Reused checkpoint {dataset} | {display} | {sample}", flush=True)
                    continue
                sequence_start = time.monotonic()
                context = physics_context(root, sample) if kind == "physics" else None
                if kind == "behave":
                    parent = root / "rendered" / "predictions" / sample
                elif kind == "physics":
                    pred_root_name = "inference_4models_static_context" if context == "static" else "inference_4models"
                    parent = root / pred_root_name / "predictions" / sample
                elif kind == "humanoids":
                    parent = root / "inference_part_motion" / "predictions" / sample
                else:
                    parent = root / "predictions" / sample
                model_tag, pred_dir = discover_model_dir(parent, aliases)
                metrics = metric_summary(dataset, root, sample, model_tag, context)
                row = inspect_sequence(dataset, sample, pred_dir, metrics, args.box_extent_fraction,
                                       args.cube_tolerance, args.component_threshold,
                                       args.largest_component_area_share_threshold)
                row["sequence_elapsed_seconds"] = round(time.monotonic() - sequence_start, 3)
                row["model"] = display
                model_rows.append(row)
                all_rows.append(row)
                if checkpoint_handle is not None:
                    checkpoint_handle.write(json.dumps({"record_type": "sequence", **row}) + "\n")
                    checkpoint_handle.flush()
                print(f"Completed {dataset} | {display} | {sample} in {row['sequence_elapsed_seconds']:.1f}s",
                      flush=True)

    if checkpoint_handle is not None:
        checkpoint_handle.close()

    detail_path = args.output_dir / "sequence_metrics.csv"
    write_csv(detail_path, all_rows)
    summaries = []
    for dataset, *_ in dataset_samples:
        for model in MODELS:
            subset = [row for row in all_rows if row["dataset"] == dataset and row["model"] == model]
            summaries.append(summarize(subset, dataset, model))
    combined_groups = (
        ("Physics combined (60 shared successful cases)",
         ("Physics General (13 shared cases)", "Physics camera-fit (47 shared cases)")),
        ("All evaluation datasets combined", tuple(d[0] for d in dataset_samples)),
    )
    for group, datasets in combined_groups:
        for model in MODELS:
            subset = [row for row in all_rows if row["dataset"] in datasets and row["model"] == model]
            summaries.append(summarize(subset, group, model))
    summary_path = args.output_dir / "summary_by_dataset_model.csv"
    write_csv(summary_path, summaries)

    print("\nSequence-macro summary (each sequence contributes one equally weighted mean):")
    for item in summaries:
        print(
            f"{item['group']} | {item['model']}: n={item['sequences']}; "
            f"object spans >={args.box_extent_fraction:.0%} per axis={format_rate(item['large_bbox_object_frame_rate_macro_mean'])}; "
            f">{args.component_threshold} components={format_rate(item['fragmented_frame_rate_macro_mean'])}; "
            f"largest component area share <{args.largest_component_area_share_threshold:.0%}={format_rate(item['low_largest_component_area_share_frame_rate_macro_mean'])}; "
            f"both on same object={format_rate(item['large_bbox_and_fragmented_frame_rate_macro_mean'])}; "
            f"all three on same object={format_rate(item['all_three_fragmentation_conditions_frame_rate_macro_mean'])}; "
            f"outside [-1,1]^3={format_rate(item['out_of_cube_object_frame_rate_macro_mean'])}; "
            f"mean components/frame={format_float(item['mean_components_per_object_frame_macro_mean'])}; "
            f"IoU skipped/NaN/missing={item['iou_skipped']}/{item['iou_nan_or_failed']}/{item['iou_summary_missing']}; "
            f"prediction missing={item['prediction_missing']}"
        )
    print(f"Detailed sequence rows: {detail_path}")
    print(f"Summary CSV: {summary_path}")


def format_float(value) -> str:
    if value == "":
        return "NA"
    return f"{float(value):.4f}"


def format_rate(value) -> str:
    if value == "":
        return "NA"
    return f"{100.0 * float(value):.2f}%"


if __name__ == "__main__":
    main()
