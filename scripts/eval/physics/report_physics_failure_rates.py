#!/usr/bin/env python3
"""Report sequence-level completeness of the thesis Physics metrics."""

import csv
import json
import math
import sys
from pathlib import Path


if len(sys.argv) != 5:
    raise SystemExit(f"Usage: {sys.argv[0]} MANIFEST MODEL_TAG PHYSICS_ROOT CAMERA_FIT_ROOT")

manifest_path, model, physics_root, camera_root = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())


def read_row(path):
    try:
        with path.open(newline="") as handle:
            return next(csv.DictReader(handle))
    except (OSError, StopIteration):
        return None


def finite(row, field):
    try:
        return math.isfinite(float(row[field]))
    except (TypeError, ValueError, KeyError):
        return False


def audit(dataset, root, ids):
    counts = {key: 0 for key in ("complete", "alignment", "prediction", "metrics", "iou")}
    details = {key: [] for key in counts if key != "complete"}
    records = []
    for sample in ids:
        metadata_path = root / "gt_raw" / sample / "physics_metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text())
            objects = metadata.get("objects", {})
            render_objects = metadata.get("render_objects", list(objects))
            has_static = any(
                name != "floor" and name in objects and isinstance(objects[name], dict)
                and not bool(objects[name].get("dynamic", str(name).startswith("ball_")))
                for name in render_objects
            )
        except (OSError, ValueError, TypeError):
            counts["metrics"] += 1
            details["metrics"].append(f"{sample}(missing metadata)")
            records.append((sample, False, "metrics"))
            continue

        is_gso = any(
            isinstance(spec, dict)
            and isinstance(spec.get("asset_metadata"), dict)
            and spec["asset_metadata"].get("source") == "kubric_gso"
            for spec in objects.values()
        )

        context = "static" if has_static else "standard"
        pred_root = root / ("inference_4models_static_context" if has_static else "inference_4models") / "predictions" / sample / model
        dynamic = list((pred_root / "dynamic").glob("object_*/frame_*.glb")) if (pred_root / "dynamic").is_dir() else []
        if not dynamic:
            counts["prediction"] += 1
            details["prediction"].append(sample)
            records.append((sample, is_gso, "prediction"))
            continue

        result = root / f"metrics_all_frame_yaw_umeyama_{context}" / sample / model
        trajectory_dir = result / "trajectory"
        traj = read_row(trajectory_dir / "summary.csv")
        reconstruction = read_row(result / "dynamic_reconstruction" / "summary.csv")
        try:
            payload = json.loads((trajectory_dir / "metrics.json").read_text())
            summary = payload.get("summary", payload)
            scale = float(summary["trajectory_alignment_scale"])
            valid_alignment = math.isfinite(scale) and scale > 0
        except (OSError, ValueError, KeyError, TypeError):
            valid_alignment = None

        if not valid_alignment:
            counts["alignment"] += 1
            details["alignment"].append(sample)
            records.append((sample, is_gso, "alignment"))
            continue

        cd = finite(reconstruction, "scene_aligned_chamfer_distance_mean") if reconstruction else False
        score = finite(reconstruction, "scene_aligned_f_score_mean") if reconstruction else False
        iou = finite(reconstruction, "scene_aligned_voxel_iou_mean") if reconstruction else False
        fd = finite(traj, "trajectory_discrete_frechet_aligned_mean") if traj else False
        if cd and score and fd and iou:
            counts["complete"] += 1
            records.append((sample, is_gso, "complete"))
        elif cd and score and fd and not iou:
            counts["iou"] += 1
            details["iou"].append(sample)
            records.append((sample, is_gso, "iou"))
        else:
            counts["metrics"] += 1
            details["metrics"].append(sample)
            records.append((sample, is_gso, "metrics"))

    total = len(ids)
    incomplete = total - counts["complete"]
    pct = (100.0 * incomplete / total) if total else float("nan")
    print(f"{dataset}: {counts['complete']}/{total} complete; {incomplete}/{total} incomplete ({pct:.1f}%)")
    print(
        "  incomplete breakdown: "
        f"alignment={counts['alignment']}, prediction/missing output={counts['prediction']}, "
        f"metric failure/missing metrics={counts['metrics']}, IoU-only missing={counts['iou']}"
    )
    for key, label in (("alignment", "alignment"), ("prediction", "prediction"), ("metrics", "metrics"), ("iou", "IoU")):
        if details[key]:
            print(f"  {label}: {', '.join(details[key])}")
    return records


records = audit("General Physics", physics_root, manifest["physics_eval"])
records += audit("Kubric/GSO benchmark subset", camera_root, manifest["physics_eval_camera_fit_v2"])
print("GSO provenance split (asset_metadata.source=kubric_gso):")
for label, is_gso in (("GSO assets", True), ("Other Physics", False)):
    subset = [status for _, flag, status in records if flag is is_gso]
    failed = sum(status != "complete" for status in subset)
    rate = 100.0 * failed / len(subset) if subset else float("nan")
    print(
        f"  {label}: {len(subset) - failed}/{len(subset)} complete; "
        f"{failed}/{len(subset)} incomplete ({rate:.1f}%)"
    )
    for status in ("alignment", "prediction", "metrics", "iou"):
        n = subset.count(status)
        if n:
            print(f"    {status}: {n}")
