#!/usr/bin/env python3
"""Per-frame, per-object rigid ICP shape metrics (pose-aligned; not pose metrics)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh

from evaluate_reconstruction import (
    dynamic_object_paths, gt_track_mesh, metadata_gt_tracks, mesh_center,
)
from src.utils.metric_utils import (
    compute_cd_and_f_score, load_mesh_or_scene, scene_to_single_mesh,
    up_axis_conversion,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--assignment-json", type=Path, help="Metrics JSON from a shared alignment run; uses its object_assignment_map.")
    ap.add_argument("--pred-up-axis", choices=("x", "y", "z"), default="y")
    ap.add_argument("--gt-up-axis", choices=("x", "y", "z"), default="y")
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--max-iterations", type=int, default=50)
    args = ap.parse_args()

    pred_tracks = dynamic_object_paths(args.pred_dir)
    gt_tracks = metadata_gt_tracks(args.gt_dir)
    if not pred_tracks or not gt_tracks:
        raise SystemExit("No dynamic predicted/GT object tracks found.")
    assignment = {obj: obj for obj in pred_tracks if obj in gt_tracks}
    if args.assignment_json:
        payload = json.loads(args.assignment_json.read_text())
        assignment = payload.get("summary", payload).get("object_assignment_map", assignment)
    basis = up_axis_conversion(args.pred_up_axis, args.gt_up_axis)
    rows = []
    for pred_id, gt_id in assignment.items():
        if pred_id not in pred_tracks or gt_id not in gt_tracks:
            continue
        for frame in sorted(set(pred_tracks[pred_id]).intersection(gt_tracks[gt_id])):
            pred = scene_to_single_mesh(load_mesh_or_scene(pred_tracks[pred_id][frame])).copy()
            pred.apply_transform(np.block([[basis, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
            gt = gt_track_mesh(gt_tracks[gt_id][frame])
            pred_points = np.asarray(pred.vertices, dtype=np.float64)
            gt_points = np.asarray(gt.vertices, dtype=np.float64)
            if not len(pred_points) or not len(gt_points):
                continue
            initial = np.eye(4)
            initial[:3, 3] = mesh_center(gt) - mesh_center(pred)
            count = min(args.samples, len(pred_points), len(gt_points))
            pred_idx = np.linspace(0, len(pred_points) - 1, count, dtype=np.int64)
            gt_idx = np.linspace(0, len(gt_points) - 1, count, dtype=np.int64)
            transform, _, cost = trimesh.registration.icp(
                pred_points[pred_idx], gt_points[gt_idx], initial=initial,
                max_iterations=args.max_iterations,
            )
            pred.apply_transform(transform)
            np.random.seed(frame)
            chamfer, f_score = compute_cd_and_f_score(
                pred, gt, num_samples=args.samples, threshold=args.threshold, metric="l2"
            )
            rows.append({
                "pred_object": pred_id, "gt_object": gt_id, "frame": frame,
                "chamfer_distance": float(chamfer), "f_score": float(f_score),
                "icp_cost": float(cost), "icp_transform": json.dumps(transform.tolist()),
            })
    if not rows:
        raise SystemExit("No matching object frames after assignment.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_frame_object_icp.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "protocol": "independent rigid ICP per object per frame; pose and trajectory errors removed",
        "pred_up_axis": args.pred_up_axis, "gt_up_axis": args.gt_up_axis,
        "threshold": args.threshold, "num_samples": args.samples,
        "num_object_frames": len(rows),
        "chamfer_distance_mean": float(np.mean([r["chamfer_distance"] for r in rows])),
        "f_score_mean": float(np.mean([r["f_score"] for r in rows])),
        "object_assignment_map": assignment,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
