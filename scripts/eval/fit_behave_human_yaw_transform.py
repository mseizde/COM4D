#!/usr/bin/env python3
"""Fit one fixed-scale yaw + translation transform from a BEHAVE human track."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.evaluate_reconstruction import (  # noqa: E402
    collect_object_center_pairs,
    dynamic_object_paths,
)
from src.utils.metric_utils import similarity_transform_umeyama  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track", default="object_000")
    parser.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    args = parser.parse_args()

    pred_tracks = dynamic_object_paths(args.pred_dir.expanduser().resolve())
    gt_tracks = dynamic_object_paths(args.gt_dir.expanduser().resolve())
    if args.track not in pred_tracks or args.track not in gt_tracks:
        raise SystemExit(
            f"Track {args.track!r} must exist in both prediction and GT; "
            f"pred={sorted(pred_tracks)}, gt={sorted(gt_tracks)}"
        )

    pred_points, gt_points = collect_object_center_pairs(
        pred_tracks,
        gt_tracks,
        assignment={args.track: args.track},
        center_method="vertex_centroid",
    )
    if len(pred_points) < 2:
        raise SystemExit(f"Need at least two paired frames for {args.track}; found {len(pred_points)}")

    # Known scale fixes the fit to one global yaw rotation and translation.
    transform = similarity_transform_umeyama(
        pred_points, gt_points, known_scale=True, yaw_only=True, up_axis=args.up_axis
    )
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise SystemExit("Fitted transform is not a finite 4x4 matrix")

    payload = {
        "summary": {
            "alignment": "human_trajectory_yaw_translation_fixed_scale",
            "alignment_source": "object_center_tracks",
            "alignment_scope": f"{args.track}_only",
            "alignment_up_axis": args.up_axis,
            "alignment_num_points": int(len(pred_points)),
            "alignment_scale": 1.0,
            "pred_to_gt_transform": transform.tolist(),
        },
        "pred_dir": str(args.pred_dir.expanduser().resolve()),
        "gt_dir": str(args.gt_dir.expanduser().resolve()),
        "track": args.track,
        "fit": "one global yaw rotation and translation across paired frames; scale fixed to 1",
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(pred_points)}-frame human-only transform to {output}")


if __name__ == "__main__":
    main()
