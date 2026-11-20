#!/usr/bin/env python3
"""Export per-frame predictions after their independent object ICP fits for GIF rendering."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh

from evaluate_reconstruction import dynamic_object_paths
from src.utils.metric_utils import load_mesh_or_scene, scene_to_single_mesh, up_axis_conversion


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--icp-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True, help="Render export root; writes dynamic/dynamic_scene_frame_*.glb.")
    ap.add_argument("--pred-up-axis", choices=("x", "y", "z"), default="y")
    ap.add_argument("--gt-up-axis", choices=("x", "y", "z"), default="z")
    args = ap.parse_args()

    tracks = dynamic_object_paths(args.pred_dir)
    with args.icp_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_frame: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_frame.setdefault(int(row["frame"]), []).append(row)
    basis4 = np.eye(4, dtype=np.float64)
    basis4[:3, :3] = up_axis_conversion(args.pred_up_axis, args.gt_up_axis)
    dynamic_dir = args.output_dir / "dynamic"
    dynamic_dir.mkdir(parents=True, exist_ok=True)

    for frame, frame_rows in sorted(by_frame.items()):
        scene = trimesh.Scene()
        for row in frame_rows:
            object_id = row["pred_object"]
            if object_id not in tracks or frame not in tracks[object_id]:
                continue
            mesh = scene_to_single_mesh(load_mesh_or_scene(tracks[object_id][frame])).copy()
            icp_transform = np.asarray(json.loads(row["icp_transform"]), dtype=np.float64)
            mesh.apply_transform(icp_transform @ basis4)
            scene.add_geometry(mesh, geom_name=object_id)
        if not scene.geometry:
            continue
        target = dynamic_dir / f"dynamic_scene_frame_{frame:04d}.glb"
        scene.export(target)

    # The frame meshes are already in GT coordinates after per-object ICP.
    # Identity alignment prevents the shared-sequence renderer from fitting again.
    identity_path = args.output_dir / "alignment_identity.json"
    identity_path.write_text(json.dumps({"pred_to_gt_transform": np.eye(4).tolist()}, indent=2) + "\n")
    print(f"Prepared {len(by_frame)} ICP-fitted frame scenes under {dynamic_dir}")
    print(f"Identity render alignment: {identity_path}")


if __name__ == "__main__":
    main()
