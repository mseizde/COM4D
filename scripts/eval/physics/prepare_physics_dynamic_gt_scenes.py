#!/usr/bin/env python3
"""Write dynamic-only per-frame GT scene GLBs for physics evaluation.

The raw mode writes geometry in the original GT coordinates for reconstruction
metrics. With --fit-json, it applies the saved overlay ground_truth_transform
and writes scenes suitable for saved-transform trajectory metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def dynamic_names(metadata: dict) -> list[str]:
    objects = metadata.get("objects", {})
    order = metadata.get("render_objects", list(objects))
    names = [
        name for name in order
        if isinstance(name, str)
        and isinstance(objects.get(name), dict)
        and bool(objects[name].get("dynamic", name.startswith("ball_")))
    ]
    if names:
        return names
    return [name for name in order if isinstance(name, str) and name.startswith("ball_")]


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError(f"No usable mesh geometry in {path}")
    # These evaluation GLBs need geometry only. Dropping embedded source
    # textures keeps transformed GT exports small and fast.
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        face_colors=np.tile(np.asarray([180, 180, 180, 255], dtype=np.uint8), (len(mesh.faces), 1)),
    )
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gt-tracks", type=Path, required=True, help="geometry_gt_tracks/<sample>")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-json", type=Path, help="Apply this sidecar's ground_truth_transform.")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--check-tracks-only", action="store_true")
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    names = dynamic_names(metadata)
    if not names:
        raise SystemExit(f"No dynamic objects found in {args.metadata}")
    dynamic_root = args.gt_tracks / "dynamic"
    track_paths: list[tuple[str, dict[int, Path]]] = []
    for index, name in enumerate(names):
        directory = dynamic_root / name
        frames = {
            int(path.stem.removeprefix("frame_")): path
            for path in directory.glob("frame_*.glb")
        } if directory.is_dir() else {}
        missing = sorted(set(range(args.frames)) - set(frames))
        if missing:
            raise SystemExit(f"Incomplete GT track {directory}; missing frames {missing[:8]}")
        track_paths.append((f"object_{index:03d}", frames))

    if args.check_tracks_only:
        print(f"Complete dynamic GT tracks: {len(track_paths)} object(s), {args.frames} frames")
        return

    transform = np.eye(4, dtype=np.float64)
    if args.fit_json:
        payload = json.loads(args.fit_json.read_text(encoding="utf-8"))
        transform = np.asarray(payload["ground_truth_transform"], dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise SystemExit(f"Invalid ground_truth_transform in {args.fit_json}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(args.frames):
        scene = trimesh.Scene()
        for object_id, frames in track_paths:
            mesh = load_mesh(frames[frame])
            if args.fit_json:
                mesh.apply_transform(transform)
            scene.add_geometry(mesh, geom_name=object_id, node_name=object_id)
        scene.export(args.output_dir / f"frame_{frame:04d}.glb")
    print(f"Wrote {args.frames} dynamic-only GT scenes to {args.output_dir}")


if __name__ == "__main__":
    main()
