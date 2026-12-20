#!/usr/bin/env python3
"""Build dynamic-only scene GLBs from per-object prediction tracks.

Physics predictions with --scene-num-parts > 0 export each dynamic track under
``dynamic/object_*/`` and also put static context into ``dynamic_scene_frame``.
This helper creates framewise composites from only the dynamic object tracks,
so the existing dynamic-only reconstruction metrics remain apples-to-apples.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import trimesh


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            mesh for mesh in loaded.dump(concatenate=False)
            if isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) and len(mesh.faces)
        ]
        if not meshes:
            raise ValueError(f"No mesh geometry in {path}")
        return trimesh.util.concatenate(meshes)
    if isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) and len(loaded.faces):
        return loaded
    raise ValueError(f"Unsupported or empty geometry in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=48)
    args = parser.parse_args()
    pred_root = args.prediction_dir.expanduser().resolve() / "dynamic"
    output_root = args.output_dir.expanduser().resolve() / "dynamic"
    tracks = sorted(path for path in pred_root.glob("object_*") if path.is_dir())
    if not tracks:
        raise FileNotFoundError(f"No dynamic object tracks under {pred_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    written = 0
    for frame in range(args.frames):
        frame_id = f"{frame:03d}"
        meshes = []
        for track in tracks:
            path = track / f"frame_{frame_id}.glb"
            if not path.is_file():
                print(f"Skipping missing prediction frame {track.name}/{frame_id}: {path}")
                continue
            try:
                meshes.append(load_mesh(path))
            except Exception as exc:
                print(f"Skipping unusable prediction track {track.name} at frame {frame}: {exc}")
        if not meshes:
            print(f"Skipping dynamic scene frame {frame}: no prediction track has usable geometry")
            stale_path = output_root / f"dynamic_scene_frame_{frame_id}.glb"
            if stale_path.exists():
                stale_path.unlink()
            continue
        merged = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        merged.export(output_root / f"dynamic_scene_frame_{frame_id}.glb")
        written += 1
    if not written:
        raise ValueError(f"No dynamic prediction frames with usable geometry under {pred_root}")
    print(f"Wrote {written} dynamic-only scene frames to {output_root} (requested {args.frames})")


if __name__ == "__main__":
    main()
