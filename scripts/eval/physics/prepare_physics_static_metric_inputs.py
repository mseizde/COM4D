#!/usr/bin/env python3
"""Prepare per-object static GT and prediction meshes for separate metrics.

The current static-context physics cases use metadata-defined box objects.
Ground-truth boxes are built in the source Z-up frame, posed at frame 0, and
converted to the same Y-up GLB coordinates as the exported dynamic GT tracks.
Predicted scene parts are copied as individual per-object metric inputs. The
first-frame fit is applied later by evaluate_reconstruction, consistently with
the dynamic metric protocol.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def static_object_names(metadata: dict) -> list[str]:
    objects = metadata.get("objects", {})
    order = metadata.get("render_objects", list(objects))
    return [
        name for name in order
        if name != "floor" and name in objects and isinstance(objects[name], dict)
        and not bool(objects[name].get("dynamic", str(name).startswith("ball_")))
    ]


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


def metadata_static_mesh(spec: dict) -> trimesh.Trimesh:
    """Build static GT geometry using the same primitive definitions as eval."""
    kind = str(spec.get("type", "")).lower()
    if kind in {"box", "cube", "cuboid"}:
        size = spec.get("size")
        if size is None and spec.get("half_extents") is not None:
            size = [2.0 * float(x) for x in spec["half_extents"]]
        if size is None:
            raise ValueError("Missing box size/half_extents")
        return trimesh.creation.box(extents=np.asarray(size, dtype=np.float64))
    if kind in {"triangular_ramp", "ramp"}:
        length, width, height = (float(v) for v in spec.get("size", [1.5, 0.8, 0.35]))
        lx, wy = 0.5 * length, 0.5 * width
        vertices = np.asarray([
            [-lx, -wy, 0.0], [lx, -wy, 0.0], [lx, -wy, height],
            [-lx, wy, 0.0], [lx, wy, 0.0], [lx, wy, height],
        ], dtype=np.float64)
        faces = np.asarray([
            [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
            [0, 3, 5], [0, 5, 2], [0, 2, 1], [3, 4, 5],
        ], dtype=np.int64)
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if kind == "table":
        top_size = spec.get("size", [1.6, 0.9, 0.10])
        top_height = float(spec.get("top_height", 0.58))
        top_thickness = float(spec.get("top_thickness", top_size[2] if len(top_size) > 2 else 0.10))
        leg_radius = float(spec.get("leg_radius", 0.045))
        leg_count = int(spec.get("leg_count", 4))
        parts = [trimesh.creation.box(extents=[top_size[0], top_size[1], top_thickness])]
        parts[0].apply_translation([0.0, 0.0, top_height + 0.5 * top_thickness])
        leg_size = [2.0 * leg_radius, 2.0 * leg_radius, top_height]
        if leg_count == 1:
            leg_centers = [(0.0, 0.0)]
        else:
            inset_x = max(0.0, 0.5 * float(top_size[0]) - 2.5 * leg_radius)
            inset_y = max(0.0, 0.5 * float(top_size[1]) - 2.5 * leg_radius)
            leg_centers = [(sx * inset_x, sy * inset_y) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        for x, y in leg_centers:
            leg = trimesh.creation.box(extents=leg_size)
            leg.apply_translation([x, y, 0.5 * top_height])
            parts.append(leg)
        return trimesh.util.concatenate(parts)
    raise ValueError(f"Unsupported static GT primitive: {kind!r}")


def export_gt_boxes(metadata: dict, output_dir: Path) -> None:
    names = static_object_names(metadata)
    if not names:
        raise ValueError("No non-floor static objects in physics metadata")
    frames = metadata.get("frames", [])
    if not frames:
        raise ValueError("Physics metadata has no frames")
    state_map = frames[0].get("objects", {})
    zup_to_yup = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
         [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    for index, name in enumerate(names):
        spec = metadata["objects"][name]
        state = state_map.get(name, spec)
        position = state.get("position", spec.get("position", [0.0, 0.0, 0.0]))
        quat_xyzw = state.get("quaternion", spec.get("quaternion", [0.0, 0.0, 0.0, 1.0]))
        mesh = metadata_static_mesh(spec)
        pose = trimesh.transformations.quaternion_matrix(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
        )
        pose[:3, 3] = np.asarray(position, dtype=np.float64)
        mesh.apply_transform(pose)
        mesh.apply_transform(zup_to_yup)
        out = output_dir / f"object_{index:03d}" / "frame_0000.glb"
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(out)
    (output_dir / "objects.json").write_text(json.dumps({f"object_{i:03d}": n for i, n in enumerate(names)}, indent=2) + "\n")


def export_predicted_parts(metadata: dict, prediction_dir: Path, output_dir: Path) -> None:
    names = static_object_names(metadata)
    if not names:
        raise ValueError("No non-floor static objects in physics metadata")
    output_dir.mkdir(parents=True, exist_ok=True)
    available = {}
    for index, name in enumerate(names):
        path = prediction_dir / "scene" / f"scene_{index:03d}.glb"
        if not path.is_file():
            print(f"Skipping unavailable predicted static part {index} ({name}): {path}")
            continue
        try:
            mesh = load_mesh(path)
        except Exception as exc:
            print(f"Skipping unusable predicted static part {index} ({name}): {exc}")
            continue
        out = output_dir / f"object_{index:03d}" / "frame_0000.glb"
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(out)
        available[f"object_{index:03d}"] = name
    (output_dir / "objects.json").write_text(json.dumps(available, indent=2) + "\n")
    if not available:
        print(f"No usable predicted static object meshes found under {prediction_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gt-output-dir", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--prediction-output-dir", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    gt_dir = args.gt_output_dir.expanduser().resolve()
    export_gt_boxes(metadata, gt_dir)
    if args.prediction_dir is not None:
        if args.prediction_output_dir is None:
            parser.error("--prediction-output-dir is required with --prediction-dir")
        export_predicted_parts(metadata, args.prediction_dir.expanduser().resolve(), args.prediction_output_dir.expanduser().resolve())
    print(f"Prepared {len(static_object_names(metadata))} per-object static GT mesh(es) under {gt_dir}")


if __name__ == "__main__":
    main()
