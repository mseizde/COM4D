#!/usr/bin/env python3
"""Place per-object SAM3D predictions into one named first-frame scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

GLB_TO_SAM = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    qnorm = np.linalg.norm([w, x, y, z])
    if not np.isfinite(qnorm) or qnorm < 1e-12:
        raise ValueError(f"Invalid SAM3D quaternion: {q}")
    w, x, y, z = np.asarray([w, x, y, z]) / qnorm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    samples = json.loads(args.manifest.read_text())["samples"]
    out_scene = trimesh.Scene()
    metadata = {"sample": args.sample, "frame_index": 0, "variant": "internal_raw",
                "seed": args.seed, "objects": []}
    for sample in samples:
        obj = str(sample["id"])
        pred_dir = args.predictions / obj / "internal_raw" / f"seed_{args.seed}"
        mesh_path, pose_path = pred_dir / "mesh.glb", pred_dir / "prediction.json"
        if not mesh_path.is_file() or not pose_path.is_file():
            raise FileNotFoundError(f"Missing SAM3D output for {obj}: {pred_dir}")
        pose = json.loads(pose_path.read_text())
        src = trimesh.load(mesh_path, force="scene", process=False)
        vertices, faces, colors = [], [], []
        offset = 0
        for node in list(src.graph.nodes_geometry):
            transform, geom_name = src.graph.get(node)
            mesh = src.geometry[geom_name].copy()
            mesh.apply_transform(transform)
            vertices.append(mesh.vertices)
            faces.append(mesh.faces + offset)
            if mesh.visual.kind == "vertex" and len(mesh.visual.vertex_colors) == len(mesh.vertices):
                colors.append(mesh.visual.vertex_colors)
            offset += len(mesh.vertices)
        mesh = trimesh.Trimesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces),
                               process=False)
        if colors and sum(len(c) for c in colors) == len(mesh.vertices):
            mesh.visual.vertex_colors = np.concatenate(colors)
        rot = quaternion_matrix(pose["rotation_wxyz"])
        scale = np.asarray(pose["scale"], dtype=np.float64).reshape(3)
        trans = np.asarray(pose["translation"], dtype=np.float64).reshape(3)
        # Same local GLB -> SAM camera pose convention used by the audit renderer.
        mesh.vertices = mesh.vertices @ (rot.T @ np.diag(scale) @ GLB_TO_SAM).T + trans
        mesh.fix_normals()
        out_scene.add_geometry(mesh, geom_name=obj, node_name=obj)
        metadata["objects"].append({
            "object_id": obj, "source_mesh": str(mesh_path.resolve()),
            "pose_source": "prediction.json", "rotation_wxyz": pose["rotation_wxyz"],
            "translation_camera_xyz": pose["translation"], "scale_xyz": pose["scale"],
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "sam3d_first_frame_camera_space.glb"
    out_scene.export(out_path)
    metadata["coordinate_convention"] = (
        "SAM3D PyTorch3D camera space; independently placed object predictions from shared RGB and masks.")
    metadata["transform_formula"] = "v_camera = (R.T @ diag(scale) @ GLB_TO_SAM) v_local + translation"
    (args.output_dir / "scene_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {out_path} with {len(metadata['objects'])} named objects")


if __name__ == "__main__":
    main()
