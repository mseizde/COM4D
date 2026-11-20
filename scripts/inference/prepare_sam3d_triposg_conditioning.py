#!/usr/bin/env python3
"""Prepare a placed SAM3D scene as COM4D/TripoSG surface conditioning.

SAM3D's saved placed scene is in a PyTorch3D camera frame (+X left, +Y up,
+Z forward into the scene). This utility maps it to COM4D's right-handed Y-up
camera/world basis with diag(-1, 1, -1), a 180-degree rotation about Y. It
then applies one shared center/scale transform to the complete scene.
Per-object surface samples retain their relative placement and scale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh


DEFAULT_OBJECT_ORDER = [
    "human",
    "organizer_medium",
    "woven_basket",
    "shelf",
    "vacuum_flask",
    "vase",
    "wash_tub",
]
SAM_TO_COM4D_BASIS = np.diag([-1.0, 1.0, -1.0, 1.0])


def load_named_meshes(path: Path, object_order: list[str]) -> dict[str, trimesh.Trimesh]:
    scene = trimesh.load(path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)
    available = set(scene.graph.nodes_geometry)
    missing = [name for name in object_order if name not in available]
    if missing:
        raise ValueError(f"Missing named objects in {path}: {missing}; available={sorted(available)}")
    result = {}
    for name in object_order:
        transform, geometry_name = scene.graph.get(name)
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        if not len(mesh.vertices) or not len(mesh.faces):
            raise ValueError(f"Empty mesh for {name} in {path}")
        # Match the repository's SAM/PyTorch3D -> Blender/COM4D camera basis.
        # This is a proper 180-degree rotation about Y (determinant +1), not a mirror.
        mesh.apply_transform(SAM_TO_COM4D_BASIS)
        mesh.fix_normals()
        result[name] = mesh
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-glb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=204800)
    parser.add_argument("--target-max-extent", type=float, default=1.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-weights-dir", type=Path, required=True)
    parser.add_argument("--num-tokens", type=int, default=1024)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--object-order", default=",".join(DEFAULT_OBJECT_ORDER),
                        help="Comma-separated scene node names, dynamic first then static.")
    parser.add_argument("--dynamic-count", type=int, default=3,
                        help="Number of leading object-order entries that are dynamic.")
    args = parser.parse_args()
    if args.num_points <= 0 or args.target_max_extent <= 0:
        parser.error("--num-points and --target-max-extent must be positive")

    object_order = [name.strip() for name in args.object_order.split(",") if name.strip()]
    if not object_order or len(set(object_order)) != len(object_order):
        parser.error("--object-order must contain unique comma-separated node names")
    if args.dynamic_count < 1 or args.dynamic_count >= len(object_order):
        parser.error("--dynamic-count must leave at least one dynamic and one static object")
    dynamic_objects = object_order[:args.dynamic_count]
    static_objects = object_order[args.dynamic_count:]
    meshes = load_named_meshes(args.scene_glb, object_order)
    bounds = np.stack([mesh.bounds for mesh in meshes.values()])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    center = (lo + hi) / 2.0
    extent = hi - lo
    max_extent = float(extent.max())
    if not np.isfinite(max_extent) or max_extent <= 0:
        raise ValueError(f"Invalid combined scene bounds: {lo} .. {hi}")
    scale = args.target_max_extent / max_extent

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    converted_scene = trimesh.Scene()
    parts = []
    np.random.seed(args.seed)
    for name in object_order:
        mesh = meshes[name]
        mesh.apply_translation(-center)
        mesh.apply_scale(scale)
        converted_scene.add_geometry(mesh, geom_name=name, node_name=name)
        points, face_indices = trimesh.sample.sample_surface(mesh, args.num_points)
        normals = mesh.face_normals[face_indices]
        parts.append({
            "name": name,
            "surface_points": points.astype(np.float32),
            "surface_normals": normals.astype(np.float32),
        })

    converted_mesh_path = output_dir / "sam3d_first_frame_triposg_scene.glb"
    surface_path = output_dir / "sam3d_first_frame_surfaces.npy"
    converted_scene.export(converted_mesh_path)
    np.save(surface_path, {"parts": parts}, allow_pickle=True)
    metadata = {
        "source_scene_glb": str(args.scene_glb.resolve()),
        "converted_scene_glb": str(converted_mesh_path.resolve()),
        "surface_path": str(surface_path.resolve()),
        "source_frame": 0,
        "coordinate_conversion": "SAM/PyTorch3D camera to COM4D/TripoSG Y-up camera frame: diag(-1,1,-1), 180-degree rotation about Y",
        "basis_matrix_4x4": SAM_TO_COM4D_BASIS.tolist(),
        "shared_normalization": {
            "method": "combined placed-scene AABB center to origin, shared uniform scale",
            "source_center_xyz_after_x_reflection": center.tolist(),
            "source_extent_xyz": extent.tolist(),
            "target_max_extent": args.target_max_extent,
            "scale_factor": scale,
        },
        "object_order": object_order,
        "dynamic_objects": dynamic_objects,
        "static_objects": static_objects,
        "surface_points_per_object": args.num_points,
        "surface_fields": ["x", "y", "z", "normal_x", "normal_y", "normal_z"],
        "seed": args.seed,
        "note": "No per-object recentering or scaling; shared transform preserves SAM3D relative placements and object size ratios.",
    }
    (output_dir / "conditioning_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {surface_path} with {len(parts)} parts x {args.num_points} points")
    print(f"Wrote {converted_mesh_path}; combined bounds={converted_scene.bounds.tolist()}")

    # Persist the exact encoded arrays so inference can consume them without
    # re-encoding the surfaces once for every transformer checkpoint.
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from src.inference_com4d import _encode_gt_initial_dynamic_latents
    from src.models.autoencoders import TripoSGVAEModel

    device = torch.device(args.device)
    vae = TripoSGVAEModel.from_pretrained(args.base_weights_dir, subfolder="vae")
    vae = vae.to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    with torch.inference_mode():
        dynamic_latents = _encode_gt_initial_dynamic_latents(
            vae,
            surface_path,
            ",".join(str(i) for i in range(len(dynamic_objects))),
            num_tokens=args.num_tokens,
            device=device,
            dtype=torch.float16,
            seed=args.seed,
            num_surface_points=args.num_points,
        )
        static_latents = _encode_gt_initial_dynamic_latents(
            vae,
            surface_path,
            ",".join(str(i) for i in range(len(dynamic_objects), len(object_order))),
            num_tokens=args.num_tokens,
            device=device,
            dtype=torch.float16,
            seed=args.seed,
            num_surface_points=args.num_points,
        )
    dynamic_path = output_dir / "sam3d_initial_dynamic_latents.npy"
    static_path = output_dir / "sam3d_static_context_latents.npy"
    np.save(dynamic_path, dynamic_latents.float().cpu().numpy().astype(np.float16))
    np.save(static_path, static_latents.float().cpu().numpy().astype(np.float16))
    metadata["vae"] = {
        "base_weights_dir": str(args.base_weights_dir.resolve()),
        "num_tokens": args.num_tokens,
        "latent_shape_dynamic": list(dynamic_latents.shape),
        "latent_shape_static": list(static_latents.shape),
        "dynamic_latents_path": str(dynamic_path.resolve()),
        "static_context_latents_path": str(static_path.resolve()),
        "dtype": "float16",
        "seed": args.seed,
    }
    (output_dir / "conditioning_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote dynamic latents {dynamic_path} shape={tuple(dynamic_latents.shape)}")
    print(f"Wrote static context latents {static_path} shape={tuple(static_latents.shape)}")


if __name__ == "__main__":
    main()
