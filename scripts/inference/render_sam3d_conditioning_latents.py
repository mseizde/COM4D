#!/usr/bin/env python3
"""Decode and render precomputed SAM3D TripoSG conditioning latents."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import pyrender
import torch
import trimesh
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.inference_com4d import _decode_latent_meshes_for_gif
from src.models.autoencoders import TripoSGVAEModel


OBJECTS = [
    "human",
    "organizer_medium",
    "woven_basket",
    "shelf",
    "vacuum_flask",
    "vase",
    "wash_tub",
]
PALETTE = [
    (75, 135, 190, 220),
    (220, 125, 80, 220),
    (70, 160, 125, 220),
    (185, 145, 75, 220),
    (145, 105, 175, 220),
    (75, 165, 175, 220),
    (185, 90, 120, 220),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditioning-dir", type=Path, required=True)
    parser.add_argument("--input-frame", type=Path, required=True)
    parser.add_argument("--base-weights-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--mesh-dense-depth", type=int, default=8)
    parser.add_argument("--mesh-hierarchical-depth", type=int, default=9)
    parser.add_argument("--reuse-decoded-scene", action="store_true")
    args = parser.parse_args()

    cond = args.conditioning_dir
    dynamic = np.load(cond / "sam3d_initial_dynamic_latents.npy", allow_pickle=False)
    static = np.load(cond / "sam3d_static_context_latents.npy", allow_pickle=False)
    latents_np = np.concatenate([dynamic, static], axis=0)
    if latents_np.ndim != 3 or latents_np.shape[0] != len(OBJECTS):
        raise ValueError(f"Expected seven [tokens,channels] latents; got {latents_np.shape}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_path = output_dir / "sam3d_latent_decoded_scene.glb"
    if not args.reuse_decoded_scene:
        device = torch.device(args.device)
        vae = TripoSGVAEModel.from_pretrained(args.base_weights_dir, subfolder="vae")
        vae = vae.to(device=device, dtype=torch.float16).eval().requires_grad_(False)
        latent_tensor = torch.from_numpy(latents_np).to(device=device, dtype=torch.float16)
        with torch.inference_mode():
            meshes = _decode_latent_meshes_for_gif(
                vae,
                latent_tensor,
                device=device,
                dense_depth=args.mesh_dense_depth,
                hierarchical_depth=args.mesh_hierarchical_depth,
            )
        if meshes is None or len(meshes) != len(OBJECTS) or any(mesh is None for mesh in meshes):
            raise RuntimeError("One or more saved conditioning latents failed to decode to a mesh")
        decoded_scene = trimesh.Scene()
        for index, (name, mesh) in enumerate(zip(OBJECTS, meshes)):
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh=mesh,
                vertex_colors=np.tile(np.asarray(PALETTE[index], dtype=np.uint8), (len(mesh.vertices), 1)),
            )
            decoded_scene.add_geometry(mesh, geom_name=name, node_name=name)
            mesh.export(output_dir / f"decoded_{name}.glb")
        decoded_scene.export(scene_path)
    else:
        if not scene_path.is_file():
            raise FileNotFoundError(f"Cannot reuse missing decoded scene: {scene_path}")
        decoded_scene = trimesh.load(scene_path, force="scene", process=False)

    # Render directly through OSMesa in the converted COM4D/TripoSG camera
    # basis. Y is up; azimuth 0 places the camera at +Z, facing -Z.
    meshes_for_render = []
    for node in decoded_scene.graph.nodes_geometry:
        transform, geometry_name = decoded_scene.graph.get(node)
        mesh = decoded_scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        meshes_for_render.append(mesh)
    combined = trimesh.util.concatenate(meshes_for_render)
    center = np.asarray(combined.bounds, dtype=np.float64).mean(axis=0)
    extent = max(float(np.max(combined.extents)), 1.0e-4)
    scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.55, 0.55, 0.55])
    for mesh in meshes_for_render:
        scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=True))
    camera = pyrender.PerspectiveCamera(yfov=math.radians(40.0), aspectRatio=1.0)
    camera_node = scene.add(camera, pose=np.eye(4))
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    light_node = scene.add(light, pose=np.eye(4))
    azimuth, elevation = math.radians(0.0), math.radians(8.0)
    distance = extent * 2.5
    eye = center + distance * np.array([
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
        math.cos(elevation) * math.cos(azimuth),
    ])
    forward = center - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    camera_pose = np.eye(4)
    camera_pose[:3, :3] = np.stack([right, up, -forward], axis=1)
    camera_pose[:3, 3] = eye
    scene.set_pose(camera_node, camera_pose)
    scene.set_pose(light_node, camera_pose)
    renderer = pyrender.OffscreenRenderer(args.image_size, args.image_size)
    try:
        rendered, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    finally:
        renderer.delete()
    # The camera is at +Z looking toward -Z, so its right-handed camera basis
    # already projects COM4D/TripoSG +X to screen-right; do not mirror the raster.
    input_facing = Image.fromarray(rendered).convert("RGB")
    decoded_path = output_dir / "latent_decoded_input_view_triposg_camera.png"
    input_facing.save(decoded_path)
    input_image = Image.open(args.input_frame).convert("RGB")
    input_image = input_image.resize((args.image_size, args.image_size), Image.Resampling.LANCZOS)
    comparison = Image.new("RGB", (args.image_size * 2, args.image_size), "white")
    comparison.paste(input_image, (0, 0))
    comparison.paste(input_facing, (args.image_size, 0))
    comparison_path = output_dir / "input_vs_latent_decoded_triposg_camera.png"
    comparison.save(comparison_path)
    metadata = {
        "latent_files": [
            str((cond / "sam3d_initial_dynamic_latents.npy").resolve()),
            str((cond / "sam3d_static_context_latents.npy").resolve()),
        ],
        "object_order": OBJECTS,
        "decoded_scene": str(scene_path.resolve()),
        "view": "COM4D/TripoSG camera view: Y up, camera at +Z looking toward -Z",
        "screen_x_convention": "+X projects to screen-right; no raster flip",
        "renderer": "render_views_around_mesh",
        "mesh_dense_depth": args.mesh_dense_depth,
        "mesh_hierarchical_depth": args.mesh_hierarchical_depth,
        "input_frame": str(args.input_frame.resolve()),
        "decoded_preview": str(decoded_path.resolve()),
        "comparison_preview": str(comparison_path.resolve()),
    }
    (output_dir / "decode_render_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote decoded meshes and scene to {output_dir}")
    print(f"Wrote input-facing decoded preview {decoded_path}")
    print(f"Wrote input/decoded comparison {comparison_path}")


if __name__ == "__main__":
    main()
