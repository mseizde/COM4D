#!/usr/bin/env python3
"""Refresh GT-conditioned inference GIFs from VAE-decoded inputs and saved predictions."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.inference_com4d import (
    _combine_with_room_shell,
    _decode_latent_meshes_for_gif,
    _encode_gt_initial_dynamic_latents,
    _gather_images,
    _render_room_augmented_animations,
)
from src.models.autoencoders import TripoSGVAEModel
from src.utils.data_utils import get_colored_mesh_composition
from src.utils.render_utils import export_renderings, render_views_around_mesh


def _scene_meshes(path: Path) -> list[trimesh.Trimesh]:
    scene = trimesh.load(path, force="scene", process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph.get(node)
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        if len(mesh.vertices) and len(mesh.faces):
            meshes.append(mesh)
    return meshes


def _object_dirs(dynamic_dir: Path) -> list[Path]:
    dirs = [path for path in dynamic_dir.glob("object_*") if path.is_dir()]
    return sorted(dirs, key=lambda path: int(re.search(r"(\d+)$", path.name).group(1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True, help="Sample directory containing model output folders")
    parser.add_argument("--models", default="baseline,deform_base10k_df_refine10k,deform_base10k_df_tripo_refine10k,deform_base10k_matrix_teacher_refine10k")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    model_dirs = [args.output_root / name for name in args.models.split(",")]
    metadata = json.loads((model_dirs[0] / "args.json").read_text())
    device = torch.device(args.device)
    dtype = torch.float16 if metadata["dtype"] == "float16" else torch.float32
    torch.manual_seed(int(metadata["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(metadata["seed"]))

    print(f"Loading VAE from {metadata['base_weights_dir']}")
    vae = TripoSGVAEModel.from_pretrained(metadata["base_weights_dir"], subfolder="vae")
    vae = vae.to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        dynamic_latents = _encode_gt_initial_dynamic_latents(
            vae,
            Path(metadata["gt_initial_dynamic_surface"]),
            metadata["gt_initial_dynamic_part_groups"],
            num_tokens=int(metadata["num_tokens"]),
            device=device,
            dtype=dtype,
            seed=int(metadata["seed"]),
        )
        static_latents = _encode_gt_initial_dynamic_latents(
            vae,
            Path(metadata["gt_static_context_surface"]),
            metadata["gt_static_context_part_groups"],
            num_tokens=int(metadata["num_tokens"]),
            device=device,
            dtype=dtype,
            seed=int(metadata["seed"]),
        )
        dynamic_meshes = _decode_latent_meshes_for_gif(
            vae,
            dynamic_latents,
            device=device,
            dense_depth=int(metadata["mesh_dense_depth"]),
            hierarchical_depth=int(metadata["mesh_hierarchical_depth"]),
        )
        static_meshes = _decode_latent_meshes_for_gif(
            vae,
            static_latents,
            device=device,
            dense_depth=int(metadata["mesh_dense_depth"]),
            hierarchical_depth=int(metadata["mesh_hierarchical_depth"]),
        )
    if not dynamic_meshes or not static_meshes or any(mesh is None for mesh in dynamic_meshes + static_meshes):
        raise RuntimeError("One or more GT-conditioned latents failed to decode into non-empty meshes")

    frames = _gather_images(Path(metadata["frames_dir"]))
    end = min(int(metadata["frames_end_idx"]), len(frames))
    frames = frames[int(metadata["frames_start_idx"]):end]
    for model_dir in model_dirs:
        room_path = model_dir / "predicted_room" / "room_shell.glb"
        if not room_path.is_file():
            raise FileNotFoundError(f"Missing saved predicted room shell: {room_path}")
        room_shell = trimesh.load(room_path, force="scene", process=False)
        model_args = json.loads((model_dir / "args.json").read_text())
        model_args["room_camera_reference_dir"] = model_args.get("room_camera_reference_dir")
        render_args = SimpleNamespace(**model_args)
        object_dirs = _object_dirs(model_dir / "dynamic")
        preview_dir = model_dir / "gif_preview" / "dynamic"
        preview_dir.mkdir(parents=True, exist_ok=True)
        room_scenes = []
        rotating_scene = None

        for frame_idx in range(len(frames)):
            if frame_idx == 0:
                frame_dynamic_meshes = list(dynamic_meshes)
            else:
                frame_dynamic_meshes = []
                for object_dir in object_dirs:
                    object_frame = object_dir / f"frame_{frame_idx:03d}.glb"
                    if object_frame.is_file():
                        frame_dynamic_meshes.extend(_scene_meshes(object_frame))
            if not frame_dynamic_meshes:
                raise FileNotFoundError(f"No saved dynamic geometry for {model_dir.name} frame {frame_idx}")

            parts = list(static_meshes) + frame_dynamic_meshes
            preview_scene = get_colored_mesh_composition(parts, is_random=False)
            if preview_scene is None:
                raise RuntimeError(f"Failed to compose preview mesh for {model_dir.name} frame {frame_idx}")
            preview_scene.export(preview_dir / f"dynamic_scene_frame_{frame_idx:03d}.glb")
            if frame_idx == 0:
                rotating_scene = preview_scene
            room_scenes.append(_combine_with_room_shell(parts, room_shell))

        reference = render_args.room_camera_reference_dir
        if reference and not list((Path(reference) / "dynamic").glob("dynamic_scene_frame_*.glb")):
            render_args.room_camera_reference_dir = None
        _render_room_augmented_animations(room_scenes, frames, model_dir, render_args)
        if rotating_scene is not None:
            rotating_frames = render_views_around_mesh(
                rotating_scene,
                num_views=int(render_args.predicted_room_num_views),
                radius=float(render_args.predicted_room_camera_radius),
                image_size=(int(render_args.render_size), int(render_args.render_size)),
                light_intensity=5.0,
                bg_color=(255, 255, 255, 255),
            )
            export_renderings(
                rotating_frames,
                str(model_dir / "placement_rotating_view.gif"),
                fps=int(render_args.animation_fps),
            )
        print(f"Refreshed latent-decoded GIFs and previews in {model_dir}")


if __name__ == "__main__":
    main()
