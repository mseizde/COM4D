import argparse
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from glob import glob
import time
from pathlib import Path
from typing import Any, List, Optional, Union

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import PIL
import numpy as np
import torch
import trimesh
from accelerate.utils import set_seed
from PIL import Image

from src.utils.inference import (_gather_images, _gather_all_masks, _combine_masks, _resolve_repo_or_dir, _parse_id_string, build_pipeline, _invert_mask)
from src.utils.inference_utils import field_to_mesh, hierarchical_extract_fields
from src.models.transformers import PartFrameCrafterDiTModel
from src.pipelines.pipeline_partcrafter import (
    PartCrafter3D4DInferencePipeline,
)
from src.utils.data_utils import get_colored_mesh_composition
from src.utils.render_utils import (
    export_renderings,
    load_camera_metadata,
    load_pred_to_gt_transform,
    render_sequence_fixed_camera,
    render_views_around_mesh,
)


def seed_all(seed: int):
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resize_rgb_image(image: Image.Image, image_size: int) -> Image.Image:
    target_size = (int(image_size), int(image_size))
    if image.size == target_size:
        return image
    return image.resize(target_size, Image.LANCZOS)


def _resize_mask_image(mask: Image.Image, image_size: int) -> Image.Image:
    target_size = (int(image_size), int(image_size))
    if mask.size == target_size:
        return mask
    return mask.resize(target_size, Image.NEAREST)


def _encode_gt_initial_dynamic_latents(
    vae,
    surface_path: Path,
    part_groups: str,
    *,
    num_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    num_surface_points: int = 204800,
) -> torch.Tensor:
    """Encode grouped GT point-cloud parts as one initial latent per dynamic object."""
    data = np.load(surface_path, allow_pickle=True).item()
    parts = data.get("parts") if isinstance(data, dict) else None
    if not isinstance(parts, list) or not parts:
        raise ValueError(f"Expected an explicit 'parts' list in {surface_path}")

    groups = []
    for group_text in part_groups.split(","):
        try:
            indices = [int(value) for value in group_text.split("+")]
        except ValueError as exc:
            raise ValueError(
                "GT part groups must look like '0+1,2,4' (comma separates objects, + combines parts)"
            ) from exc
        if not indices or any(index < 0 or index >= len(parts) for index in indices):
            raise ValueError(f"Invalid GT part group {group_text!r}; surface has {len(parts)} parts")
        xyz_list, normal_list = [], []
        for index in indices:
            part = parts[index]
            xyz = np.asarray(part["surface_points"], dtype=np.float32)
            normals = np.asarray(part["surface_normals"], dtype=np.float32)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or normals.shape != xyz.shape:
                raise ValueError(f"Malformed surface points/normals at part {index} in {surface_path}")
            xyz_list.append(xyz)
            normal_list.append(normals)
        xyz = np.concatenate(xyz_list, axis=0)
        normals = np.concatenate(normal_list, axis=0)
        if len(xyz) < num_surface_points:
            raise ValueError(
                f"GT group {group_text!r} has {len(xyz)} surface points; "
                f"need at least {num_surface_points}"
            )
        rng = np.random.default_rng(seed + len(groups))
        chosen = rng.choice(len(xyz), num_surface_points, replace=False)
        surface = np.concatenate((xyz[chosen], normals[chosen]), axis=1)
        groups.append(torch.from_numpy(surface))

    point_batch = torch.stack(groups).to(device=device, dtype=dtype)
    with torch.no_grad():
        posterior = vae.encode(point_batch, num_tokens=num_tokens, seed=seed).latent_dist
        latents = posterior.sample()
    if latents.ndim != 3:
        raise ValueError(f"Expected encoded GT latents shaped [objects,tokens,channels], got {tuple(latents.shape)}")
    return latents


def _load_precomputed_conditioning_latents(
    latent_path: Path,
    *,
    expected_objects: int,
    num_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load precomputed TripoSG latents shaped [objects, tokens, channels]."""
    values = np.load(latent_path, allow_pickle=False)
    if values.ndim != 3:
        raise ValueError(
            f"Expected conditioning latents shaped [objects,tokens,channels] in {latent_path}, "
            f"got {values.shape}"
        )
    if values.shape[0] != expected_objects or values.shape[1] != num_tokens:
        raise ValueError(
            f"Conditioning latent shape {values.shape} in {latent_path} does not match "
            f"expected [{expected_objects},{num_tokens},channels]"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"Conditioning latents contain non-finite values: {latent_path}")
    return torch.from_numpy(values).to(device=device, dtype=dtype)


def _load_gt_initial_dynamic_meshes(mesh_path: Path, node_groups: str) -> List[trimesh.Trimesh]:
    """Load and merge named GT mesh nodes, applying their scene-graph transforms."""
    loaded = trimesh.load(mesh_path, force="scene", process=False)
    if not isinstance(loaded, trimesh.Scene):
        loaded = trimesh.Scene(loaded)
    available = set(loaded.graph.nodes_geometry)
    result: List[trimesh.Trimesh] = []
    for group_text in node_groups.split(","):
        names = [name.strip() for name in group_text.split("+") if name.strip()]
        if not names:
            raise ValueError("GT mesh node groups must be comma-separated; use '+' to merge nodes")
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"GT mesh nodes not found in {mesh_path}: {missing}; available: {sorted(available)}")
        meshes = []
        for name in names:
            transform, geometry_name = loaded.graph.get(name)
            mesh = loaded.geometry[geometry_name].copy()
            mesh.apply_transform(transform)
            if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                raise ValueError(f"GT mesh node {name!r} in {mesh_path} has no faces")
            meshes.append(mesh)
        result.append(trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0])
    return result


def _decode_latent_meshes_for_gif(
    vae,
    latents: Optional[torch.Tensor],
    *,
    device: torch.device,
    dense_depth: int,
    hierarchical_depth: int,
) -> Optional[List[Optional[trimesh.Trimesh]]]:
    """Decode supplied GT-conditioned latents to meshes for visualization."""
    if latents is None or latents.numel() == 0:
        return None
    dtype = next(vae.parameters()).dtype
    output: List[Optional[trimesh.Trimesh]] = []
    bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
    for index, latent in enumerate(latents):
        latent = latent.to(device=device, dtype=dtype)
        geometric_func = lambda points, z=latent: vae.decode(z.unsqueeze(0), sampled_points=points).sample
        try:
            field = hierarchical_extract_fields(
                geometric_func,
                device,
                dtype=dtype,
                bounds=bounds,
                dense_octree_depth=dense_depth,
                hierarchical_octree_depth=hierarchical_depth,
                max_num_expanded_coords=1e8,
            )
            mesh = field_to_mesh(field, bounds=bounds, octree_depth=hierarchical_depth, device=device)
            if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                print(f"Warning: latent-decoded GIF mesh {index} is empty")
                output.append(None)
            else:
                output.append(mesh)
        except Exception as exc:
            print(f"Warning: failed to decode GT-conditioned GIF mesh {index}: {exc}")
            output.append(None)
    return output


def _discover_dynamic_object_ids(masks_dir: Optional[Path], count: int) -> List[int]:
    if count <= 0:
        return []

    discovered_ids: List[int] = []
    if masks_dir is not None and masks_dir.is_dir():
        pattern = re.compile(r"object_(\d+)\.[^.]+$")
        unique_ids = set()
        for path in sorted(masks_dir.iterdir(), key=lambda p: p.name):
            if not path.is_file():
                continue
            match = pattern.search(path.name)
            if match:
                unique_ids.add(int(match.group(1)))
        discovered_ids = sorted(unique_ids)

    if len(discovered_ids) >= count:
        return discovered_ids[:count]

    used_ids = set(discovered_ids)
    next_id = 1
    while len(discovered_ids) < count:
        while next_id in used_ids:
            next_id += 1
        discovered_ids.append(next_id)
        used_ids.add(next_id)
        next_id += 1
    return discovered_ids


def _load_as_scene(mesh_or_scene) -> trimesh.Scene:
    if mesh_or_scene is None:
        return trimesh.Scene()
    if isinstance(mesh_or_scene, trimesh.Scene):
        return mesh_or_scene.copy()
    if isinstance(mesh_or_scene, trimesh.Trimesh):
        return trimesh.Scene(mesh_or_scene.copy())
    return trimesh.Scene(mesh_or_scene)


def _gt_camera_render_overrides(args: argparse.Namespace) -> dict:
    camera_path = getattr(args, "camera_metadata", None)
    alignment_path = getattr(args, "alignment_metadata", None)
    if camera_path is None and alignment_path is None:
        return {}
    if camera_path is None or alignment_path is None:
        raise ValueError("--camera-metadata and --alignment-metadata must be provided together")
    camera_path = Path(camera_path).expanduser().resolve()
    alignment_path = Path(alignment_path).expanduser().resolve()
    if not camera_path.is_file():
        raise FileNotFoundError(f"Camera metadata not found: {camera_path}")
    if not alignment_path.is_file():
        raise FileNotFoundError(f"Alignment metadata not found: {alignment_path}")
    return {
        "camera_metadata": load_camera_metadata(camera_path),
        "pred_to_gt_transform": load_pred_to_gt_transform(alignment_path),
    }


def _render_gt_diagnostic_gifs(export_dir: Path, args: argparse.Namespace) -> None:
    if not args.gt_diagnostic_gifs or args.camera_metadata is None or args.alignment_metadata is None:
        return
    renderer_script = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "render_prediction_gifs.py"
    command = [
        sys.executable,
        str(renderer_script),
        "--export-dir", str(export_dir),
        "--camera-metadata", str(Path(args.camera_metadata).expanduser().resolve()),
        "--alignment-metadata", str(Path(args.alignment_metadata).expanduser().resolve()),
        "--output-name", "animation_gt_camera.gif",
        "--render-size", str(int(args.render_size)),
        "--fps", str(int(args.animation_fps)),
        "--orbit-frames", str(int(args.gt_orbit_frames)),
        "--prediction-overlay-alpha", str(float(args.gt_prediction_overlay_alpha)),
        "--overwrite",
    ]
    source_dir = args.frames_original_dir or args.frames_dir
    if source_dir:
        command.extend(["--source-frames-dir", str(Path(source_dir).expanduser().resolve())])
    if args.gt_geometry_root is not None:
        command.extend(["--gt-geometry-root", str(Path(args.gt_geometry_root).expanduser().resolve())])
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(Path(__file__).resolve().parents[1]), check=True)


def main():
    parser = argparse.ArgumentParser(description="PartCrafter 3D+4D inference")
    parser.add_argument(
        "--config_key",
        type=str,
        default=None,
        help="Key in the JSON config to load defaults from.",
    )
    parser.add_argument(
        "--config_path",
        type=Path,
        default=Path("infer.json"),
        help="Path to JSON config file (default: ./infer.json).",
    )
    parser.add_argument(
        "--first_frame_index",
        type=int,
        default=0,
        help="Index of the first frame of the scene/video",
    )
    parser.add_argument(
        "--frames_dir",
        type=str,
        default=None,
        help="Directory containing ordered RGB frames of the scene/video",
    )
    parser.add_argument(
        "--frames_original_dir",
        type=str,
        default=None,
        help="Optional directory containing original RGB frames before background removal.",
    )
    parser.add_argument(
        "--load_frames_no_bg",
        type=int,
        default=0,
        help="When loading from a config data_dir, use frames_no_bg instead of frames.",
    )
    parser.add_argument(
        "--masks_dir",
        type=str,
        default=None,
        help="Optional directory containing binary masks aligned with frames",
    )
    parser.add_argument(
        "--masks_static_dir",
        type=str,
        default=None,
        help="Optional directory containing binary masks aligned with frames",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_3d4d",
        help="Directory to save meshes and renders",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Run identifier appended to output directory",
    )
    parser.add_argument(
        "--no-timestamp-output",
        action="store_true",
        help="Use the tag as the output directory name without appending a timestamp.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed",
    )
    parser.add_argument(
        "--num_tokens",
        type=int,
        default=2048,
        help="VAE token count",
    )
    parser.add_argument(
        "--scene_steps",
        type=int,
        default=50,
        help="Diffusion steps for static scene reconstruction",
    )
    parser.add_argument(
        "--dynamic_steps",
        type=int,
        default=50,
        help="Diffusion steps for dynamic object reconstruction",
    )
    parser.add_argument(
        "--scene_num_parts",
        type=int,
        default=1,
        help="Number of static scene parts to reconstruct",
    )
    parser.add_argument(
        "--dynamic_num_parts",
        type=int,
        default=1,
        help="Number of dynamic object parts to reconstruct",
    )
    parser.add_argument(
        "--gt-initial-dynamic-surface",
        type=Path,
        default=None,
        help="Optional .npy surface record whose grouped GT parts initialize dynamic-stage history latents.",
    )
    parser.add_argument(
        "--initial-dynamic-latents",
        type=Path,
        default=None,
        help="Optional precomputed TripoSG latent array [dynamic_objects,tokens,channels] for initial dynamic history.",
    )
    parser.add_argument(
        "--gt-initial-dynamic-part-groups",
        type=str,
        default=None,
        help="Comma-separated GT surface-part groups in dynamic-mask order; use '+' to merge parts, e.g. '0+1,2,4'.",
    )
    parser.add_argument(
        "--gt-initial-dynamic-mesh",
        type=Path,
        default=None,
        help="GT GLB used to select dynamic objects for frame zero; default mesh geometry is decoded from supplied latents.",
    )
    parser.add_argument(
        "--gt-initial-dynamic-mesh-node-groups",
        type=str,
        default=None,
        help="Comma-separated GT GLB node groups in dynamic-mask order; '+' merges nodes.",
    )
    parser.add_argument(
        "--gt-static-context-mesh",
        type=Path,
        default=None,
        help="GT GLB used to select static objects; default mesh geometry is decoded from supplied latents.",
    )
    parser.add_argument(
        "--gt-static-context-mesh-node-groups",
        type=str,
        default=None,
        help="Comma-separated GT GLB node groups in static scene-part order; '+' merges nodes.",
    )
    parser.add_argument(
        "--gt-static-context-surface",
        type=Path,
        default=None,
        help="Optional .npy surface record used to encode GT static context latents for dynamic-stage conditioning.",
    )
    parser.add_argument(
        "--static-context-latents",
        type=Path,
        default=None,
        help="Optional precomputed TripoSG latent array [static_objects,tokens,channels] for scene context.",
    )
    parser.add_argument(
        "--gt-static-context-part-groups",
        type=str,
        default=None,
        help="Comma-separated GT surface-part groups in static scene-part order; '+' merges parts.",
    )
    parser.add_argument(
        "--scene_block_size",
        type=int,
        default=1,
        help="Block size for static scene parts to reconstruct",
    )
    parser.add_argument(
        "--scene_guidance",
        type=float,
        default=7.0,
        help="Guidance scale during scene reconstruction",
    )
    parser.add_argument(
        "--dynamic_guidance",
        type=float,
        default=7.0,
        help="Guidance scale during dynamic reconstruction",
    )
    parser.add_argument(
        "--object_only_condition",
        action="store_true",
        help="Use masked moving object for dynamic conditioning",
    )
    parser.add_argument(
        "--strict_static_mask_condition",
        action="store_true",
        help="Diagnostic: condition static scene latents only on selected static object masks, not full-frame embeds.",
    )
    parser.add_argument(
        "--strict_dynamic_spatial_condition",
        action="store_true",
        help="Diagnostic: mask selected static objects out of the dynamic-stage spatial/full-frame condition.",
    )
    parser.add_argument(
        "--dynamic_ar_block_size",
        type=int,
        default=8,
        help="Autoregressive block size for dynamic stage",
    )
    parser.add_argument(
        "--history_mode",
        type=str,
        default="fixed",
        choices=["fixed", "soft"],
        help="History blending strategy for dynamic stage",
    )
    parser.add_argument(
        "--history_soft_alpha",
        type=float,
        default=0.1,
        help="Alpha for soft history blending",
    )
    parser.add_argument(
        "--history_renoise_sigma",
        type=float,
        default=0.0,
        help="Sigma for re-noising history latents",
    )
    parser.add_argument(
        "--animation",
        action="store_true",
        help="Export animated GIF with reconstructed scene",
    )
    parser.add_argument(
        "--gif-use-latent-decoded-conditioning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use VAE-decoded conditioning latents for frame-zero/static meshes and rendered previews. "
            "Use --no-gif-use-latent-decoded-conditioning to preserve literal GT meshes."
        ),
    )
    parser.add_argument(
        "--animation_fps",
        type=int,
        default=8,
        help="FPS for exported animation",
    )
    parser.add_argument(
        "--insert_rotation_every",
        type=int,
        default=0,
        help="Insert a 360 render every N frames (0 disables)",
    )
    parser.add_argument(
        "--render_size",
        type=int,
        default=1024,
        help="Render resolution (square)",
    )
    parser.add_argument(
        "--mesh_dense_depth",
        "--mesh-dense-depth",
        dest="mesh_dense_depth",
        type=int,
        default=8,
        help="Dense octree depth for exported mesh extraction. Use 7 with --mesh_hierarchical_depth 8 to match vae_gt_oracle_norm.",
    )
    parser.add_argument(
        "--mesh_hierarchical_depth",
        "--mesh-hierarchical-depth",
        dest="mesh_hierarchical_depth",
        type=int,
        default=9,
        help="Final octree depth for exported mesh extraction. Use 8 with --mesh_dense_depth 7 to match vae_gt_oracle_norm.",
    )
    parser.add_argument(
        "--camera-metadata",
        type=Path,
        default=None,
        help="Optional physics_metadata.json (or camera JSON) for GT-view animation rendering; requires --alignment-metadata.",
    )
    parser.add_argument(
        "--alignment-metadata",
        type=Path,
        default=None,
        help="Optional reconstruction metrics JSON containing pred_to_gt_transform; requires --camera-metadata.",
    )
    parser.add_argument(
        "--gt-geometry-root",
        type=Path,
        default=None,
        help="Optional GT case directory with meshes/ and transforms/. Defaults to the camera metadata parent.",
    )
    parser.add_argument(
        "--gt-diagnostic-gifs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With GT camera/alignment inputs, write animation_diagnostic.gif, animation_orbit.gif, and animation_gt_overlay.gif.",
    )
    parser.add_argument("--gt-orbit-frames", type=int, default=36)
    parser.add_argument("--gt-prediction-overlay-alpha", type=float, default=0.48)
    parser.add_argument(
        "--image_size",
        type=int,
        default=518,
        help=(
            "Conditioning image size for inference preprocessing (square). "
            "Use 518 to match training config image_load_size/dino_preprocess_size."
        ),
    )
    parser.add_argument(
        "--base_weights_dir",
        type=str,
        default="wgsxm/PartCrafter-Scene",
        help="HF repo-id or local directory for base weights",
    )
    parser.add_argument(
        "--transformer_dir",
        type=str,
        default=None,
        help="Directory containing transformer weights (config.json + diffusion model)",
    )
    parser.add_argument(
        "--scene_attn_ids",
        type=str,
        default=None,
        help="Optional space/comma separated list of scene attention block ids",
    )
    parser.add_argument(
        "--dynamic_attn_ids",
        type=str,
        default=None,
        help="Optional space/comma separated list of dynamic attention block ids",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Computation device",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "float16", "bfloat16"],
        help="Computation dtype",
    )
    parser.add_argument(
        "--frames_start_idx",
        type=int,
        default=0,
        help="Start index for frames (inclusive)",
    )
    parser.add_argument(
        "--frames_end_idx",
        type=int,
        default=None,
        help="End index for frames (exclusive)",
    )
    parser.add_argument(
        "--frame_stride",
        type=int,
        default=1,
        help="Stride for sampling frames and masks (1 keeps every frame)",
    )
    parser.add_argument(
        "--use_dino_multi",
        type=int,
        default=0,
        help="Use multi-channel DINO model",
    )
    parser.add_argument(
        "--use_latents_with_timesteps",
        type=int,
        default=0,
        help="Use latents with timesteps",
    )
    parser.add_argument(
        "--prevent_collisions",
        type=int,
        default=0,
        help="Prevent collisions between dynamic and static objects",
    )
    def _parse_mix_cutoff(value: str):
        value = value.strip()
        if any(marker in value.lower() for marker in (".", "e")):
            parsed = float(value)
            if not 0.0 <= parsed <= 1.0:
                raise argparse.ArgumentTypeError("fractional cutoff must be in [0, 1]")
            return parsed
        return int(value)

    parser.add_argument(
        "--scene_mix_cutoff",
        type=_parse_mix_cutoff,
        default=10,
        help="Mixing duration as a legacy integer step count or normalized fraction in [0, 1]",
    )
    parser.add_argument(
        "--dynamic_mix_cutoff",
        type=_parse_mix_cutoff,
        default=10,
        help="Mixing duration as a legacy integer cutoff index or normalized fraction in [0, 1]",
    )
    parser.add_argument(
        "--dynamic_max_memory_frames",
        type=int,
        default=10,
        help="Maximum number of frames to keep in memory for dynamic objects",
    )
    config_args, remaining = parser.parse_known_args()

    seed_all(31)

    config_defaults = {}
    if config_args.config_key:
        config_path = Path(config_args.config_path).expanduser()
        if not config_path.is_file():
            parser.error(f"Configuration file not found: {config_path}")
        try:
            with config_path.open("r", encoding="utf-8") as f:
                config_data = json.load(f)
        except json.JSONDecodeError as exc:
            parser.error(f"Failed to parse configuration file {config_path}: {exc}")

        if config_args.config_key not in config_data:
            parser.error(
                f"Configuration key '{config_args.config_key}' not found in {config_path}"
            )

        cfg = config_data[config_args.config_key]
        data_dir_value = cfg.get("data_dir")
        if not data_dir_value:
            parser.error(
                f"Configuration '{config_args.config_key}' is missing 'data_dir'"
            )

        data_dir_path = Path(data_dir_value)
        ## CONDITION TEST
        frames_subdir = "frames_no_bg" if config_args.load_frames_no_bg else "frames"
        config_defaults["frames_dir"] = str(data_dir_path / frames_subdir)
        config_defaults["frames_original_dir"] = str(data_dir_path / "frames")
        config_defaults["masks_dir"] = str(data_dir_path / "masks")
        config_defaults["masks_static_dir"] = str(data_dir_path / "masks_static")
        config_defaults["tag"] = cfg.get("tag", data_dir_path.name)

        key_map = {
            "num_tokens": "num_tokens",
            "first_frame_idx": "first_frame_index",
            "frames_start_idx": "frames_start_idx",
            "frames_end_idx": "frames_end_idx",
            "scene_num_parts": "scene_num_parts",
            "dynamic_num_parts": "dynamic_num_parts",
            "dynamic_ar_block_size": "dynamic_ar_block_size",
            "scene_block_size": "scene_block_size",
            "scene_ar_block_size": "scene_block_size",
            "scene_guidance": "scene_guidance",
            "dynamic_guidance": "dynamic_guidance",
            "scene_mix_cutoff": "scene_mix_cutoff",
            "dynamic_mix_cutoff": "dynamic_mix_cutoff",
            "dynamic_max_memory_frames": "dynamic_max_memory_frames",
            "history_mode": "history_mode",
            "insert_rotation_every": "insert_rotation_every",
            "use_dino_multi": "use_dino_multi",
            "use_latents_with_timesteps": "use_latents_with_timesteps",
            "transformer_dir": "transformer_dir",
            "seed": "seed",
            "output_dir": "output_dir",
            "scene_attn_ids": "scene_attn_ids",
            "dynamic_attn_ids": "dynamic_attn_ids",
            "base_weights_dir": "base_weights_dir",
            "frame_stride": "frame_stride",
            "image_size": "image_size",
            "mesh_dense_depth": "mesh_dense_depth",
            "mesh_hierarchical_depth": "mesh_hierarchical_depth",
            "gt_diagnostic_gifs": "gt_diagnostic_gifs",
            "gt_orbit_frames": "gt_orbit_frames",
            "gt_prediction_overlay_alpha": "gt_prediction_overlay_alpha",
            "gt_geometry_root": "gt_geometry_root",
        }

        for key, arg_name in key_map.items():
            if key in cfg and cfg[key] is not None:
                config_defaults[arg_name] = cfg[key]

    parser.set_defaults(**config_defaults)
    args = parser.parse_args()

    if args.first_frame_index is None:
        args.first_frame_index = 0
    if args.frame_stride <= 0:
        parser.error("--frame_stride must be a positive integer")
    if args.image_size <= 0:
        parser.error("--image_size must be a positive integer")
    if args.gt_orbit_frames <= 0:
        parser.error("--gt-orbit-frames must be positive")
    if (args.gt_initial_dynamic_surface is None) != (args.gt_initial_dynamic_part_groups is None):
        parser.error("--gt-initial-dynamic-surface and --gt-initial-dynamic-part-groups must be passed together")
    if args.gt_initial_dynamic_surface is not None and args.initial_dynamic_latents is not None:
        parser.error("Pass either --gt-initial-dynamic-surface or --initial-dynamic-latents, not both")
    if (args.gt_initial_dynamic_mesh is None) != (args.gt_initial_dynamic_mesh_node_groups is None):
        parser.error("--gt-initial-dynamic-mesh and --gt-initial-dynamic-mesh-node-groups must be passed together")
    if (args.gt_static_context_mesh is None) != (args.gt_static_context_mesh_node_groups is None):
        parser.error("--gt-static-context-mesh and --gt-static-context-mesh-node-groups must be passed together")
    if (args.gt_static_context_surface is None) != (args.gt_static_context_part_groups is None):
        parser.error("--gt-static-context-surface and --gt-static-context-part-groups must be passed together")
    if args.gt_static_context_surface is not None and args.static_context_latents is not None:
        parser.error("Pass either --gt-static-context-surface or --static-context-latents, not both")
    if args.gt_static_context_surface is not None and args.gt_static_context_mesh is None:
        parser.error("GT static context latent conditioning also requires --gt-static-context-mesh and its node groups")
    if (args.gt_static_context_surface is not None or args.static_context_latents is not None) and args.gt_static_context_mesh is None:
        parser.error("Static context latent conditioning also requires --gt-static-context-mesh and its node groups")
    if args.gt_initial_dynamic_mesh is not None and (
        args.gt_initial_dynamic_surface is None and args.initial_dynamic_latents is None
    ):
        parser.error("Frame-zero mesh copying requires initial dynamic latent conditioning for later-frame history")
    if not 0.0 <= args.gt_prediction_overlay_alpha <= 1.0:
        parser.error("--gt-prediction-overlay-alpha must be in [0, 1]")

    if args.config_key:
        print(
            f"Loaded configuration '{args.config_key}' from {Path(args.config_path).expanduser()}"
        )
    if isinstance(args.config_path, Path):
        args.config_path = str(args.config_path)

    device = torch.device(args.device)
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    
    scene_num_parts = max(0, int(args.scene_num_parts))
    dynamic_num_parts = max(0, int(args.dynamic_num_parts))

    frames_dir = Path(args.frames_dir)
    frames_original_dir = Path(args.frames_original_dir) if args.frames_original_dir else None
    masks_dir = Path(args.masks_dir) if args.masks_dir else None
    masks_static_dir = Path(args.masks_static_dir) if args.masks_static_dir else None
    os.makedirs(masks_static_dir, exist_ok=True)

    frames: List[Image.Image] = _gather_images(frames_dir)
    frames_original: Optional[List[Image.Image]] = _gather_images(frames_original_dir) if frames_original_dir else None
    masks: List[List[Image.Image]] = _gather_all_masks(masks_dir, dynamic_num_parts) if masks_dir else []
    masks_static: List[List[Image.Image]] = _gather_all_masks(masks_static_dir, scene_num_parts) if masks_static_dir else []
    print(f"Loaded {len(frames)} frames from {frames_dir}")
    print(f"Loaded {len(masks)} sets of masks from {masks_dir} each with {len(masks[0])} masks." if masks_dir else "No masks loaded")

    reverse_sequence = False

    if reverse_sequence:
        frames = list(reversed(frames))
        masks = [list(reversed(mask_list)) for mask_list in masks]
        masks_static = [list(reversed(mask_list)) for mask_list in masks_static]

    frames = [_resize_rgb_image(frame, args.image_size) for frame in frames]
    if masks:
        masks = [
            [_resize_mask_image(mask, args.image_size) for mask in mask_list]
            for mask_list in masks
        ]
    if masks_static:
        masks_static = [
            [_resize_mask_image(mask, args.image_size) for mask in mask_list]
            for mask_list in masks_static
        ]
    print(
        f"Conditioning image sizing: dataloader={args.image_size}x{args.image_size}, "
        f"DINO preprocess={args.image_size}x{args.image_size}"
    )

    if len(masks_static) == 0:
        masks_static = []

        collected = []
        for i in range(len(masks[0])):
            combined_mask = _combine_masks([m[i] for m in masks]) if masks else None
            inverted_mask = _invert_mask(combined_mask) if combined_mask else None
            collected.append(inverted_mask)

        masks_static.append(collected)
        print(f"Generated {len(collected)} static masks by inverting dynamic masks.")

    print(f"Loaded {len(masks_static)} sets of static masks from {masks_static_dir} each with {len(masks_static[0])} masks." if masks_static_dir else "No static masks loaded")

    frame_slice = slice(args.frames_start_idx, args.frames_end_idx, args.frame_stride)
    start_idx, stop_idx, stride_step = frame_slice.indices(len(frames))
    selected_indices = list(range(start_idx, stop_idx, stride_step))

    if not selected_indices:
        parser.error(
            "Frame selection produced no frames. Adjust --frames_start_idx/--frames_end_idx/--frame_stride."
        )

    frames_for_pipeline = [frames[i] for i in selected_indices]
    masks_for_pipeline = (
        [[mask_list[i] for i in selected_indices] for mask_list in masks] if masks else None
    )
    masks_static_for_pipeline = (
        [[mask_list[i] for i in selected_indices] for mask_list in masks_static] if masks_static else None
    )

    if args.first_frame_index not in selected_indices:
        print(
            f"Warning: first_frame_index {args.first_frame_index} is not included in the sampled frames."
        )

    print(
        f"Using {len(frames_for_pipeline)} frames (of {len(frames)}) for inference "
        f"with stride={args.frame_stride}, start={start_idx}, end={stop_idx}."
    )

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_tag = (args.tag or Path(args.frames_dir).name).replace(" ", "_")
    tag_components = [base_tag] if args.no_timestamp_output else [base_tag, timestamp]
    tag = "_".join(str(t) for t in tag_components if str(t))

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    export_dir = output_root / tag
    export_dir.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        set_seed(args.seed)
    
    print("Building PartCrafter 3D4D inference pipeline..., base dir:", args.base_weights_dir, "transformer dir:", args.transformer_dir)

    cache_dir = Path("pretrained_weights")
    base_dir = _resolve_repo_or_dir(args.base_weights_dir, cache_dir)
    transformer_dir = Path(args.transformer_dir)

    print("Scene attention IDs:", _parse_id_string(args.scene_attn_ids))
    print("Dynamic attention IDs:", _parse_id_string(args.dynamic_attn_ids))

    pipe = build_pipeline(
        PartFrameCrafterDiTModel, 
        PartCrafter3D4DInferencePipeline, 
        base_dir, 
        transformer_dir, 
        device, 
        dtype, 
        use_dino_multi=args.use_dino_multi, 
        transformer_scene_attn_ids=_parse_id_string(args.scene_attn_ids), 
        transformer_dynamic_attn_ids=_parse_id_string(args.dynamic_attn_ids)
    )
    pipe.set_progress_bar_config(disable=False)

    gt_initial_dynamic_latents = None
    gt_initial_dynamic_meshes = None
    gt_static_context_meshes = None
    gt_static_context_latents = None
    if args.initial_dynamic_latents is not None:
        gt_initial_dynamic_latents = _load_precomputed_conditioning_latents(
            args.initial_dynamic_latents.expanduser().resolve(),
            expected_objects=dynamic_num_parts,
            num_tokens=args.num_tokens,
            device=device,
            dtype=next(pipe.vae.parameters()).dtype,
        )
        print(
            "Using precomputed SAM3D TripoSG latents as dynamic history context: "
            f"{args.initial_dynamic_latents} shape={tuple(gt_initial_dynamic_latents.shape)}"
        )
    elif args.gt_initial_dynamic_surface is not None:
        vae_dtype = next(pipe.vae.parameters()).dtype
        gt_initial_dynamic_latents = _encode_gt_initial_dynamic_latents(
            pipe.vae,
            args.gt_initial_dynamic_surface.expanduser().resolve(),
            args.gt_initial_dynamic_part_groups,
            num_tokens=args.num_tokens,
            device=device,
            dtype=vae_dtype,
            seed=args.seed,
        )
        if gt_initial_dynamic_latents.shape[0] != dynamic_num_parts:
            raise ValueError(
                f"Encoded {gt_initial_dynamic_latents.shape[0]} GT dynamic latents, "
                f"but inference expects {dynamic_num_parts} dynamic objects"
            )
        print(
            "Using GT first-frame point-cloud latents as dynamic history context: "
            f"{args.gt_initial_dynamic_surface} groups={args.gt_initial_dynamic_part_groups} "
            f"shape={tuple(gt_initial_dynamic_latents.shape)}"
        )
    if args.gt_initial_dynamic_mesh is not None:
        gt_initial_dynamic_meshes = _load_gt_initial_dynamic_meshes(
            args.gt_initial_dynamic_mesh.expanduser().resolve(),
            args.gt_initial_dynamic_mesh_node_groups,
        )
        if len(gt_initial_dynamic_meshes) != dynamic_num_parts:
            raise ValueError(
                f"Loaded {len(gt_initial_dynamic_meshes)} GT frame-zero meshes, "
                f"but inference expects {dynamic_num_parts} dynamic objects"
            )
        print(
            f"Validated {len(gt_initial_dynamic_meshes)} dynamic object mesh group(s) from "
            f"{args.gt_initial_dynamic_mesh}"
        )
    if args.gt_static_context_mesh is not None:
        gt_static_context_meshes = _load_gt_initial_dynamic_meshes(
            args.gt_static_context_mesh.expanduser().resolve(),
            args.gt_static_context_mesh_node_groups,
        )
        if len(gt_static_context_meshes) != scene_num_parts:
            raise ValueError(
                f"Loaded {len(gt_static_context_meshes)} GT static context meshes, "
                f"but inference expects {scene_num_parts} scene parts"
            )
        print(
            f"Validated {len(gt_static_context_meshes)} static context mesh group(s) from "
            f"{args.gt_static_context_mesh}"
        )
    if args.static_context_latents is not None:
        gt_static_context_latents = _load_precomputed_conditioning_latents(
            args.static_context_latents.expanduser().resolve(),
            expected_objects=scene_num_parts,
            num_tokens=args.num_tokens,
            device=device,
            dtype=next(pipe.vae.parameters()).dtype,
        )
        print(
            "Using precomputed SAM3D TripoSG latents as static context: "
            f"{args.static_context_latents} shape={tuple(gt_static_context_latents.shape)}"
        )
    elif args.gt_static_context_surface is not None:
        vae_dtype = next(pipe.vae.parameters()).dtype
        gt_static_context_latents = _encode_gt_initial_dynamic_latents(
            pipe.vae,
            args.gt_static_context_surface.expanduser().resolve(),
            args.gt_static_context_part_groups,
            num_tokens=args.num_tokens,
            device=device,
            dtype=vae_dtype,
            seed=args.seed,
        )
        if gt_static_context_latents.shape[0] != scene_num_parts:
            raise ValueError(
                f"Encoded {gt_static_context_latents.shape[0]} GT static context latents, "
                f"but inference expects {scene_num_parts} scene parts"
            )
        print(
            "Using GT static context latents as dynamic-stage scene context: "
            f"{args.gt_static_context_surface} groups={args.gt_static_context_part_groups} "
            f"shape={tuple(gt_static_context_latents.shape)}"
        )

    decoded_dynamic_condition = None
    decoded_static_condition = None
    use_decoded_condition_meshes = bool(args.gif_use_latent_decoded_conditioning)
    if use_decoded_condition_meshes:
        pipe.vae.set_flash_decoder()
        if gt_initial_dynamic_meshes is not None and gt_initial_dynamic_latents is not None:
            decoded_dynamic_condition = _decode_latent_meshes_for_gif(
                pipe.vae,
                gt_initial_dynamic_latents,
                device=device,
                dense_depth=args.mesh_dense_depth,
                hierarchical_depth=args.mesh_hierarchical_depth,
            )
            if decoded_dynamic_condition is None or any(mesh is None for mesh in decoded_dynamic_condition):
                raise RuntimeError(
                    "Could not decode every dynamic conditioning latent into a mesh; "
                    "refusing to mix latent-space conditioning with raw SAM3D frame-zero meshes."
                )
            gt_initial_dynamic_meshes = decoded_dynamic_condition
            print("Using decoded dynamic conditioning latents as dynamic frame-zero meshes")
        if gt_static_context_meshes is not None and gt_static_context_latents is not None:
            decoded_static_condition = _decode_latent_meshes_for_gif(
                pipe.vae,
                gt_static_context_latents,
                device=device,
                dense_depth=args.mesh_dense_depth,
                hierarchical_depth=args.mesh_hierarchical_depth,
            )
            if decoded_static_condition is None or any(mesh is None for mesh in decoded_static_condition):
                raise RuntimeError(
                    "Could not decode every static conditioning latent into a mesh; "
                    "refusing to mix latent-space conditioning with raw SAM3D static meshes."
                )
            gt_static_context_meshes = decoded_static_condition
            print("Using decoded static conditioning latents as static scene meshes")

    # pipe.transformer._remove_static_dynamic_embedding()
    
    generator = None
    if args.seed >= 0:
        generator = torch.Generator(device=device).manual_seed(args.seed)

    animation_path = None
    if args.animation:
        animation_path = str(export_dir / "animation.gif")
    use_gt_latent_gif_preview = bool(
        use_decoded_condition_meshes
        and args.animation
        and (gt_initial_dynamic_latents is not None or gt_static_context_latents is not None)
    )
    # Defer GIF rendering so the scene preview uses the same decoded conditioning
    # meshes that are supplied to inference and exported for frame zero/static context.
    pipeline_animation_path = None if use_gt_latent_gif_preview else animation_path

    render_kwargs = {
        "image_size": (args.render_size, args.render_size),
        **_gt_camera_render_overrides(args),
    }
    if args.camera_metadata is not None and args.insert_rotation_every:
        print("Warning: --insert_rotation_every is disabled for GT-camera rendering.")
        args.insert_rotation_every = 0

    scene_attn_ids = _parse_id_string(args.scene_attn_ids)
    dynamic_attn_ids = _parse_id_string(args.dynamic_attn_ids)

    first_frame = frames[args.first_frame_index]
    first_frame_mask = _combine_masks([m[args.first_frame_index] for m in masks_static])
    first_frame_mask = _invert_mask(first_frame_mask)
    # first_frame_mask = _combine_masks([m[args.first_frame_index] for m in masks])
    # first_frame_mask.save("first_frame_mask.png")

    try:
        with open(export_dir / "args.json", "w") as f:
            json.dump(vars(args), f, indent=2, sort_keys=True, default=str)
        with open(export_dir / "cmd.txt", "w") as f:
            f.write(" ".join(sys.argv) + "\n")
        script_path = os.path.abspath(__file__)
        shutil.copy(script_path, export_dir / os.path.basename(script_path))
        pipeline_src = inspect.getsourcefile(PartCrafter3D4DInferencePipeline) or inspect.getfile(PartCrafter3D4DInferencePipeline)
        if pipeline_src and os.path.isfile(pipeline_src):
            shutil.copy(pipeline_src, export_dir / os.path.basename(pipeline_src))
        transformer_src = inspect.getsourcefile(PartFrameCrafterDiTModel) or inspect.getfile(PartFrameCrafterDiTModel)
        if transformer_src and os.path.isfile(transformer_src):
            shutil.copy(transformer_src, export_dir / os.path.basename(transformer_src))
    except Exception as exc:
        print(f"Warning: failed to save run metadata: {exc}")

    result = pipe(
        first_frame=first_frame,
        first_frame_mask=first_frame_mask,
        frames=frames_for_pipeline,
        masks=masks_for_pipeline,
        masks_static=masks_static_for_pipeline,
        all_masks=masks,
        all_static_masks=masks_static,
        num_tokens=args.num_tokens,
        scene_inference_steps=args.scene_steps,
        dynamic_inference_steps=args.dynamic_steps,
        guidance_scale_scene=args.scene_guidance,
        guidance_scale_dynamic=args.dynamic_guidance,
        generator=generator,
        use_object_only_condition=args.object_only_condition,
        dynamic_ar_block_size=args.dynamic_ar_block_size,
        history_renoise_sigma=args.history_renoise_sigma,
        history_soft_alpha=args.history_soft_alpha,
        history_mode=args.history_mode,
        animation_path=pipeline_animation_path,
        animation_fps=args.animation_fps,
        insert_rotation_every=args.insert_rotation_every,
        render_kwargs=render_kwargs,
        scene_attention_ids=scene_attn_ids,
        dynamic_attention_ids=dynamic_attn_ids,
        scene_num_parts=scene_num_parts,
        dynamic_num_parts=dynamic_num_parts,
        initial_dynamic_latents=gt_initial_dynamic_latents,
        initial_dynamic_latents_as_frame_zero=gt_initial_dynamic_meshes is not None,
        initial_dynamic_meshes=gt_initial_dynamic_meshes,
        initial_static_context_meshes=gt_static_context_meshes,
        initial_static_context_latents=gt_static_context_latents,
        scene_block_size=args.scene_block_size,
        prevent_collisions=args.prevent_collisions,
        first_frame_index=args.first_frame_index,
        scene_mix_cutoff=args.scene_mix_cutoff,
        dynamic_mix_cutoff=args.dynamic_mix_cutoff,
        dynamic_max_memory_frames=args.dynamic_max_memory_frames,
        image_size=args.image_size,
        mesh_dense_depth=args.mesh_dense_depth,
        mesh_hierarchical_depth=args.mesh_hierarchical_depth,
        strict_static_mask_condition=args.strict_static_mask_condition,
        strict_dynamic_spatial_condition=args.strict_dynamic_spatial_condition,
    )

    gif_preview_scene_meshes = list(getattr(result, "scene_meshes", None) or [])
    gif_preview_static_meshes_per_frame = [list(parts or []) for parts in (getattr(result, "static_meshes_per_frame", None) or [])]
    gif_preview_dynamic_meshes = [list(parts or []) for parts in (getattr(result, "dynamic_meshes", None) or [])]
    if use_gt_latent_gif_preview:
        if decoded_dynamic_condition is not None and gif_preview_dynamic_meshes:
            gif_preview_dynamic_meshes[0] = list(decoded_dynamic_condition)
        if decoded_static_condition is not None:
            gif_preview_scene_meshes = list(decoded_static_condition)
            gif_preview_static_meshes_per_frame = [
                list(decoded_static_condition) for _ in range(len(gif_preview_dynamic_meshes))
            ]

    if use_gt_latent_gif_preview and animation_path is not None:
        result.animation_path = pipe._render_animation(
            gif_preview_scene_meshes,
            gif_preview_static_meshes_per_frame,
            gif_preview_dynamic_meshes,
            animation_path,
            args.animation_fps,
            args.insert_rotation_every,
            render_kwargs,
            frames_for_pipeline,
        )

    scene_dir = export_dir / "scene"
    dynamic_dir = export_dir / "dynamic"
    scene_dir.mkdir(exist_ok=True)
    dynamic_dir.mkdir(exist_ok=True)

    raw_scene_meshes = list(getattr(result, "scene_meshes", None) or [])
    scene_static_meshes = [mesh for mesh in raw_scene_meshes[:scene_num_parts] if mesh is not None]
    scene_meshes: List = []
    if raw_scene_meshes:
        for idx, mesh in enumerate(raw_scene_meshes):
            if mesh is None:
                continue
            mesh.export(scene_dir / f"scene_{idx:03d}.glb")
            scene_meshes.append(mesh)

    if scene_meshes:
        try:
            full_scene = get_colored_mesh_composition(scene_meshes)
            if full_scene is not None:
                full_scene.export(scene_dir / "scene_all.glb")
        except Exception as exc:
            print(f"Warning: failed to export scene_all.glb: {exc}")

    if scene_static_meshes:
        try:
            static_scene = get_colored_mesh_composition(scene_static_meshes, is_random=False)
            if static_scene is not None:
                static_scene.export(scene_dir / "scene.glb")
        except Exception as exc:
            print(f"Warning: failed to export static-only scene: {exc}")
    elif scene_meshes:
        try:
            fallback_scene = get_colored_mesh_composition(scene_meshes, is_random=False)
            if fallback_scene is not None:
                fallback_scene.export(scene_dir / "scene.glb")
            print("Warning: scene.glb fell back to the full scene because no static scene slice was available.")
        except Exception as exc:
            print(f"Warning: failed to export fallback scene.glb: {exc}")

    dynamic_meshes: List = []
    dynamic_frame_mesh_exports: dict[int, List] = {}
    if getattr(result, "dynamic_meshes", None):
        max_dynamic_objects = max(
            (len(frame_meshes) for frame_meshes in result.dynamic_meshes if frame_meshes),
            default=0,
        )
        dynamic_object_ids = _discover_dynamic_object_ids(masks_dir, max_dynamic_objects)
        for frame_idx, frame_meshes in enumerate(result.dynamic_meshes):
            if not frame_meshes:
                continue
            frame_mesh_exports: List = []
            for part_idx, mesh in enumerate(frame_meshes):
                if mesh is None:
                    continue
                object_id = dynamic_object_ids[part_idx] if part_idx < len(dynamic_object_ids) else (part_idx + 1)
                object_dir = dynamic_dir / f"object_{object_id:03d}"
                object_dir.mkdir(exist_ok=True)
                mesh.export(object_dir / f"frame_{frame_idx:03d}.glb")
                dynamic_meshes.append(mesh)
                frame_mesh_exports.append(mesh)
            if not frame_mesh_exports:
                continue
            dynamic_frame_mesh_exports[frame_idx] = frame_mesh_exports
            try:
                combined_input = scene_static_meshes + frame_mesh_exports if scene_static_meshes else frame_mesh_exports
                combined = get_colored_mesh_composition(combined_input, is_random=False)
                if combined is not None:
                    combined.export(dynamic_dir / f"dynamic_scene_frame_{frame_idx:03d}.glb")
            except Exception as exc:
                print(f"Warning: failed to export dynamic composite for frame {frame_idx}: {exc}")

    gif_preview_frame_mesh_exports: dict[int, List] = {}
    if use_gt_latent_gif_preview:
        gif_preview_dynamic_dir = export_dir / "gif_preview" / "dynamic"
        gif_preview_dynamic_dir.mkdir(parents=True, exist_ok=True)
        preview_frame_count = max(
            len(gif_preview_static_meshes_per_frame),
            len(gif_preview_dynamic_meshes),
        )
        for frame_idx in range(preview_frame_count):
            static_parts = (
                gif_preview_static_meshes_per_frame[frame_idx]
                if frame_idx < len(gif_preview_static_meshes_per_frame)
                else gif_preview_scene_meshes
            )
            dynamic_parts = (
                gif_preview_dynamic_meshes[frame_idx]
                if frame_idx < len(gif_preview_dynamic_meshes)
                else []
            )
            combined_input = [mesh for mesh in [*static_parts, *dynamic_parts] if mesh is not None]
            if not combined_input:
                continue
            try:
                combined = get_colored_mesh_composition(combined_input, is_random=False)
                if combined is not None:
                    combined.export(gif_preview_dynamic_dir / f"dynamic_scene_frame_{frame_idx:03d}.glb")
                    gif_preview_frame_mesh_exports[frame_idx] = combined_input
            except Exception as exc:
                print(f"Warning: failed to export latent-decoded GIF preview frame {frame_idx}: {exc}")
        print(f"Wrote {len(gif_preview_frame_mesh_exports)} latent-decoded GIF preview frame(s) under {export_dir / 'gif_preview'}")
        if animation_path is not None and gif_preview_frame_mesh_exports:
            preview_scenes = []
            for frame_idx in sorted(gif_preview_frame_mesh_exports):
                preview_scene = get_colored_mesh_composition(
                    gif_preview_frame_mesh_exports[frame_idx], is_random=False
                )
                if preview_scene is not None:
                    preview_scenes.append(preview_scene)
            if preview_scenes:
                scene_only_frames = render_sequence_fixed_camera(preview_scenes, **render_kwargs)
                export_renderings(
                    scene_only_frames,
                    str(export_dir / "animation_scene.gif"),
                    fps=int(args.animation_fps),
                )
                print(
                    "Wrote scene-only animation from decoded conditioning and predicted dynamic meshes to "
                    f"{export_dir / 'animation_scene.gif'}"
                )
        first_preview_parts = gif_preview_frame_mesh_exports.get(0)
        if first_preview_parts:
            try:
                first_preview_scene = get_colored_mesh_composition(first_preview_parts, is_random=False)
                if first_preview_scene is not None:
                    rotating_frames = render_views_around_mesh(
                        first_preview_scene,
                        num_views=36,
                        radius=4.0,
                        image_size=(int(args.render_size), int(args.render_size)),
                        light_intensity=5.0,
                        bg_color=(255, 255, 255, 255),
                    )
                    export_renderings(
                        rotating_frames,
                        str(export_dir / "placement_rotating_view.gif"),
                        fps=int(args.animation_fps),
                    )
                    print(f"Wrote latent-decoded rotating preview to {export_dir / 'placement_rotating_view.gif'}")
            except Exception as exc:
                print(f"Warning: failed to render latent-decoded rotating preview: {exc}")

    try:
        _render_gt_diagnostic_gifs(export_dir, args)
    except Exception as exc:
        print(f"Warning: failed to render GT diagnostic GIFs: {exc}")

    try:
        with open(export_dir / "args.json", "w") as f:
            json.dump(vars(args), f, indent=2, sort_keys=True, default=str)
        with open(export_dir / "cmd.txt", "w") as f:
            f.write(" ".join(sys.argv) + "\n")
        script_path = os.path.abspath(__file__)
        shutil.copy(script_path, export_dir / os.path.basename(script_path))
        pipeline_src = inspect.getsourcefile(PartCrafter3D4DInferencePipeline) or inspect.getfile(PartCrafter3D4DInferencePipeline)
        if pipeline_src and os.path.isfile(pipeline_src):
            shutil.copy(pipeline_src, export_dir / os.path.basename(pipeline_src))
        transformer_src = inspect.getsourcefile(PartFrameCrafterDiTModel) or inspect.getfile(PartFrameCrafterDiTModel)
        if transformer_src and os.path.isfile(transformer_src):
            shutil.copy(transformer_src, export_dir / os.path.basename(transformer_src))
    except Exception as exc:
        print(f"Warning: failed to save run metadata: {exc}")

    if result.animation_path is not None:
        print(f"Saved animation to {result.animation_path}")

    print(f"Inference complete. Outputs written to {export_dir}")


if __name__ == "__main__":
    main()
