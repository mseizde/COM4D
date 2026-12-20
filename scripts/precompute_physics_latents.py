#!/usr/bin/env python3
"""Precompute TripoSG latents for selected parts in a frame-based physics manifest."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.autoencoders import TripoSGVAEModel
from src.utils.data_utils import load_surfaces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--output-latents", required=True)
    parser.add_argument("--vae-path", required=True)
    parser.add_argument("--include-prefix", nargs="+", required=True)
    parser.add_argument("--num-points", type=int, default=204800)
    parser.add_argument("--num-tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    output_latents = Path(args.output_latents).resolve()
    manifest = json.loads(manifest_path.read_text())
    if len(manifest) != 1:
        raise ValueError(f"Expected a single-sequence manifest, got {len(manifest)}")
    sequence_name, frames = next(iter(manifest.items()))
    if not frames:
        raise ValueError("Manifest sequence has no frames")

    names = frames[0].get("object_names")
    motion_types = frames[0].get("motion_types")
    if not names or len(names) != len(motion_types):
        raise ValueError("Every frame must contain aligned object_names and motion_types")
    selected_indices = [
        i for i, name in enumerate(names)
        if any(str(name).startswith(prefix) for prefix in args.include_prefix)
    ]
    selected_names = [str(names[i]) for i in selected_indices]
    if not selected_indices:
        raise ValueError(f"No object names match prefixes {args.include_prefix}")
    for frame_idx, frame in enumerate(frames):
        if frame.get("object_names") != names:
            raise ValueError(f"Object ordering changes in frame {frame_idx}")
        if len(frame.get("motion_types", [])) != len(names):
            raise ValueError(f"motion_types are misaligned in frame {frame_idx}")

    device = torch.device(args.device)
    vae = TripoSGVAEModel.from_pretrained(args.vae_path, subfolder="vae")
    vae.to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    all_latents = []
    start = time.perf_counter()
    with torch.inference_mode():
        for frame_idx, frame in enumerate(frames):
            surface_path = Path(frame["surface_path"])
            if not surface_path.is_file():
                raise FileNotFoundError(surface_path)
            surface_data = np.load(surface_path, allow_pickle=True).item()
            parts = surface_data.get("parts")
            if not isinstance(parts, list) or len(parts) != len(names):
                raise ValueError(
                    f"Expected {len(names)} point-cloud parts in {surface_path}, "
                    f"got {len(parts) if isinstance(parts, list) else type(parts).__name__}"
                )
            frame_latents = []
            for part_idx in selected_indices:
                surface = load_surfaces([parts[part_idx]], num_pc=args.num_points)
                latent = vae.encode(
                    surface.to(device=device, dtype=torch.float16),
                    num_tokens=args.num_tokens,
                ).latent_dist.sample()
                frame_latents.append(latent[0].cpu().numpy().astype(np.float16, copy=False))
                del surface, latent
            all_latents.append(np.stack(frame_latents, axis=0))
            elapsed = time.perf_counter() - start
            print(
                f"encoded frame {frame_idx + 1}/{len(frames)} "
                f"({len(selected_indices)} parts), elapsed {elapsed:.1f}s",
                flush=True,
            )

    cache = np.stack(all_latents, axis=0)
    output_latents.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_latents, cache, allow_pickle=False)

    cached_frames = []
    for frame_idx, frame in enumerate(frames):
        updated = dict(frame)
        updated["latent_path"] = str(output_latents)
        updated["latent_frame_index"] = frame_idx
        updated["latent_object_names"] = selected_names
        cached_frames.append(updated)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps({sequence_name: cached_frames}, indent=2) + "\n")
    print(
        f"wrote {output_latents} shape={cache.shape} dtype={cache.dtype} "
        f"size={output_latents.stat().st_size / (1024**2):.2f} MiB; "
        f"manifest={output_manifest}; total={time.perf_counter() - start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
