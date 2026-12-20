#!/usr/bin/env python3
"""Render GIFs from saved SAM3D-conditioned COM4D scene-frame GLBs."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.utils.render_utils import export_renderings, render_sequence_fixed_camera, render_views_around_mesh


DEFAULT_MODELS = (
    "baseline",
    "deform_base10k_df_refine10k",
    "deform_base10k_df_tripo_refine10k",
    "deform_base10k_matrix_teacher_refine8k",
)


def _frame_paths(dynamic_dir: Path) -> list[Path]:
    pattern = re.compile(r"dynamic_scene_frame_(\d+)\.glb$")
    paths = [path for path in dynamic_dir.glob("dynamic_scene_frame_*.glb") if pattern.match(path.name)]
    return sorted(paths, key=lambda path: int(pattern.match(path.name).group(1)))


def _load_scene(path: Path) -> trimesh.Scene:
    scene = trimesh.load(path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)
    if not scene.geometry:
        raise ValueError(f"No mesh geometry in {path}")
    return scene


def _load_rgb_frames(frames_dir: Path, size: tuple[int, int]) -> list[Image.Image]:
    paths = sorted(frames_dir.glob("frame_*.png"))
    if not paths:
        raise FileNotFoundError(f"No frame_*.png inputs found in {frames_dir}")
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True,
                        help="Sample output directory containing one folder per model.")
    parser.add_argument("--frames-dir", type=Path, required=True,
                        help="Prepared sample input frames directory, used for animation.gif comparison.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--render-size", type=int, default=1024)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--orbit-views", type=int, default=36)
    parser.add_argument("--orbit-radius", type=float, default=4.0)
    args = parser.parse_args()

    prediction_root = args.prediction_root.expanduser().resolve()
    frames_dir = args.frames_dir.expanduser().resolve()
    size = (args.render_size, args.render_size)
    input_frames = _load_rgb_frames(frames_dir, size)

    for model_name in (name.strip() for name in args.models.split(",")):
        if not model_name:
            continue
        model_dir = prediction_root / model_name
        paths = _frame_paths(model_dir / "dynamic")
        if not paths:
            raise FileNotFoundError(f"No saved composite scene frames under {model_dir / 'dynamic'}")
        scenes = [_load_scene(path) for path in paths]
        print(f"{model_name}: rendering {len(scenes)} saved scene frames", flush=True)

        def report_frame_progress(done: int, total: int) -> None:
            print(f"{model_name}: rendered scene frame {done}/{total}", flush=True)

        scene_frames = render_sequence_fixed_camera(
            scenes,
            image_size=size,
            azimuth=0.0,
            elevation=0.0,
            fit_scale=2.0,
            light_intensity=5.0,
            bg_color=(255, 255, 255, 255),
            progress_callback=report_frame_progress,
        )
        scene_frames = [frame.convert("RGB") if isinstance(frame, Image.Image) else Image.fromarray(frame).convert("RGB")
                        for frame in scene_frames]
        print(f"{model_name}: saving scene-only GIF", flush=True)
        export_renderings(scene_frames, str(model_dir / "animation_scene.gif"), fps=args.fps)
        print(f"{model_name}: saved {model_dir / 'animation_scene.gif'}", flush=True)

        comparison_frames = []
        last_input = input_frames[0]
        for index, scene_frame in enumerate(scene_frames):
            if index < len(input_frames):
                last_input = input_frames[index]
            canvas = Image.new("RGB", (size[0] * 2, size[1]))
            canvas.paste(last_input, (0, 0))
            canvas.paste(scene_frame, (size[0], 0))
            comparison_frames.append(canvas)
        export_renderings(comparison_frames, str(model_dir / "animation.gif"), fps=args.fps)
        print(f"{model_name}: saved {model_dir / 'animation.gif'}", flush=True)

        print(f"{model_name}: rendering rotating first-frame GIF", flush=True)
        orbit_frames = render_views_around_mesh(
            scenes[0],
            num_views=args.orbit_views,
            radius=args.orbit_radius,
            image_size=size,
            light_intensity=5.0,
            bg_color=(255, 255, 255, 255),
        )
        export_renderings(orbit_frames, str(model_dir / "placement_rotating_view.gif"), fps=args.fps)
        print(f"{model_name}: saved {model_dir / 'placement_rotating_view.gif'}", flush=True)


if __name__ == "__main__":
    main()
