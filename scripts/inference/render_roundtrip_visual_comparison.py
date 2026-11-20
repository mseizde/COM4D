#!/usr/bin/env python3
"""Render and compose SAM3D/TriPoSG/COM4D/GT roundtrip comparison panels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.utils.render_utils import render_views_around_mesh


VIEW_LABELS = ("front-right", "rear-right", "rear-left", "front-left")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sam-mesh", type=Path, required=True)
    parser.add_argument("--triposg-mesh", type=Path, required=True)
    parser.add_argument("--gt-mesh", type=Path, required=True)
    parser.add_argument("--com4d-mesh", type=Path)
    parser.add_argument("--output-name", default="visual_comparison.png")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--radius", type=float, default=3.5)
    parser.add_argument("--fov", type=float, default=40.0)
    parser.add_argument("--camera-height", type=float, default=0.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_mesh(path: Path) -> trimesh.Trimesh:
    scene = trimesh.load(path, force="scene")
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError(f"No mesh geometry in {path}")
    return trimesh.util.concatenate(meshes)


def normalize_like_panel(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    center = bounds.mean(axis=0)
    extent = float((bounds[1] - bounds[0]).max())
    mesh.apply_translation(-center)
    mesh.apply_scale(2.0 / max(extent, 1e-8))
    return mesh


def make_panel(
    mesh_path: Path,
    title: str,
    out_path: Path,
    *,
    image_size: int,
    radius: float,
    fov: float,
    camera_height: float,
    force: bool,
) -> Image.Image:
    if out_path.exists() and not force:
        return Image.open(out_path).convert("RGB")

    mesh = normalize_like_panel(load_mesh(mesh_path))
    frames = render_views_around_mesh(
        mesh,
        num_views=4,
        radius=radius,
        camera_height=camera_height,
        image_size=(image_size, image_size),
        fov=fov,
        bg_color=(1.0, 1.0, 1.0, 1.0),
    )
    frames = [frame.convert("RGB") for frame in frames]
    panel = Image.new("RGB", (image_size * 2, image_size * 2), "white")
    positions = ((0, 0), (image_size, 0), (0, image_size), (image_size, image_size))
    for frame, position in zip(frames, positions):
        panel.paste(frame, position)

    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    draw.text((6, 6), title, fill=(20, 20, 20), font=font)
    label_y = (36, 36, image_size + 10, image_size + 10)
    for label, (x, _), y in zip(VIEW_LABELS, positions, label_y):
        draw.text((x + 6, y), label, fill=(20, 20, 20), font=font)

    panel.save(out_path)
    return panel


def compose(panels: Sequence[Image.Image], out_path: Path) -> None:
    width = sum(panel.width for panel in panels)
    height = max(panel.height for panel in panels) + 42
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 42))
        x += panel.width
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, Path, str]] = [
        ("SAM3D source", args.sam_mesh, "sam_views.png"),
        ("TriPoSG VAE round trip", args.triposg_mesh, "triposg_views.png"),
    ]
    if args.com4d_mesh is not None:
        specs.append(("COM4D prediction from view", args.com4d_mesh, "com4d_views.png"))
    specs.append(("3D-FUTURE GT (normalized, unaligned)", args.gt_mesh, "gt_views.png"))

    panels = [
        make_panel(
            mesh_path,
            title,
            args.output_dir / filename,
            image_size=args.image_size,
            radius=args.radius,
            fov=args.fov,
            camera_height=args.camera_height,
            force=args.force,
        )
        for title, mesh_path, filename in specs
    ]
    compose(panels, args.output_dir / args.output_name)


if __name__ == "__main__":
    main()
