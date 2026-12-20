#!/usr/bin/env python3
"""Render deterministic multi-view PNG previews for SAM 3D GLB predictions."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=512)
    return p.parse_args()


def load_meshes(path: Path) -> list[trimesh.Trimesh]:
    scene = trimesh.load(path, force="scene")
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError(f"No geometry in {path}")
    return meshes


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = true_up
    pose[:3, 2] = -forward
    pose[:3, 3] = eye
    return pose


def render_contact_sheet(mesh_path: Path, output: Path, size: int = 512) -> None:
    meshes = load_meshes(mesh_path)
    combined = trimesh.util.concatenate(meshes)
    center = combined.bounds.mean(axis=0)
    extent = max(float(combined.extents.max()), 1.0e-4)
    scene = pyrender.Scene(bg_color=[245, 245, 245, 255], ambient_light=[0.45, 0.45, 0.45])
    for mesh in meshes:
        if mesh.visual.kind not in ("vertex", "face"):
            mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=[170, 190, 215, 255])
        scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
    camera = pyrender.PerspectiveCamera(yfov=math.radians(38.0), aspectRatio=1.0)
    camera_node = scene.add(camera, pose=np.eye(4))
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    light_node = scene.add(light, pose=np.eye(4))
    renderer = pyrender.OffscreenRenderer(size, size)
    views = [(35, 25, "front-right"), (125, 25, "rear-right"), (215, 25, "rear-left"), (305, 25, "front-left")]
    panels = []
    try:
        distance = extent * 2.5
        for azimuth, elevation, label in views:
            az = math.radians(azimuth)
            el = math.radians(elevation)
            eye = center + distance * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            pose = look_at(eye, center, np.array([0.0, 0.0, 1.0]))
            scene.set_pose(camera_node, pose)
            scene.set_pose(light_node, pose)
            color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            panel = Image.fromarray(color).convert("RGB")
            ImageDraw.Draw(panel).rectangle((0, 0, size, 30), fill=(255, 255, 255))
            ImageDraw.Draw(panel).text((10, 8), label, fill=(20, 20, 20))
            panels.append(panel)
    finally:
        renderer.delete()
    sheet = Image.new("RGB", (size * 2, size * 2), "white")
    for index, panel in enumerate(panels):
        sheet.paste(panel, ((index % 2) * size, (index // 2) * size))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


if __name__ == "__main__":
    args = parse_args()
    render_contact_sheet(args.mesh, args.output, args.size)
