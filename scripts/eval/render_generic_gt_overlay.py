#!/usr/bin/env python3
"""Render aligned predictions against per-frame GT meshes.

Supports translucent GT surfaces, sampled surface points, or explicit edge tubes.
The source panel is checked before rendering so every output frame has the same
dimensions and a matching input-video frame.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.utils.metric_utils import load_mesh_or_scene, scene_to_single_mesh
from src.utils.render_utils import (
    compute_global_center_and_radius,
    create_camera_pose_on_sphere,
    export_renderings,
    get_offscreen_renderer,
    render,
)
import pyrender


FRAME_RE = re.compile(r"(\d+)\.glb$")


def frame_index(path: Path) -> int:
    match = FRAME_RE.search(path.name)
    if match is None:
        raise ValueError(f"Cannot parse frame index from {path}")
    return int(match.group(1))


def edge_tube_mesh(mesh: trimesh.Trimesh, max_edges: int, radius_fraction: float) -> trimesh.Trimesh:
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    if len(edges) > max_edges:
        ids = np.sort(np.random.default_rng(0).choice(len(edges), size=max_edges, replace=False))
        edges = edges[ids]
    endpoints = np.asarray(mesh.vertices, dtype=np.float64)[edges]
    start, end = endpoints[:, 0], endpoints[:, 1]
    direction = end - start
    lengths = np.linalg.norm(direction, axis=1)
    valid = lengths > 1e-10
    start, end, direction, lengths = start[valid], end[valid], direction[valid], lengths[valid]
    direction /= lengths[:, None]
    helper_axis = np.argmin(np.abs(direction), axis=1)
    helper = np.eye(3, dtype=np.float64)[helper_axis]
    u = np.cross(direction, helper)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    radius = max(float(np.linalg.norm(bounds[1] - bounds[0])) * radius_fraction, 1e-5)
    u *= radius
    v = np.cross(direction, u)
    offsets = np.stack([u + v, u - v, -u - v, -u + v], axis=1)
    vertices = np.concatenate([start[:, None, :] + offsets, end[:, None, :] + offsets], axis=1)
    n = len(vertices)
    faces = []
    for side in range(4):
        nxt = (side + 1) % 4
        a, b, c, d = side, nxt, nxt + 4, side + 4
        faces.extend([[a, b, c], [a, c, d]])
    faces = np.asarray(faces, dtype=np.int64)[None, :, :] + (np.arange(n, dtype=np.int64)[:, None, None] * 8)
    wire = trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=faces.reshape(-1, 3), process=False)
    wire.visual = trimesh.visual.ColorVisuals(
        mesh=wire, vertex_colors=np.tile(np.asarray([0, 220, 255, 255], dtype=np.uint8), (len(wire.vertices), 1))
    )
    return wire


def point_splat_mesh(mesh: trimesh.Trimesh, max_points: int, radius_fraction: float) -> trimesh.Trimesh:
    points = np.asarray(mesh.vertices, dtype=np.float64)
    if len(points) > max_points:
        ids = np.sort(np.random.default_rng(0).choice(len(points), size=max_points, replace=False))
        points = points[ids]
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    radius = max(float(np.linalg.norm(bounds[1] - bounds[0])) * radius_fraction, 1e-5)
    sphere = trimesh.creation.icosphere(subdivisions=0, radius=radius)
    vertices = sphere.vertices[None, :, :] + points[:, None, :]
    faces = sphere.faces[None, :, :] + np.arange(len(points), dtype=np.int64)[:, None, None] * len(sphere.vertices)
    splats = trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=faces.reshape(-1, 3), process=False)
    splats.visual = trimesh.visual.ColorVisuals(
        mesh=splats, vertex_colors=np.tile(np.asarray([0, 220, 255, 255], dtype=np.uint8), (len(splats.vertices), 1))
    )
    return splats


def load_image(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def faded_overlay(pred: Image.Image, gt: Image.Image, gt_alpha: float, prediction_alpha: float) -> Image.Image:
    pred = pred.convert("RGB")
    gt = gt.convert("RGB")
    faded = Image.blend(Image.new("RGB", pred.size, "white"), pred, prediction_alpha)
    gt_array = np.asarray(gt, dtype=np.uint8)
    # Pyrender uses a white background. Distance from white provides a soft
    # coverage mask, then gt_alpha gives the GT a consistent translucent tint.
    coverage = (255 - gt_array.min(axis=2)).astype(np.float32) / 255.0
    mask_values = np.clip(coverage * (255.0 * gt_alpha), 0.0, 255.0)
    mask = Image.fromarray(mask_values.astype(np.uint8))
    return Image.composite(gt, faded, mask)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True, help="Directory containing per-frame frame_*.glb GT meshes.")
    ap.add_argument("--alignment-metadata", type=Path, required=True, help="Reconstruction metrics JSON with pred_to_gt_transform.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--source-frames-dir", type=Path, default=None)
    ap.add_argument(
        "--source-frame-offset", type=int, default=0,
        help="Input-video frame index = prediction frame + offset; must point to an existing frame for every rendered prediction.",
    )
    ap.add_argument("--source-frame-pattern", default="frame_{index:04d}.png")
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--render-size", type=int, default=512)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--azimuth", type=float, default=35.0)
    ap.add_argument("--elevation", type=float, default=20.0)
    ap.add_argument("--fit-scale", type=float, default=2.2)
    ap.add_argument("--gt-render-mode", choices=("surface", "points", "edges"), default="surface")
    ap.add_argument("--max-gt-edges", type=int, default=4000)
    ap.add_argument("--edge-radius-fraction", type=float, default=0.0025)
    ap.add_argument("--max-gt-points", type=int, default=5000)
    ap.add_argument("--point-radius-fraction", type=float, default=0.0025)
    ap.add_argument("--gt-alpha", type=float, default=0.42, help="Opacity of the GT surface/point/edge layer in the overlay.")
    ap.add_argument("--prediction-alpha", type=float, default=0.72)
    args = ap.parse_args()

    summary = json.loads(args.alignment_metadata.read_text())
    summary = summary.get("summary", summary)
    transform = np.asarray(summary.get("pred_to_gt_transform"), dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Alignment metadata must contain a finite 4x4 pred_to_gt_transform")

    pred_dir = args.pred_dir / "dynamic"
    pred_paths = sorted(pred_dir.glob("dynamic_scene_frame_*.glb"), key=frame_index)
    gt_by_frame = {frame_index(path): path for path in args.gt_dir.glob("frame_*.glb")}
    common = [(path, frame_index(path), gt_by_frame[frame_index(path)]) for path in pred_paths if frame_index(path) in gt_by_frame]
    common = common[:: max(1, args.frame_stride)]
    if args.max_frames > 0:
        common = common[: args.max_frames]
    if not common:
        raise FileNotFoundError("No matching prediction dynamic_scene_frame_*.glb and GT frame_*.glb files")

    source_paths = None
    if args.source_frames_dir is not None:
        source_paths = [
            args.source_frames_dir / args.source_frame_pattern.format(index=idx + args.source_frame_offset)
            for _, idx, _ in common
        ]
        missing_sources = [path for path in source_paths if not path.is_file()]
        if missing_sources:
            examples = ", ".join(str(path) for path in missing_sources[:3])
            raise FileNotFoundError(
                f"Missing {len(missing_sources)} source video frame(s), for example {examples}. "
                "Check --source-frame-offset and --source-frame-pattern; refusing to write a GIF with mismatched panel sizes."
            )

    pairs = []
    reference_scenes = []
    for pred_path, idx, gt_path in common:
        pred = scene_to_single_mesh(load_mesh_or_scene(pred_path)).copy()
        pred.apply_transform(transform)
        pred.visual = trimesh.visual.ColorVisuals(
            mesh=pred,
            vertex_colors=np.tile(np.asarray([230, 135, 120, 255], dtype=np.uint8), (len(pred.vertices), 1)),
        )
        gt = scene_to_single_mesh(load_mesh_or_scene(gt_path)).copy()
        gt.visual = trimesh.visual.ColorVisuals(
            mesh=gt,
            vertex_colors=np.tile(np.asarray([0, 190, 245, 255], dtype=np.uint8), (len(gt.vertices), 1)),
        )
        if args.gt_render_mode == "edges":
            overlay_geometry = edge_tube_mesh(gt, args.max_gt_edges, args.edge_radius_fraction)
        elif args.gt_render_mode == "points":
            overlay_geometry = point_splat_mesh(gt, args.max_gt_points, args.point_radius_fraction)
        else:
            overlay_geometry = gt
        pred_scene, gt_scene = trimesh.Scene(pred), trimesh.Scene(overlay_geometry)
        pairs.append((idx, pred_scene, gt_scene))
        reference = trimesh.Scene()
        reference.add_geometry(pred.copy(), geom_name="prediction")
        reference.add_geometry(overlay_geometry.copy(), geom_name=f"gt_{args.gt_render_mode}")
        reference_scenes.append(reference)

    center, radius = compute_global_center_and_radius(reference_scenes)
    camera_radius = max(float(args.fit_scale) * radius, 1e-4)
    camera_pose = create_camera_pose_on_sphere(args.azimuth, args.elevation, camera_radius)
    size = int(args.render_size)
    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(55.0), aspectRatio=1.0, znear=0.01, zfar=max(100.0, 20.0 * camera_radius))
    renderer = get_offscreen_renderer(size, size)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)

    frames = []
    for pair_index, (idx, pred_scene, gt_scene) in enumerate(pairs):
        pred_scene.apply_translation(-center)
        gt_scene.apply_translation(-center)
        pred_render_scene = pyrender.Scene.from_trimesh_scene(pred_scene)
        gt_render_scene = pyrender.Scene.from_trimesh_scene(gt_scene)
        pred_render_scene.bg_color = np.ones(4, dtype=np.float32)
        gt_render_scene.bg_color = np.ones(4, dtype=np.float32)
        pred_img, _ = render(
            pred_render_scene, renderer, camera, camera_pose, light, return_type="pil",
        )
        gt_img, _ = render(
            gt_render_scene, renderer, camera, camera_pose, light, return_type="pil",
        )
        overlay = faded_overlay(pred_img, gt_img, args.gt_alpha, args.prediction_alpha)
        if source_paths is not None:
            source = load_image(source_paths[pair_index], size)
            panel = Image.new("RGB", (2 * size, size), "white")
            panel.paste(source, (0, 0))
            panel.paste(overlay, (size, 0))
            overlay = panel
        frames.append(overlay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_renderings(frames, str(args.output), fps=args.fps)
    print(f"Rendered {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
