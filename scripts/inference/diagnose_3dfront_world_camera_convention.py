#!/usr/bin/env python3
"""Diagnose 3D-FRONT world mesh to camera convention mismatches.

The SAM3D audit has two different sanity checks:

* corrected_overlay.png projects the SAM prediction in SAM/PyTorch3D camera
  coordinates.
* gt_world_camera_overlay.png projects the exported GT world mesh through the
  recorded camera_to_world matrix.

If the second overlay is bad, raw world-frame pose metrics are not meaningful.
This script brute-forces simple signed-axis basis changes for the GT world mesh
and reports which convention best projects onto the GT mask.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--top-k", type=int, default=10)
    return p.parse_args()


def scene_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene")
    meshes = []
    for node in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node]
        mesh = loaded.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError(f"No mesh geometry in {path}")
    return trimesh.util.concatenate(meshes)


def intrinsic(angle_x: float, width: int, height: int) -> np.ndarray:
    fx = 0.5 * width / math.tan(0.5 * angle_x)
    return np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]])


def project_blender_camera(points: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    depth = -points[:, 2]
    uv = np.empty((len(points), 2), dtype=np.float64)
    uv[:, 0] = k[0, 2] + k[0, 0] * points[:, 0] / depth
    uv[:, 1] = k[1, 2] - k[1, 1] * points[:, 1] / depth
    return uv, depth


def rasterize_silhouette(vertices: np.ndarray, faces: np.ndarray, k: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    uv, depth = project_blender_camera(vertices, k)
    h, w = shape
    output = np.zeros((h, w), dtype=np.uint8)
    for face in faces:
        if not np.all(np.isfinite(uv[face])) or np.any(depth[face] <= 1.0e-6):
            continue
        polygon = np.rint(uv[face]).astype(np.int32)
        if polygon[:, 0].max() < 0 or polygon[:, 0].min() >= w:
            continue
        if polygon[:, 1].max() < 0 or polygon[:, 1].min() >= h:
            continue
        cv2.fillConvexPoly(output, polygon, 1)
    return output.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def save_overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray, path: Path) -> None:
    out = image.astype(np.float32)
    out[gt] = 0.55 * out[gt] + 0.45 * np.array([0.0, 255.0, 0.0], dtype=np.float32)
    out[pred] = 0.55 * out[pred] + 0.45 * np.array([255.0, 0.0, 0.0], dtype=np.float32)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)


def matrix4(linear: np.ndarray, translation: np.ndarray | None = None) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = linear
    if translation is not None:
        out[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return out


def signed_permutation_matrices() -> list[tuple[str, np.ndarray]]:
    matrices = []
    axes = "XYZ"
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            name_parts = []
            for dst, src in enumerate(perm):
                mat[dst, src] = signs[dst]
                name_parts.append(("-" if signs[dst] < 0 else "+") + axes[src])
            matrices.append((",".join(name_parts), mat))
    return matrices


def transformed_projection_iou(
    mesh: trimesh.Trimesh,
    linear: np.ndarray,
    c2w: np.ndarray,
    k: np.ndarray,
    mask: np.ndarray,
    mode: str,
) -> tuple[float, np.ndarray]:
    candidate = mesh.copy()
    basis = matrix4(linear)
    if mode == "mesh_basis_then_world_to_camera":
        transform = np.linalg.inv(c2w) @ basis
    elif mode == "camera_basis_then_world_to_camera":
        transform = basis @ np.linalg.inv(c2w)
    elif mode == "world_to_camera_after_c2w_basis":
        transform = np.linalg.inv(c2w @ basis)
    elif mode == "basis_c2w_then_inverse":
        transform = np.linalg.inv(basis @ c2w)
    else:
        raise ValueError(mode)
    candidate.apply_transform(transform)
    pred = rasterize_silhouette(candidate.vertices, candidate.faces, k, mask.shape)
    return mask_iou(mask, pred), pred


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    samples = {sample["id"]: sample for sample in manifest["samples"]}
    sample = samples[args.sample]
    gt = sample["gt"]

    image_path = Path(sample["image"])
    local_image = Path("assets/sam3d_teacher_audit_3dfront/samples") / args.sample / "gt_image_rgba.png"
    if local_image.exists():
        image = np.asarray(Image.open(local_image).convert("RGB"))
    else:
        image = np.asarray(Image.open(image_path).convert("RGB"))
    mask = np.asarray(Image.open(sample["mask"]).convert("L")) > 127
    h, w = mask.shape
    k = intrinsic(float(gt["camera_angle_x"]), w, h)
    c2w = np.asarray(gt["camera_to_world"], dtype=np.float64)
    mesh = scene_mesh(Path(gt["world_mesh"]))

    out_dir = args.output_dir / args.sample
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [
        "mesh_basis_then_world_to_camera",
        "camera_basis_then_world_to_camera",
        "world_to_camera_after_c2w_basis",
        "basis_c2w_then_inverse",
    ]
    records = []
    for mode in modes:
        for name, mat in signed_permutation_matrices():
            iou, _pred = transformed_projection_iou(mesh, mat, c2w, k, mask, mode)
            records.append(
                {
                    "mode": mode,
                    "basis_name": name,
                    "det": float(np.linalg.det(mat)),
                    "iou": iou,
                    "basis": mat.tolist(),
                }
            )
    records.sort(key=lambda item: item["iou"], reverse=True)

    for rank, record in enumerate(records[: args.top_k], start=1):
        iou, pred = transformed_projection_iou(
            mesh,
            np.asarray(record["basis"], dtype=np.float64),
            c2w,
            k,
            mask,
            record["mode"],
        )
        save_overlay(image, mask, pred, out_dir / f"rank_{rank:02d}_iou_{iou:.4f}.png")

    baseline, baseline_pred = transformed_projection_iou(mesh, np.eye(3), c2w, k, mask, "mesh_basis_then_world_to_camera")
    save_overlay(image, mask, baseline_pred, out_dir / f"baseline_iou_{baseline:.4f}.png")
    (out_dir / "basis_search.json").write_text(json.dumps({"baseline_iou": baseline, "top": records[: args.top_k]}, indent=2) + "\n")
    print(json.dumps({"baseline_iou": baseline, "best": records[0]}, indent=2))


if __name__ == "__main__":
    main()
