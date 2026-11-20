#!/usr/bin/env python3
"""Encode a SAM3D mesh with TripoSG VAE, decode it, and evaluate the round trip."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.models.autoencoders import TripoSGVAEModel
from src.utils.inference_utils import hierarchical_extract_geometry


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gt-mesh", type=Path)
    p.add_argument("--weights", type=Path, default=REPO / "pretrained_weights/TripoSG")
    p.add_argument("--surface-points", type=int, default=204800)
    p.add_argument("--metric-points", type=int, default=100000)
    p.add_argument("--num-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dense-depth", type=int, default=8)
    p.add_argument("--hierarchical-depth", type=int, default=9)
    return p.parse_args()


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


def normalize(mesh: trimesh.Trimesh):
    mesh = mesh.copy()
    center = mesh.bounding_box.centroid.astype(np.float64)
    max_extent = float(mesh.extents.max())
    scale = 2.0 / max(max_extent, 1e-8)
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)
    return mesh, center, scale


def sample_surface(mesh, count, seed):
    points, faces = trimesh.sample.sample_surface(mesh, count, seed=np.random.default_rng(seed))
    normals = mesh.face_normals[faces]
    return points.astype(np.float32), normals.astype(np.float32)


def distances(a, b):
    ab = cKDTree(b).query(a, workers=-1)[0]
    ba = cKDTree(a).query(b, workers=-1)[0]
    return ab, ba


def metrics(reference, prediction, count, seed):
    a, an = sample_surface(reference, count, seed)
    b, bn = sample_surface(prediction, count, seed + 1)
    tree_b = cKDTree(b)
    ab, idx_ab = tree_b.query(a, workers=-1)
    tree_a = cKDTree(a)
    ba, idx_ba = tree_a.query(b, workers=-1)
    normal = 0.5 * (np.abs(np.sum(an * bn[idx_ab], axis=1)).mean() + np.abs(np.sum(bn * an[idx_ba], axis=1)).mean())
    result = {
        "chamfer_l1": float(ab.mean() + ba.mean()),
        "chamfer_l2": float((ab**2).mean() + (ba**2).mean()),
        "normal_consistency_abs": float(normal),
    }
    for threshold in (0.01, 0.02, 0.05, 0.1):
        precision = float((ba < threshold).mean())
        recall = float((ab < threshold).mean())
        result[f"fscore_{threshold:g}"] = 2 * precision * recall / max(precision + recall, 1e-12)
    return result


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = load_mesh(args.mesh)
    source_norm, center, scale = normalize(source)
    points, normals = sample_surface(source_norm, args.surface_points, args.seed)
    np.savez_compressed(args.output_dir / "surface_samples.npz", surface_points=points, surface_normals=normals)
    source_norm.export(args.output_dir / "sam_normalized.glb")

    device = torch.device("cuda")
    dtype = torch.float16
    vae = TripoSGVAEModel.from_pretrained(args.weights, subfolder="vae").to(device=device, dtype=dtype).eval()
    surface = torch.from_numpy(np.concatenate([points, normals], axis=1))[None].to(device=device, dtype=dtype)
    with torch.no_grad():
        posterior = vae.encode(surface, num_tokens=args.num_tokens, seed=args.seed).latent_dist
        latent = posterior.mode()
    torch.save(latent.float().cpu(), args.output_dir / "latent.pt")
    vae.set_flash_decoder()
    geometric_func = lambda x: vae.decode(latent, sampled_points=x).sample
    vertices, faces = hierarchical_extract_geometry(
        geometric_func,
        device,
        dtype=dtype,
        bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
        dense_octree_depth=args.dense_depth,
        hierarchical_octree_depth=args.hierarchical_depth,
        max_num_expanded_coords=100000000,
    )
    decoded_norm = trimesh.Trimesh(vertices.astype(np.float32), faces, process=False)
    decoded_norm.export(args.output_dir / "triposg_decoded_normalized.glb")
    decoded_local = decoded_norm.copy()
    decoded_local.apply_scale(1.0 / scale)
    decoded_local.apply_translation(center)
    decoded_local.export(args.output_dir / "triposg_decoded_sam_local.glb")

    report = {
        "source_mesh": str(args.mesh.resolve()),
        "normalization": {"center": center.tolist(), "scale": scale},
        "surface_points": args.surface_points,
        "num_tokens": args.num_tokens,
        "latent_shape": list(latent.shape),
        "sam_to_triposg_roundtrip": metrics(source_norm, decoded_norm, args.metric_points, args.seed),
    }
    if args.gt_mesh:
        gt_norm, _, _ = normalize(load_mesh(args.gt_mesh))
        gt_norm.export(args.output_dir / "gt_normalized.glb")
        report["sam_vs_gt_unaligned"] = metrics(gt_norm, source_norm, args.metric_points, args.seed)
        report["triposg_vs_gt_unaligned"] = metrics(gt_norm, decoded_norm, args.metric_points, args.seed)
        report["gt_note"] = "GT comparisons are normalized but not rigidly aligned; use cautiously if canonical axes differ."
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
