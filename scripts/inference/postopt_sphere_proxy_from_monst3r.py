#!/usr/bin/env python3
"""Fit simple ball trajectories from MonST3R masked depth and COM4D meshes.

This is intentionally a first-pass post-optimization probe for ball-like rigid
objects. It does not try to make the full COM4D mesh explain every observed
point. Instead, it extracts an observed sphere proxy from MonST3R+mask points
and optimizes only a per-frame center plus a shared radius per object.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import trimesh

from inspect_monst3r_masked_points import (
    backproject,
    deterministic_sample,
    discover_object_masks,
    frame_index,
    load_intrinsics,
    load_tum_c2w,
    resize_mask,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--com4d-dynamic-dir", type=Path, required=True)
    ap.add_argument("--monst3r-dir", type=Path, required=True)
    ap.add_argument("--masks-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--objects", nargs="*", default=None, help="Object ids like 000 001. Defaults to all mask objects.")
    ap.add_argument("--conf-min", type=float, default=0.0)
    ap.add_argument("--ignore-conf", action="store_true")
    ap.add_argument("--mask-threshold", type=int, default=127)
    ap.add_argument("--max-points-per-frame", type=int, default=4000)
    ap.add_argument("--min-points", type=int, default=30)
    ap.add_argument("--obs-weight", type=float, default=0.0, help="Weight for the old visible-cloud centroid/radius proxy loss. Usually keep 0.")
    ap.add_argument("--prior-weight", type=float, default=0.25)
    ap.add_argument("--temporal-weight", type=float, default=8.0)
    ap.add_argument("--radius-prior-weight", type=float, default=0.25)
    ap.add_argument("--surface-weight", type=float, default=1.0, help="Weight for visible observed points lying on the optimized sphere surface.")
    ap.add_argument("--freeze-radius", action="store_true", help="Keep each object radius fixed to the COM4D prior in MonST3R coordinates.")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=13)
    return ap.parse_args()


def mesh_vertices(path: Path) -> np.ndarray:
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        return np.asarray(loaded.vertices, dtype=np.float64)

    chunks = []
    for node_name in loaded.graph.nodes_geometry:
        transform, geom_name = loaded.graph[node_name]
        geom = loaded.geometry[geom_name]
        if hasattr(geom, "vertices"):
            verts = np.asarray(geom.vertices, dtype=np.float64)
            verts_h = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float64)], axis=1)
            chunks.append((transform @ verts_h.T).T[:, :3])
    if not chunks:
        raise ValueError(f"No mesh vertices in {path}")
    return np.concatenate(chunks, axis=0)


def mesh_center_radius(path: Path) -> tuple[np.ndarray, float]:
    verts = mesh_vertices(path)
    center = verts.mean(axis=0)
    radius = float(np.median(np.linalg.norm(verts - center[None], axis=1)))
    return center.astype(np.float32), radius


def observed_points_for_frame(
    monst3r_dir: Path,
    mask_path: Path,
    frame: int,
    K: np.ndarray,
    c2w: np.ndarray,
    mask_threshold: int,
    conf_min: float,
    ignore_conf: bool,
) -> np.ndarray:
    depth = np.load(monst3r_dir / f"frame_{frame:04d}.npy").astype(np.float32)
    conf_path = monst3r_dir / f"conf_{frame}.npy"
    conf = np.load(conf_path).astype(np.float32) if conf_path.is_file() else None
    mask = resize_mask(mask_path, depth.shape, mask_threshold)
    return backproject(depth, conf, mask, K, c2w, conf_min, ignore_conf)


def sphere_from_points(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    center = np.median(points, axis=0)
    radii = np.linalg.norm(points - center[None], axis=1)
    radius = float(np.median(radii))
    resid_p95 = float(np.percentile(np.abs(radii - radius), 95))
    return center.astype(np.float32), radius, resid_p95


def estimate_similarity(prior_centers: np.ndarray, obs_centers: np.ndarray, valid: np.ndarray) -> tuple[float, np.ndarray]:
    src = prior_centers[valid]
    dst = obs_centers[valid]
    if len(src) < 2:
        return 1.0, np.zeros(3, dtype=np.float32)
    src_mu = src.mean(axis=0)
    dst_mu = dst.mean(axis=0)
    src_c = src - src_mu
    dst_c = dst - dst_mu
    denom = float(np.sum(src_c * src_c))
    scale = float(np.sum(src_c * dst_c) / max(denom, 1e-12))
    trans = dst_mu - scale * src_mu
    return scale, trans.astype(np.float32)


def robust_l2(x: torch.Tensor, delta: float = 0.01) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1) + delta * delta) - delta


def optimize_proxy(
    prior_centers: np.ndarray,
    prior_radii: np.ndarray,
    obs_centers: np.ndarray,
    obs_radii: np.ndarray,
    obs_points: list[list[np.ndarray]],
    valid: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    centers = torch.tensor(prior_centers, dtype=torch.float32, device=device, requires_grad=True)
    radius_init = np.nanmedian(prior_radii, axis=1)
    radius_init = np.where(np.isfinite(radius_init), radius_init, np.nanmedian(np.where(valid[..., None], obs_radii, np.nan), axis=1))
    log_radii = torch.tensor(
        np.log(np.maximum(radius_init, 1e-6)),
        dtype=torch.float32,
        device=device,
        requires_grad=not args.freeze_radius,
    )

    prior_c = torch.tensor(prior_centers, dtype=torch.float32, device=device)
    prior_r = torch.tensor(prior_radii, dtype=torch.float32, device=device)
    obs_c = torch.tensor(obs_centers, dtype=torch.float32, device=device)
    obs_r = torch.tensor(obs_radii, dtype=torch.float32, device=device)
    valid_t = torch.tensor(valid, dtype=torch.bool, device=device)

    obs_points_t: list[list[torch.Tensor | None]] = []
    for obj_chunks in obs_points:
        obj_t = []
        for pts in obj_chunks:
            if len(pts):
                obj_t.append(torch.tensor(pts, dtype=torch.float32, device=device))
            else:
                obj_t.append(None)
        obs_points_t.append(obj_t)

    params = [centers] if args.freeze_radius else [centers, log_radii]
    opt = torch.optim.Adam(params, lr=args.lr)
    for _ in range(args.steps):
        opt.zero_grad(set_to_none=True)
        radii = torch.exp(log_radii)[:, None]
        loss = torch.tensor(0.0, device=device)

        if args.obs_weight > 0:
            obs_err = robust_l2(centers - obs_c)
            rad_err = (radii - obs_r).abs().squeeze(2)
            loss = loss + args.obs_weight * (obs_err[valid_t].mean() + rad_err[valid_t].mean())

        if args.surface_weight > 0:
            surface_losses = []
            for oi, obj_chunks in enumerate(obs_points_t):
                for ti, pts in enumerate(obj_chunks):
                    if pts is None:
                        continue
                    dist = torch.linalg.norm(pts - centers[oi, ti][None], dim=1)
                    resid = torch.abs(dist - radii[oi, 0])
                    surface_losses.append(torch.quantile(resid, 0.75))
            if surface_losses:
                loss = loss + args.surface_weight * torch.stack(surface_losses).mean()

        prior_err = ((centers - prior_c) ** 2).sum(dim=-1)
        prior_rad_err = ((radii - prior_r) ** 2).squeeze(2)
        loss = loss + args.prior_weight * prior_err.mean()
        loss = loss + args.radius_prior_weight * prior_rad_err.mean()

        if centers.shape[1] >= 3:
            accel = centers[:, 2:] - 2.0 * centers[:, 1:-1] + centers[:, :-2]
            loss = loss + args.temporal_weight * (accel * accel).sum(dim=-1).mean()

        loss.backward()
        opt.step()

    return centers.detach().cpu().numpy(), torch.exp(log_radii).detach().cpu().numpy()


def export_transformed_mesh(src_path: Path, dst_path: Path, src_center: np.ndarray, dst_center: np.ndarray, scale: float) -> None:
    loaded = trimesh.load(src_path, force="scene")
    mat = np.eye(4)
    mat[:3, :3] *= scale
    mat[:3, 3] = dst_center - scale * src_center
    loaded.apply_transform(mat)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    loaded.export(dst_path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    Ks = load_intrinsics(args.monst3r_dir / "pred_intrinsics.txt")
    c2ws = load_tum_c2w(args.monst3r_dir / "pred_traj.txt")
    object_masks = discover_object_masks(args.masks_dir)
    object_ids = args.objects or sorted(object_masks)
    frame_ids = sorted({frame for obj in object_ids for frame in object_masks.get(obj, {})})
    object_to_idx = {obj: i for i, obj in enumerate(object_ids)}

    O, T = len(object_ids), len(frame_ids)
    prior_centers_raw = np.full((O, T, 3), np.nan, dtype=np.float32)
    prior_radii_raw = np.full((O, T, 1), np.nan, dtype=np.float32)
    obs_centers = np.zeros((O, T, 3), dtype=np.float32)
    obs_radii = np.zeros((O, T, 1), dtype=np.float32)
    obs_points: list[list[np.ndarray]] = [[np.empty((0, 3), dtype=np.float32) for _ in range(T)] for _ in range(O)]
    valid = np.zeros((O, T), dtype=bool)
    rows: list[dict[str, object]] = []

    for oi, obj_id in enumerate(object_ids):
        for ti, frame in enumerate(frame_ids):
            mesh_path = args.com4d_dynamic_dir / f"object_{obj_id}" / f"frame_{frame:03d}.glb"
            if mesh_path.is_file():
                c, r = mesh_center_radius(mesh_path)
                prior_centers_raw[oi, ti] = c
                prior_radii_raw[oi, ti, 0] = r

            mask_path = object_masks.get(obj_id, {}).get(frame)
            if mask_path is None or frame >= len(Ks) or frame >= len(c2ws):
                continue
            pts = observed_points_for_frame(
                args.monst3r_dir,
                mask_path,
                frame,
                Ks[frame],
                c2ws[frame],
                args.mask_threshold,
                args.conf_min,
                args.ignore_conf,
            )
            pts = deterministic_sample(pts, args.max_points_per_frame, rng)
            if len(pts) < args.min_points:
                rows.append({"object_id": obj_id, "frame": frame, "valid": False, "num_obs_points": int(len(pts))})
                continue
            c, r, resid = sphere_from_points(pts)
            obs_centers[oi, ti] = c
            obs_radii[oi, ti, 0] = r
            obs_points[oi][ti] = pts
            valid[oi, ti] = True
            rows.append({
                "object_id": obj_id,
                "frame": frame,
                "valid": True,
                "num_obs_points": int(len(pts)),
                "obs_center_x": float(c[0]),
                "obs_center_y": float(c[1]),
                "obs_center_z": float(c[2]),
                "obs_radius": float(r),
                "obs_radius_resid_p95": float(resid),
            })

    mesh_valid = np.isfinite(prior_centers_raw).all(axis=2) & np.isfinite(prior_radii_raw[..., 0])
    fit_valid = valid & mesh_valid
    scale, trans = estimate_similarity(prior_centers_raw, obs_centers, fit_valid)
    prior_centers = scale * prior_centers_raw + trans
    prior_radii = abs(scale) * prior_radii_raw
    prior_centers = np.where(np.isfinite(prior_centers), prior_centers, obs_centers)
    prior_radii = np.where(np.isfinite(prior_radii), prior_radii, np.maximum(obs_radii, 1e-6))

    opt_centers, opt_radii = optimize_proxy(prior_centers, prior_radii, obs_centers, obs_radii, obs_points, valid, args)

    metric_rows: list[dict[str, object]] = []
    for oi, obj_id in enumerate(object_ids):
        for ti, frame in enumerate(frame_ids):
            mesh_path = args.com4d_dynamic_dir / f"object_{obj_id}" / f"frame_{frame:03d}.glb"
            if mesh_path.is_file() and np.isfinite(prior_centers_raw[oi, ti]).all():
                mesh_scale = float(opt_radii[oi, 0] / max(float(prior_radii_raw[oi, ti, 0]), 1e-8))
                export_transformed_mesh(
                    mesh_path,
                    args.output_dir / "dynamic" / f"object_{obj_id}" / f"frame_{frame:03d}.glb",
                    prior_centers_raw[oi, ti],
                    opt_centers[oi, ti],
                    mesh_scale,
                )
            row = {
                "object_id": obj_id,
                "frame": frame,
                "valid_obs": bool(valid[oi, ti]),
                "prior_center_x": float(prior_centers[oi, ti, 0]),
                "prior_center_y": float(prior_centers[oi, ti, 1]),
                "prior_center_z": float(prior_centers[oi, ti, 2]),
                "opt_center_x": float(opt_centers[oi, ti, 0]),
                "opt_center_y": float(opt_centers[oi, ti, 1]),
                "opt_center_z": float(opt_centers[oi, ti, 2]),
                "prior_radius": float(prior_radii[oi, ti, 0]),
                "opt_radius": float(opt_radii[oi, 0]),
            }
            if valid[oi, ti]:
                row["obs_center_error"] = float(np.linalg.norm(opt_centers[oi, ti] - obs_centers[oi, ti]))
                row["prior_center_deviation"] = float(np.linalg.norm(opt_centers[oi, ti] - prior_centers[oi, ti]))
                row["obs_radius_error"] = float(abs(opt_radii[oi, 0] - obs_radii[oi, ti, 0]))
            metric_rows.append(row)


    # The COM4D render/eval utilities expect combined per-frame scenes in
    # dynamic/dynamic_scene_frame_*.glb in addition to per-object tracks.
    for frame in frame_ids:
        scene = trimesh.Scene()
        for obj_id in object_ids:
            object_path = args.output_dir / "dynamic" / f"object_{obj_id}" / f"frame_{frame:03d}.glb"
            if object_path.is_file():
                loaded = trimesh.load(object_path, force="scene", process=False)
                if isinstance(loaded, trimesh.Scene):
                    for idx, geom in enumerate(loaded.dump(concatenate=False)):
                        if isinstance(geom, trimesh.Trimesh) and len(geom.vertices):
                            scene.add_geometry(geom, geom_name=f"object_{obj_id}_{idx}")
                elif isinstance(loaded, trimesh.Trimesh):
                    scene.add_geometry(loaded, geom_name=f"object_{obj_id}")
        if len(scene.geometry):
            scene.export(args.output_dir / "dynamic" / f"dynamic_scene_frame_{frame:03d}.glb")

    with (args.output_dir / "fit_observations.csv").open("w", newline="", encoding="utf-8") as handle:
        keys = sorted(set().union(*(row.keys() for row in rows))) if rows else ["object_id", "frame"]
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "optimized_proxy.csv").open("w", newline="", encoding="utf-8") as handle:
        keys = sorted(set().union(*(row.keys() for row in metric_rows)))
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(metric_rows)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "object_ids": object_ids,
            "frames": frame_ids,
            "global_com4d_to_monst3r_scale": scale,
            "global_com4d_to_monst3r_translation": trans.tolist(),
            "valid_observations": int(valid.sum()),
            "total_observations": int(valid.size),
            "surface_weight": args.surface_weight,
            "obs_weight": args.obs_weight,
            "freeze_radius": bool(args.freeze_radius),
        }, handle, indent=2)

    print(f"Wrote sphere-proxy post-optimization to {args.output_dir}")
    print(json.dumps(json.loads((args.output_dir / "summary.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
