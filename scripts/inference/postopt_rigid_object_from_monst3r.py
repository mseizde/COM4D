#!/usr/bin/env python3
"""Rigid-object trajectory refinement from MonST3R masked depth.

This is the geometry-general successor to ``postopt_sphere_proxy_from_monst3r``.
For every object it chooses one COM4D mesh as a canonical shape, estimates an
SE(3) prior track from the COM4D frame meshes, and refines that track against
the *visible* MonST3R points.  The observation term is deliberately one-way:
observations must be explained by the canonical surface, while unseen portions
of the complete COM4D mesh are not penalized.

Two observation backends are supported:

* ``mesh``: alternating robust observation-to-sampled-surface ICP;
* ``sdf``: differentiable trilinear queries of a saved pre-marching-cubes
  COM4D field (zero is the surface).

After fitting, accepted observations are transformed to the canonical object
frame and voxel-fused into a persistent PLY/NPZ object map.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree

from inspect_monst3r_masked_points import (
    backproject,
    deterministic_sample,
    discover_object_masks,
    load_intrinsics,
    load_tum_c2w,
    resize_mask,
)


@dataclass
class CanonicalObject:
    object_id: str
    frame: int
    mesh: trimesh.Trimesh
    raw_center: np.ndarray
    surface: np.ndarray
    field: np.ndarray | None = None
    field_bounds: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--com4d-dynamic-dir", type=Path, required=True)
    p.add_argument("--monst3r-dir", type=Path, required=True)
    p.add_argument("--masks-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--objects", nargs="*", default=None)
    p.add_argument("--backend", choices=("mesh", "sdf", "auto"), default="auto")
    p.add_argument("--sdf-dir", type=Path, default=None,
                   help="Optional directory containing object_ID.npz files with field and bounds arrays.")
    p.add_argument("--canonical-frame", type=int, default=None,
                   help="Use this frame when present; otherwise use the first available mesh.")
    p.add_argument("--surface-points", type=int, default=20000)
    p.add_argument("--max-points-per-frame", type=int, default=4000)
    p.add_argument("--min-points", type=int, default=30)
    p.add_argument("--mask-threshold", type=int, default=127)
    p.add_argument("--conf-min", type=float, default=0.0)
    p.add_argument("--ignore-conf", action="store_true")
    p.add_argument("--mask-erosion-pixels", type=int, default=2)
    p.add_argument("--boundary-falloff-pixels", type=float, default=5.0)
    p.add_argument("--registration-outer-steps", type=int, default=4)
    p.add_argument("--registration-inner-steps", type=int, default=100)
    p.add_argument("--registration-obs-weight", type=float, default=5.0)
    p.add_argument("--registration-translation-prior-weight", type=float, default=0.25)
    p.add_argument("--registration-rotation-prior-weight", type=float, default=0.5)
    p.add_argument("--outer-steps", type=int, default=6)
    p.add_argument("--inner-steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--obs-weight", type=float, default=1.0)
    p.add_argument("--translation-prior-weight", type=float, default=2.0)
    p.add_argument("--rotation-prior-weight", type=float, default=2.0)
    p.add_argument("--translation-accel-weight", type=float, default=250.0)
    p.add_argument("--rotation-accel-weight", type=float, default=25.0)
    p.add_argument("--robust-delta", type=float, default=0.02)
    p.add_argument("--max-correspondence-distance", type=float, default=0.15)
    p.add_argument("--correspondence-quantile", type=float, default=0.9)
    p.add_argument("--map-voxel-size", type=float, default=0.01)
    p.add_argument("--map-max-surface-distance", type=float, default=0.05)
    p.add_argument("--frame-median-residual-max", type=float, default=0.006)
    p.add_argument("--frame-p95-residual-max", type=float, default=0.015)
    p.add_argument("--frame-min-inlier-ratio", type=float, default=0.5)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def as_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded.copy()
    pieces = [g for g in loaded.dump(concatenate=False)
              if isinstance(g, trimesh.Trimesh) and len(g.vertices)]
    if not pieces:
        raise ValueError(f"No mesh geometry in {path}")
    return trimesh.util.concatenate(pieces)


def sample_surface(mesh: trimesh.Trimesh, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=rng)
    return np.asarray(points, dtype=np.float32)


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares Sim(3), mapping row-vector ``src`` to ``dst``."""
    if len(src) == 0:
        raise ValueError("Cannot estimate COM4D-to-MonST3R alignment without any paired observations")
    if len(src) < 3:
        scale = float(np.std(dst) / max(np.std(src), 1e-8)) if len(src) else 1.0
        return scale, np.eye(3, dtype=np.float32), (dst.mean(0) - scale * src.mean(0)).astype(np.float32)
    x, y = src - src.mean(0), dst - dst.mean(0)
    u, singular, vt = np.linalg.svd((y.T @ x) / len(src))
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = float((singular * sign).sum() / max(np.mean(np.sum(x * x, axis=1)), 1e-12))
    translation = dst.mean(0) - scale * (rotation @ src.mean(0))
    return scale, rotation.astype(np.float32), translation.astype(np.float32)


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform from corresponding row-vector points."""
    x, y = src - src.mean(0), dst - dst.mean(0)
    u, _, vt = np.linalg.svd(y.T @ x)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    t = dst.mean(0) - r @ src.mean(0)
    return r.astype(np.float32), t.astype(np.float32)


def skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    return torch.stack((z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0],
                        -v[..., 1], v[..., 0], z), dim=-1).reshape(v.shape[:-1] + (3, 3))


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta2 = (w * w).sum(-1, keepdim=True)
    theta = torch.sqrt(theta2.clamp_min(1e-16))
    theta_safe = theta.clamp_min(1e-4)
    theta2_safe = theta2.clamp_min(1e-8)
    a = torch.where(theta2 > 1e-8, torch.sin(theta) / theta_safe,
                    1 - theta2 / 6 + theta2 * theta2 / 120)
    b = torch.where(theta2 > 1e-8, (1 - torch.cos(theta)) / theta2_safe,
                    0.5 - theta2 / 24 + theta2 * theta2 / 720)
    k = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(k.shape)
    return eye + a[..., None] * k + b[..., None] * (k @ k)


def so3_log(r: torch.Tensor) -> torch.Tensor:
    cos_theta = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5).clamp(-1 + 1e-6, 1 - 1e-6)
    theta = torch.acos(cos_theta)
    vee = torch.stack((r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                       r[..., 1, 0] - r[..., 0, 1]), dim=-1)
    factor = torch.where(theta.abs() > 1e-4, theta / (2 * torch.sin(theta)),
                         0.5 + theta * theta / 12)
    return factor[..., None] * vee


def pseudo_huber_norm(residual: torch.Tensor, delta: float) -> torch.Tensor:
    norm2 = (residual * residual).sum(-1)
    # Charbonnier/pseudo-Huber in distance units. Keeping this in metres makes
    # its weight comparable to the sphere probe's robust surface residual.
    return torch.sqrt(norm2 + delta * delta) - delta


def observed_points(monst3r_dir: Path, mask_path: Path, frame: int, k: np.ndarray,
                    c2w: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    depth = np.load(monst3r_dir / f"frame_{frame:04d}.npy").astype(np.float32)
    conf_path = monst3r_dir / f"conf_{frame}.npy"
    conf = np.load(conf_path).astype(np.float32) if conf_path.is_file() else None
    mask = resize_mask(mask_path, depth.shape, args.mask_threshold)
    if args.mask_erosion_pixels > 0:
        mask = binary_erosion(mask, iterations=args.mask_erosion_pixels, border_value=0)
    valid = mask & np.isfinite(depth) & (depth > 0)
    if conf is not None and not args.ignore_conf:
        valid &= np.isfinite(conf) & (conf >= args.conf_min)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return np.empty((0, 3), np.float32), np.empty(0, np.float32)
    z = depth[ys, xs].astype(np.float64)
    points_camera = np.stack(((xs - k[0, 2]) * z / k[0, 0],
                              (ys - k[1, 2]) * z / k[1, 1], z), axis=1)
    points = (c2w[:3, :3] @ points_camera.T).T + c2w[:3, 3]
    boundary_distance = distance_transform_edt(mask)[ys, xs]
    boundary_weight = np.clip(
        boundary_distance / max(args.boundary_falloff_pixels, 1e-6), 0.05, 1.0)
    if conf is None or args.ignore_conf:
        confidence_weight = np.ones(len(points), dtype=np.float64)
    else:
        conf_values = np.maximum(conf[ys, xs].astype(np.float64), 0)
        confidence_weight = np.clip(
            conf_values / max(float(np.percentile(conf_values, 90)), 1e-8), 0.05, 1.0)
    return points.astype(np.float32), (boundary_weight * confidence_weight).astype(np.float32)


def load_optional_field(sdf_dir: Path | None, object_id: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    if sdf_dir is None:
        return None, None
    path = sdf_dir / f"object_{object_id}.npz"
    if not path.is_file():
        return None, None
    data = np.load(path)
    if "field" not in data or "bounds" not in data:
        raise ValueError(f"{path} must contain 'field' [D,H,W] and 'bounds' [6]")
    field = np.asarray(data["field"], dtype=np.float32).squeeze()
    bounds = np.asarray(data["bounds"], dtype=np.float32).reshape(6)
    if field.ndim != 3:
        raise ValueError(f"Expected a 3-D field in {path}, got {field.shape}")
    return field, bounds


def choose_canonical(object_id: str, frames: list[int], dynamic_dir: Path,
                     args: argparse.Namespace, seed_offset: int) -> CanonicalObject:
    available = [f for f in frames if (dynamic_dir / f"object_{object_id}" / f"frame_{f:03d}.glb").is_file()]
    if not available:
        raise ValueError(f"No COM4D meshes found for object {object_id}")
    frame = args.canonical_frame if args.canonical_frame in available else available[0]
    mesh = as_mesh(dynamic_dir / f"object_{object_id}" / f"frame_{frame:03d}.glb")
    center = np.asarray(mesh.vertices, dtype=np.float64).mean(0).astype(np.float32)
    centered = mesh.copy()
    centered.apply_translation(-center)
    surface = sample_surface(centered, args.surface_points, args.seed + seed_offset)
    field, bounds = load_optional_field(args.sdf_dir, object_id)
    return CanonicalObject(object_id, frame, centered, center, surface, field, bounds)


def estimate_prior_track(canonical: CanonicalObject, frames: list[int], dynamic_dir: Path,
                         scale: float, global_r: np.ndarray, global_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotations, translations = [], []
    canonical_raw = np.asarray(canonical.mesh.vertices, dtype=np.float32)
    for frame in frames:
        path = dynamic_dir / f"object_{canonical.object_id}" / f"frame_{frame:03d}.glb"
        if not path.is_file():
            rotations.append(np.eye(3, dtype=np.float32))
            translations.append(np.full(3, np.nan, dtype=np.float32))
            continue
        mesh = as_mesh(path)
        current = np.asarray(mesh.vertices, dtype=np.float32)
        current_center = current.mean(0)
        if len(current) == len(canonical_raw):
            local_r, _ = rigid_fit(canonical_raw, current - current_center)
        else:
            local_r = np.eye(3, dtype=np.float32)
        rotations.append(global_r @ local_r)
        translations.append(scale * (global_r @ current_center) + global_t)
    translations = np.asarray(translations, dtype=np.float32)
    valid = np.isfinite(translations).all(1)
    if not valid.any():
        raise ValueError(f"No valid prior poses for object {canonical.object_id}")
    good = np.flatnonzero(valid)
    for i in np.flatnonzero(~valid):
        nearest = good[np.argmin(np.abs(good - i))]
        translations[i] = translations[nearest]
        rotations[i] = rotations[nearest]
    return np.asarray(rotations, dtype=np.float32), translations


def assign_correspondences(surface: np.ndarray, rotations: np.ndarray, translations: np.ndarray,
                           observations: list[np.ndarray], args: argparse.Namespace
                           ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    canonical, targets, distances, kept_indices = [], [], [], []
    for r, t, obs in zip(rotations, translations, observations):
        if not len(obs):
            canonical.append(np.empty((0, 3), np.float32))
            targets.append(np.empty((0, 3), np.float32))
            distances.append(np.empty(0, np.float32))
            kept_indices.append(np.empty(0, np.int64))
            continue
        posed = surface @ r.T + t
        dist, indices = cKDTree(posed).query(obs, workers=-1)
        cutoff = min(args.max_correspondence_distance,
                     float(np.quantile(dist, args.correspondence_quantile)))
        keep = dist <= cutoff
        canonical.append(surface[indices[keep]])
        targets.append(obs[keep])
        distances.append(dist[keep].astype(np.float32))
        kept_indices.append(np.flatnonzero(keep))
    return canonical, targets, distances, kept_indices


def frame_residual_diagnostics(surface: np.ndarray, rotations: np.ndarray, translations: np.ndarray,
                               observations: list[np.ndarray], args: argparse.Namespace
                               ) -> tuple[list[dict[str, float | int | bool]], np.ndarray]:
    rows: list[dict[str, float | int | bool]] = []
    accepted = np.zeros(len(observations), dtype=bool)
    for ti, (rotation, translation, points) in enumerate(zip(rotations, translations, observations)):
        if not len(points):
            rows.append({"num_points": 0, "median": math.nan, "p95": math.nan,
                         "inlier_ratio": 0.0, "accepted": False})
            continue
        residual = cKDTree(surface @ rotation.T + translation).query(points, workers=-1)[0]
        median, p95 = float(np.median(residual)), float(np.percentile(residual, 95))
        inlier_ratio = float(np.mean(residual <= args.map_max_surface_distance))
        keep = (median <= args.frame_median_residual_max
                and p95 <= args.frame_p95_residual_max
                and inlier_ratio >= args.frame_min_inlier_ratio)
        accepted[ti] = keep
        rows.append({"num_points": int(len(points)), "median": median, "p95": p95,
                     "inlier_ratio": inlier_ratio, "accepted": bool(keep)})
    return rows, accepted


def query_field(field: torch.Tensor, bounds: torch.Tensor, raw_points: torch.Tensor) -> torch.Tensor:
    lo, hi = bounds[:3], bounds[3:]
    grid = 2 * (raw_points - lo) / (hi - lo).clamp_min(1e-8) - 1
    # COM4D/marching-cubes field axes are [x,y,z]. grid_sample addresses a
    # tensor's [D,H,W] axes with coordinates [W,H,D], hence the reversal.
    grid = grid[..., [2, 1, 0]]
    sample_grid = grid.reshape(1, 1, 1, -1, 3)
    return F.grid_sample(field[None, None], sample_grid, mode="bilinear",
                         padding_mode="border", align_corners=True).reshape(-1)


def optimize_track(canonical: CanonicalObject, observations: list[np.ndarray],
                   observation_weights: list[np.ndarray], prior_r: np.ndarray,
                   prior_t: np.ndarray, scale: float, args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior_r_t = torch.tensor(prior_r, device=device)
    prior_t_t = torch.tensor(prior_t, device=device)
    delta_rot = torch.zeros((len(prior_t), 3), device=device, requires_grad=True)
    translations = prior_t_t.clone().requires_grad_(True)
    obs_t = [torch.tensor(x, dtype=torch.float32, device=device) for x in observations]
    obs_weight_t = [torch.tensor(x, dtype=torch.float32, device=device) for x in observation_weights]
    field = torch.tensor(canonical.field, device=device) if canonical.field is not None else None
    bounds = torch.tensor(canonical.field_bounds, device=device) if canonical.field_bounds is not None else None
    use_sdf = field is not None and args.backend in ("auto", "sdf")
    if args.backend == "sdf" and field is None:
        raise ValueError(f"SDF backend requested but object_{canonical.object_id}.npz is unavailable")
    final_correspondences = [np.empty((0, 3), np.float32) for _ in observations]
    final_targets = [np.empty((0, 3), np.float32) for _ in observations]

    def run_stage(outer_steps: int, inner_steps: int, active: np.ndarray, obs_weight: float,
                  t_prior_weight: float, r_prior_weight: float,
                  t_accel_weight: float, r_accel_weight: float) -> None:
        nonlocal final_correspondences, final_targets
        optimizer = torch.optim.Adam([delta_rot, translations], lr=args.lr)
        for _ in range(outer_steps):
            with torch.no_grad():
                rotations_np = (so3_exp(delta_rot) @ prior_r_t).cpu().numpy()
                translations_np = translations.cpu().numpy()
            if not use_sdf:
                final_correspondences, final_targets, _, indices = assign_correspondences(
                    canonical.surface * scale, rotations_np, translations_np, observations, args)
                corr_t = [torch.tensor(x, device=device) for x in final_correspondences]
                target_t = [torch.tensor(x, device=device) for x in final_targets]
                corr_weight_t = [obs_weight_t[i][torch.as_tensor(idx, device=device)]
                                 for i, idx in enumerate(indices)]
            for _ in range(inner_steps):
                optimizer.zero_grad(set_to_none=True)
                rotations = so3_exp(delta_rot) @ prior_r_t
                observation_losses = []
                for ti, obs in enumerate(obs_t):
                    if not active[ti] or not len(obs):
                        continue
                    if use_sdf:
                        local = (obs - translations[ti]) @ rotations[ti]
                        raw = local / scale + torch.as_tensor(canonical.raw_center, device=device)
                        residual = query_field(field, bounds, raw).abs()
                        robust = torch.sqrt(residual.square() + args.robust_delta ** 2) - args.robust_delta
                        weights = obs_weight_t[ti]
                    elif len(corr_t[ti]):
                        predicted = corr_t[ti] @ rotations[ti].T + translations[ti]
                        robust = pseudo_huber_norm(predicted - target_t[ti], args.robust_delta)
                        weights = corr_weight_t[ti]
                    else:
                        continue
                    observation_losses.append((robust * weights).sum() / weights.sum().clamp_min(1e-8))
                loss = (torch.stack(observation_losses).mean() * obs_weight
                        if observation_losses else translations.sum() * 0)
                loss = loss + t_prior_weight * (translations - prior_t_t).square().sum(-1).mean()
                loss = loss + r_prior_weight * delta_rot.square().sum(-1).mean()
                if len(prior_t) >= 3:
                    accel_t = translations[2:] - 2 * translations[1:-1] + translations[:-2]
                    relative = rotations[:-1].transpose(-1, -2) @ rotations[1:]
                    accel_r = torch.diff(so3_log(relative), dim=0)
                    loss = loss + t_accel_weight * accel_t.square().sum(-1).mean()
                    loss = loss + r_accel_weight * accel_r.square().sum(-1).mean()
                loss.backward()
                optimizer.step()

    active = np.asarray([len(points) > 0 for points in observations], dtype=bool)
    run_stage(args.registration_outer_steps, args.registration_inner_steps, active,
              args.registration_obs_weight, args.registration_translation_prior_weight,
              args.registration_rotation_prior_weight, 0.0, 0.0)
    with torch.no_grad():
        registration_r = (so3_exp(delta_rot) @ prior_r_t).cpu().numpy()
        registration_t = translations.cpu().numpy()
    map_diagnostics, accepted = frame_residual_diagnostics(
        canonical.surface * scale, registration_r, registration_t, observations, args)
        # Registration poses are deliberately map-only. Reset before the
        # conservative trajectory pass so noisy MonST3R depth cannot drag the
        # exported physical trajectory away from its COM4D prior.
    with torch.no_grad():
        delta_rot.zero_()
        translations.copy_(prior_t_t)
    run_stage(args.outer_steps, args.inner_steps, accepted, args.obs_weight,
              args.translation_prior_weight, args.rotation_prior_weight,
              args.translation_accel_weight, args.rotation_accel_weight)

    with torch.no_grad():
        rotations_np = (so3_exp(delta_rot) @ prior_r_t).cpu().numpy()
        translations_np = translations.cpu().numpy()
    # Recompute accepted points using geometric distance even for the SDF backend;
    # these gate map fusion and make backend diagnostics directly comparable.
    final_correspondences, final_targets, _, _ = assign_correspondences(
        canonical.surface * scale, rotations_np, translations_np, observations, args)
    frame_diagnostics, _ = frame_residual_diagnostics(
        canonical.surface * scale, rotations_np, translations_np, observations, args)
    return (rotations_np, translations_np, final_correspondences, final_targets,
            frame_diagnostics, registration_r, registration_t, map_diagnostics, accepted)


def frame_color(frame: int, frame_count: int, accepted: bool = True) -> np.ndarray:
    if not accepted:
        return np.asarray([230, 45, 45, 255], dtype=np.uint8)
    rgb = colorsys.hsv_to_rgb((frame / max(frame_count, 1)) % 1.0, 0.82, 0.95)
    return np.asarray([*(round(255 * value) for value in rgb), 255], dtype=np.uint8)


def export_frame_diagnostics(path: Path, canonical: CanonicalObject, scale: float,
                             rotations: np.ndarray, translations: np.ndarray,
                             observations: list[np.ndarray], observation_weights: list[np.ndarray],
                             accepted_frames: np.ndarray) -> None:
    tree = cKDTree(canonical.surface * scale)
    point_chunks, frame_chunks, residual_chunks, weight_chunks, color_chunks = [], [], [], [], []
    for ti, (rotation, translation, points, weights) in enumerate(
            zip(rotations, translations, observations, observation_weights)):
        if not len(points):
            continue
        local = (points - translation) @ rotation
        point_chunks.append(local.astype(np.float32))
        frame_chunks.append(np.full(len(local), ti, np.int32))
        residual_chunks.append(tree.query(local, workers=-1)[0].astype(np.float32))
        weight_chunks.append(weights.astype(np.float32))
        color_chunks.append(np.tile(frame_color(ti, len(observations), accepted_frames[ti]),
                                    (len(local), 1)))
    if not point_chunks:
        return
    points, colors = np.concatenate(point_chunks), np.concatenate(color_chunks)
    np.savez_compressed(
        path / "canonicalized_observations_by_frame.npz", points=points,
        source_frame=np.concatenate(frame_chunks), surface_residual=np.concatenate(residual_chunks),
        confidence=np.concatenate(weight_chunks), accepted_frame=accepted_frames)
    trimesh.points.PointCloud(points, colors=colors).export(
        path / "canonicalized_observations_by_frame.ply")


def fuse_map(canonical: CanonicalObject, scale: float, rotations: np.ndarray,
             translations: np.ndarray, observations: list[np.ndarray],
             observation_weights: list[np.ndarray], accepted_frames: np.ndarray,
             args: argparse.Namespace
             ) -> dict[str, np.ndarray | float | int]:
    surface_tree = cKDTree(canonical.surface * scale)
    buckets: dict[tuple[int, int, int], list[np.ndarray | float | int]] = {}
    accepted_total = 0
    for frame, (r, t, obs, confidence) in enumerate(
            zip(rotations, translations, observations, observation_weights)):
        if not accepted_frames[frame] or not len(obs):
            continue
        local = (obs - t) @ r
        distance = surface_tree.query(local, workers=-1)[0]
        keep = distance <= args.map_max_surface_distance
        for point, residual, point_confidence in zip(local[keep], distance[keep], confidence[keep]):
            key = tuple(np.floor(point / args.map_voxel_size).astype(np.int64))
            weight = float(point_confidence) / max(float(residual), args.robust_delta * 0.1)
            if key not in buckets:
                buckets[key] = [np.zeros(3, np.float64), 0.0, 0, frame, 0.0, 0.0]
            entry = buckets[key]
            entry[0] += weight * point
            entry[1] += weight
            entry[2] += 1
            entry[3] = frame
            entry[4] += float(residual)
            entry[5] += weight * frame
            accepted_total += 1
    if not buckets:
        return {"points": np.empty((0, 3), np.float32), "counts": np.empty(0, np.int32),
                "mean_residual": np.empty(0, np.float32), "last_frame": np.empty(0, np.int32),
                "source_frame_mean": np.empty(0, np.float32),
                "accepted_observations": 0, "sharpness": math.nan}
    points, counts, residuals, last, source_frame_mean = [], [], [], [], []
    for weighted_sum, weight_sum, count, last_frame, residual_sum, frame_sum in buckets.values():
        points.append(weighted_sum / weight_sum)
        counts.append(count)
        residuals.append(residual_sum / count)
        last.append(last_frame)
        source_frame_mean.append(frame_sum / weight_sum)
    points_np = np.asarray(points, np.float32)
    residual_np = np.asarray(residuals, np.float32)
    return {"points": points_np, "counts": np.asarray(counts, np.int32),
            "mean_residual": residual_np, "last_frame": np.asarray(last, np.int32),
            "source_frame_mean": np.asarray(source_frame_mean, np.float32),
            "accepted_observations": accepted_total,
            "sharpness": float(np.sqrt(np.mean(residual_np ** 2)))}


def export_mesh(canonical: CanonicalObject, scale: float, rotation: np.ndarray,
                translation: np.ndarray, path: Path) -> None:
    mesh = canonical.mesh.copy()
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = translation
    mesh.apply_transform(transform)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)


def motion_metrics(rotations: np.ndarray, translations: np.ndarray, fps: float) -> dict[str, float]:
    if len(translations) < 3:
        return {"linear_acceleration_mean": math.nan, "linear_acceleration_max": math.nan,
                "angular_acceleration_mean": math.nan, "angular_acceleration_max": math.nan}
    linear = np.linalg.norm(np.diff(translations, n=2, axis=0), axis=1) * fps * fps
    relative = np.einsum("tji,tjk->tik", rotations[:-1], rotations[1:])
    trace = np.trace(relative, axis1=1, axis2=2)
    angle = np.arccos(np.clip((trace - 1) * 0.5, -1, 1))
    axes = np.stack((relative[:, 2, 1] - relative[:, 1, 2],
                     relative[:, 0, 2] - relative[:, 2, 0],
                     relative[:, 1, 0] - relative[:, 0, 1]), axis=1)
    denom = np.maximum(2 * np.sin(angle), 1e-7)
    angular_velocity = axes / denom[:, None] * angle[:, None] * fps
    angular = np.linalg.norm(np.diff(angular_velocity, axis=0), axis=1) * fps
    return {"linear_acceleration_mean": float(linear.mean()),
            "linear_acceleration_max": float(linear.max()),
            "angular_acceleration_mean": float(angular.mean()),
            "angular_acceleration_max": float(angular.max())}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    masks = discover_object_masks(args.masks_dir)
    object_ids = args.objects or sorted(masks)
    frames = sorted({frame for object_id in object_ids for frame in masks.get(object_id, {})})
    if not frames:
        raise ValueError("No object mask frames found")
    ks = load_intrinsics(args.monst3r_dir / "pred_intrinsics.txt")
    c2ws = load_tum_c2w(args.monst3r_dir / "pred_traj.txt")

    canonicals: dict[str, CanonicalObject] = {}
    observations: dict[str, list[np.ndarray]] = {}
    observation_weights: dict[str, list[np.ndarray]] = {}
    raw_centers, observed_centers = [], []
    for oi, object_id in enumerate(object_ids):
        canonical = choose_canonical(object_id, frames, args.com4d_dynamic_dir, args, oi * 1009)
        canonicals[object_id] = canonical
        object_observations = []
        object_weights = []
        for frame in frames:
            path = args.com4d_dynamic_dir / f"object_{object_id}" / f"frame_{frame:03d}.glb"
            mask_path = masks.get(object_id, {}).get(frame)
            points = np.empty((0, 3), np.float32)
            weights = np.empty(0, np.float32)
            if mask_path is not None and frame < len(ks) and frame < len(c2ws):
                points, weights = observed_points(
                    args.monst3r_dir, mask_path, frame, ks[frame], c2ws[frame], args)
                if len(points) > args.max_points_per_frame:
                    selected = rng.choice(len(points), args.max_points_per_frame, replace=False)
                    points, weights = points[selected], weights[selected]
                if len(points) < args.min_points:
                    points = np.empty((0, 3), np.float32)
                    weights = np.empty(0, np.float32)
            object_observations.append(points)
            object_weights.append(weights)
            if path.is_file() and len(points):
                raw_centers.append(np.asarray(as_mesh(path).vertices).mean(0))
                observed_centers.append(np.median(points, axis=0))
        observations[object_id] = object_observations
        observation_weights[object_id] = object_weights

    scale, global_r, global_t = umeyama(np.asarray(raw_centers), np.asarray(observed_centers))
    all_rows, summaries = [], {}
    fitted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for oi, object_id in enumerate(object_ids):
        canonical = canonicals[object_id]
        prior_r, prior_t = estimate_prior_track(canonical, frames, args.com4d_dynamic_dir,
                                                scale, global_r, global_t)
        (rotations, translations, correspondences, targets, frame_diagnostics,
         map_rotations, map_translations, map_diagnostics, accepted_frames) = optimize_track(
            canonical, observations[object_id], observation_weights[object_id],
            prior_r, prior_t, scale, args)
        fitted[object_id] = rotations, translations
        object_dir = args.output_dir / "object_memory" / f"object_{object_id}"
        object_dir.mkdir(parents=True, exist_ok=True)
        canonical.mesh.export(object_dir / "canonical_mesh_raw_com4d.glb")
        scaled_canonical = canonical.mesh.copy()
        scaled_canonical.apply_scale(scale)
        scaled_canonical.export(object_dir / "canonical_mesh.glb")
        export_frame_diagnostics(object_dir, canonical, scale, map_rotations, map_translations,
                                 observations[object_id], observation_weights[object_id],
                                 accepted_frames)
        fused = fuse_map(canonical, scale, map_rotations, map_translations, observations[object_id],
                         observation_weights[object_id], accepted_frames, args)
        np.savez_compressed(object_dir / "observed_map.npz", **fused)
        fused_points = np.asarray(fused["points"])
        if len(fused_points):
            fused_colors = np.stack([
                frame_color(int(round(value)), len(frames))
                for value in np.asarray(fused["source_frame_mean"])
            ])
            trimesh.points.PointCloud(fused_points, colors=fused_colors).export(
                object_dir / "observed_map.ply")
        for ti, frame in enumerate(frames):
            export_mesh(canonical, scale, rotations[ti], translations[ti],
                        args.output_dir / "dynamic" / f"object_{object_id}" / f"frame_{frame:03d}.glb")
            residual = np.linalg.norm(correspondences[ti] @ rotations[ti].T + translations[ti] - targets[ti], axis=1)
            all_rows.append({"object_id": object_id, "frame": frame,
                             "valid_observation": bool(len(observations[object_id][ti])),
                             "accepted_correspondences": int(len(residual)),
                             "surface_rmse": float(np.sqrt(np.mean(residual ** 2))) if len(residual) else math.nan,
                             "frame_surface_median": frame_diagnostics[ti]["median"],
                             "frame_surface_p95": frame_diagnostics[ti]["p95"],
                             "frame_surface_inlier_ratio": frame_diagnostics[ti]["inlier_ratio"],
                             "map_surface_median": map_diagnostics[ti]["median"],
                             "map_surface_p95": map_diagnostics[ti]["p95"],
                             "map_surface_inlier_ratio": map_diagnostics[ti]["inlier_ratio"],
                             "frame_accepted": bool(accepted_frames[ti]),
                             "prior_translation_deviation": float(np.linalg.norm(translations[ti] - prior_t[ti])),
                             "prior_rotation_deviation_rad": float(np.linalg.norm(
                                 so3_log(torch.tensor(rotations[ti].T @ prior_r[ti])[None]).numpy()[0])),
                             **{f"translation_{axis}": float(translations[ti, j]) for j, axis in enumerate("xyz")},
                             **{f"rotation_{row}{col}": float(rotations[ti, row, col])
                                for row in range(3) for col in range(3)}})
        summaries[object_id] = {**motion_metrics(rotations, translations, args.fps),
                                "canonical_frame": canonical.frame,
                                "observation_backend": "sdf" if canonical.field is not None and args.backend in ("auto", "sdf") else "mesh",
                                "map_voxels": int(len(fused["points"])),
                                "map_accepted_observations": int(fused["accepted_observations"]),
                                "map_sharpness_surface_rmse": float(fused["sharpness"]),
                                "accepted_frames": int(accepted_frames.sum()),
                                "rejected_frames": int(len(accepted_frames) - accepted_frames.sum())}

    for ti, frame in enumerate(frames):
        scene = trimesh.Scene()
        for object_id in object_ids:
            path = args.output_dir / "dynamic" / f"object_{object_id}" / f"frame_{frame:03d}.glb"
            mesh = as_mesh(path)
            scene.add_geometry(mesh, geom_name=f"object_{object_id}")
        scene.export(args.output_dir / "dynamic" / f"dynamic_scene_frame_{frame:03d}.glb")

    with (args.output_dir / "optimized_rigid_poses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(r.keys() for r in all_rows))))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {"object_ids": object_ids, "frames": frames,
               "global_com4d_to_monst3r": {"scale": scale, "rotation": global_r.tolist(),
                                            "translation": global_t.tolist()},
               "objects": summaries,
               "notes": {"map_sharpness_surface_rmse": "Lower is sharper; computed in canonical object coordinates.",
                         "ate_frechet_reconstruction": "Run existing evaluate_physics.py and evaluate_reconstruction.py against output/dynamic."}}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote rigid-object post-optimization to {args.output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
