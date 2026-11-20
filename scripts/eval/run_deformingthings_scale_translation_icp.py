#!/usr/bin/env python3
"""Fit first-frame uniform scale + translation (no rotation) and render overlays.

The prediction's dynamic_scene_frame_000.glb is matched to GT frame_0001.glb,
as used by the DeformingThings native-coordinate overlay workflow. The fitted
single transform is saved beside each overlay and reused by the existing
rotating overlay renderer.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.metric_utils import load_mesh_or_scene, scene_to_single_mesh  # noqa: E402


DEFAULT_SAMPLES = (
    "racer_SalsaDancing",
    "skeletonzombie_GoalkeeperScoop",
    "sophie_Jumping",
    "steve_Moonwalk",
    "styperek_Boxing",
    "swatguy_RunningToTurn",
    "vampire_Breakdance1990",
    "vanguard_JoyfulJump",
    "warzombie_DancingTwerk",
    "zlorp_DancingRunningMan",
)
DEFAULT_MODELS = (
    "baseline",
    "deform_base10k_df_refine10k",
    "deform_base10k_df_tripo_refine10k",
    "deform_base10k_matrix_teacher_refine10k",
)


def sample_vertices(mesh, count: int) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) <= count:
        return vertices
    order = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
    return vertices[order[np.linspace(0, len(order) - 1, count, dtype=np.int64)]]


def _fit_scale_translation(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
    src_center = src.mean(axis=0)
    dst_center = dst.mean(axis=0)
    centered_src = src - src_center
    denominator = float(np.sum(centered_src * centered_src))
    scale = float(np.sum(centered_src * (dst - dst_center)) / denominator) if denominator > 1e-12 else 1.0
    scale = max(scale, 1e-8)
    return scale, dst_center - scale * src_center


def fit_first_frame_icp(src: np.ndarray, dst: np.ndarray, iterations: int = 100, trim: float = 0.85):
    """Nearest-neighbor ICP with only a positive uniform scale and translation."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 3 or len(dst) < 3:
        raise ValueError(f"Need at least three points in each cloud; got {len(src)} and {len(dst)}")

    # Initialize with centroid and isotropic RMS scale; orientation stays identity.
    src_center, dst_center = src.mean(axis=0), dst.mean(axis=0)
    src_rms = float(np.sqrt(np.mean(np.sum((src - src_center) ** 2, axis=1))))
    dst_rms = float(np.sqrt(np.mean(np.sum((dst - dst_center) ** 2, axis=1))))
    scale = max(dst_rms / src_rms, 1e-8) if src_rms > 1e-12 else 1.0
    translation = dst_center - scale * src_center
    target_tree = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(dst)
    previous_rmse = float("inf")
    converged = False
    kept_count = 0
    rmse = float("nan")
    for iteration in range(iterations):
        transformed = scale * src + translation
        distances, indices = target_tree.kneighbors(transformed)
        distances, indices = distances[:, 0], indices[:, 0]
        kept_count = max(3, int(np.ceil(len(src) * trim)))
        kept = np.argpartition(distances, min(kept_count, len(distances)) - 1)[:min(kept_count, len(distances))]
        updated_scale, updated_translation = _fit_scale_translation(src[kept], dst[indices[kept]])
        residual = updated_scale * src[kept] + updated_translation - dst[indices[kept]]
        rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        scale, translation = updated_scale, updated_translation
        if np.isfinite(previous_rmse) and abs(previous_rmse - rmse) <= 1e-7 * max(1.0, previous_rmse):
            converged = True
            break
        previous_rmse = rmse

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] *= scale
    transform[:3, 3] = translation
    return transform, {
        "iterations": iteration + 1,
        "num_correspondences": int(kept_count),
        "final_rmse": rmse,
        "converged": converged,
        "rotation_constraint": "identity_no_rotation",
        "scale_constraint": "positive_uniform",
        "correspondence_mode": "source_to_target_nearest_neighbor_trimmed",
        "trim_fraction_kept": trim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-root", type=Path, default=Path(
        "/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_humanoids/inference_part_motion/predictions"
    ))
    parser.add_argument("--gt-root", type=Path, default=Path(
        "/mnt/mocap_b/work/com4d/datasets/processed/deformingthings/humanoids_scaled"
    ))
    parser.add_argument("--output-root", type=Path, default=Path(
        "/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_humanoids/inference_part_motion/native_coordinate_overlays"
    ))
    parser.add_argument("--sample", action="append", help="Sample ID; repeatable. Defaults to the 10 humanoid eval sequences.")
    parser.add_argument("--model", action="append", help="Model tag; repeatable. Defaults to all four standard models.")
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--trim-fraction", type=float, default=0.85)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--env", default=os.environ.get("COM4D_RENDER_ENV", "com4d-render"))
    args = parser.parse_args()
    if args.points < 3 or not 0.0 < args.trim_fraction <= 1.0:
        parser.error("--points must be >=3 and --trim-fraction must be in (0, 1]")

    env = os.environ.copy()
    env["PYOPENGL_PLATFORM"] = "egl"
    env["EGL_PLATFORM"] = "surfaceless"
    python = sys.executable
    samples = args.sample or list(DEFAULT_SAMPLES)
    models = args.model or list(DEFAULT_MODELS)

    for sample in samples:
        for model in models:
            pred_dir = args.predictions_root / sample / model
            gt_dir = args.gt_root / sample
            pred_path = pred_dir / "dynamic" / "object_000" / "frame_000.glb"
            gt_path = gt_dir / "frame_0001.glb"
            if not pred_path.is_file() or not gt_path.is_file():
                raise FileNotFoundError(f"Expected first-frame pair: {pred_path} and {gt_path}")

            out_dir = args.output_root / sample / model / "first_frame_scale_translation_icp"
            metrics_path = out_dir / "metrics.json"
            gif_path = out_dir / "human_surface_overlay_scale_translation_icp_rotating.gif"
            if not args.overwrite and metrics_path.is_file() and gif_path.is_file():
                print(f"[{sample}/{model}] reuse {gif_path}", flush=True)
                continue

            pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_path))
            gt_mesh = scene_to_single_mesh(load_mesh_or_scene(gt_path))
            pred_points = sample_vertices(pred_mesh, args.points)
            gt_points = sample_vertices(gt_mesh, args.points)
            transform, diagnostics = fit_first_frame_icp(
                pred_points, gt_points, trim=args.trim_fraction
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "summary": {"pred_to_gt_transform": transform.tolist()},
                "alignment": "first_frame_scale_translation_icp",
                "fit_frame": {"prediction": 0, "ground_truth": 1},
                "prediction_mesh": str(pred_path),
                "ground_truth_mesh": str(gt_path),
                "scale": float(transform[0, 0]),
                "rotation": np.eye(3).tolist(),
                "translation_xyz": transform[:3, 3].tolist(),
                "diagnostics": diagnostics,
                "parameters": {"points_per_mesh": args.points, "trim_fraction": args.trim_fraction},
            }
            metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            command = [
                "micromamba", "run", "-n", args.env, "python",
                "scripts/eval/render_rotating_gt_overlay.py",
                "--pred-dir", str(pred_dir), "--gt-dir", str(gt_dir),
                "--pred-track", "object_000",
                "--alignment-metadata", str(metrics_path), "--frame-index", "0",
                "--gt-frame-offset", "1", "--output", str(gif_path),
                "--view-step-degrees", "10", "--hold-ms", "660", "--tick-step-m", "0.2",
                "--title-prefix", "First-frame ICP (uniform scale + translation; rotation fixed)",
            ]
            print(f"[{sample}/{model}] scale={transform[0, 0]:.5f}, t={transform[:3, 3].round(5).tolist()}", flush=True)
            subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
