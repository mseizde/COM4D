#!/usr/bin/env python3
"""Apply reviewed BEHAVE yaw/scale/translation corrections and render overlays.

The manual correction is applied after the saved yaw-Umeyama fit, around the
aligned prediction's first-frame vertex centroid. With --human-icp, the
corrected transform initializes first-frame yaw-constrained ICP fitted only
to object_000 (the human track), then both full-scene and human-only overlays
are rendered.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.metric_utils import load_mesh_or_scene, scene_to_single_mesh


FRAME_RE = re.compile(r"dynamic_scene_frame_(\d+)\.glb$")
GT_FRAME_RE = re.compile(r"frame_(\d+)\.glb$")


def read_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", data)
    if not isinstance(summary, dict):
        raise ValueError(f"Expected a metrics JSON object in {path}")
    return summary


def first_shared_scene_frame(pred_dir: Path, gt_dir: Path) -> tuple[int, Path, Path]:
    pred_frames = {}
    for path in (pred_dir / "dynamic").glob("dynamic_scene_frame_*.glb"):
        match = FRAME_RE.fullmatch(path.name)
        if match:
            pred_frames[int(match.group(1))] = path
    gt_frames = {}
    for path in gt_dir.glob("frame_*.glb"):
        match = GT_FRAME_RE.fullmatch(path.name)
        if match:
            gt_frames[int(match.group(1))] = path
    common = sorted(set(pred_frames) & set(gt_frames))
    if not common:
        raise FileNotFoundError(f"No shared scene frames under {pred_dir} and {gt_dir}")
    index = common[0]
    return index, pred_frames[index], gt_frames[index]


def manual_transform(base_transform: np.ndarray, pivot: np.ndarray, correction: dict) -> tuple[np.ndarray, np.ndarray]:
    scale = float(correction["scale"])
    angle = np.deg2rad(float(correction["rotation_degrees"]))
    translation = np.asarray(correction["translation_xyz_m"], dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0 or translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError(f"Invalid manual correction: {correction}")
    cosine, sine = np.cos(angle), np.sin(angle)
    yaw = np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )
    linear = scale * yaw
    post = np.eye(4, dtype=np.float64)
    post[:3, :3] = linear
    post[:3, 3] = pivot + translation - linear @ pivot
    return post @ base_transform, post


def run(command: list[str], env: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/mseizde/com4d/outputs/evaluation/behave_domain_gap"))
    parser.add_argument("--corrections", type=Path, default=Path(__file__).with_name("manual_behave_alignment_examples.json"))
    parser.add_argument("--sample", action="append", default=None, help="Limit to sample(s) in the corrections JSON; repeatable.")
    parser.add_argument("--model", action="append", default=None, help="Limit to model tag(s); repeatable.")
    parser.add_argument("--human-icp", action="store_true", help="Also run human-only first-frame yaw ICP initialized by the manual correction.")
    parser.add_argument("--env", default=os.environ.get("COM4D_RENDER_ENV", "com4d-render"), help="Micromamba environment name.")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    corrections_path = args.corrections.expanduser().resolve()
    corrections = json.loads(corrections_path.read_text(encoding="utf-8"))
    requested_samples = set(args.sample or [])
    requested_models = set(args.model or [])
    env = os.environ.copy()
    env["PYOPENGL_PLATFORM"] = "egl"
    env["EGL_PLATFORM"] = "surfaceless"
    python = sys.executable

    for sample, model_corrections in corrections.items():
        if requested_samples and sample not in requested_samples:
            continue
        for model, correction in model_corrections.items():
            if requested_models and model not in requested_models:
                continue
            pred_dir = root / "rendered" / "predictions" / sample / model
            gt_dir = root / "ground_truth" / sample
            yaw_dir = root / "alignment_diagnostics" / sample / model / "yaw_umeyama"
            base_metrics = yaw_dir / "metrics.json"
            if not pred_dir.is_dir() or not gt_dir.is_dir():
                raise FileNotFoundError(f"Missing prediction/GT directory for {sample}/{model}")
            if not base_metrics.is_file():
                yaw_dir.mkdir(parents=True, exist_ok=True)
                run(
                    [
                        python, "scripts/eval/evaluate_reconstruction.py",
                        "--pred-dir", str(pred_dir), "--gt-dir", str(gt_dir), "--output-dir", str(yaw_dir),
                        "--alignment", "yaw_similarity", "--alignment-up-axis", "y", "--alignment-only",
                    ],
                    env,
                )
            if not base_metrics.is_file():
                raise FileNotFoundError(f"Yaw-Umeyama alignment did not create {base_metrics}")

            frame_index, pred_frame, _ = first_shared_scene_frame(pred_dir, gt_dir)
            base_summary = read_summary(base_metrics)
            base_transform = np.asarray(base_summary.get("pred_to_gt_transform"), dtype=np.float64)
            if base_transform.shape != (4, 4) or not np.isfinite(base_transform).all():
                raise ValueError(f"No finite pred_to_gt_transform in {base_metrics}")
            pred_mesh = scene_to_single_mesh(load_mesh_or_scene(pred_frame)).copy()
            pred_mesh.apply_transform(base_transform)
            pivot = np.asarray(pred_mesh.vertices, dtype=np.float64).mean(axis=0)
            composed, post = manual_transform(base_transform, pivot, correction)

            transform_path = yaw_dir / "gt_surface_overlay_manual_correction_transform.json"
            transform_payload = {
                "summary": {"pred_to_gt_transform": composed.tolist()},
                "base_alignment": str(base_metrics),
                "fit_frame": frame_index,
                "pivot_aligned_prediction_vertex_centroid_xyz_m": pivot.tolist(),
                "manual_post_transform": post.tolist(),
                "composed_pred_to_gt_transform": composed.tolist(),
                "pred_to_gt_transform": composed.tolist(),
                "manual_parameters": {
                    "scale": float(correction["scale"]),
                    "rotation_degrees": float(correction["rotation_degrees"]),
                    "translation_xyz_m": [float(v) for v in correction["translation_xyz_m"]],
                },
                "composition": "positive yaw about Y-up and uniform scale about aligned prediction vertex centroid, then translation; manual post-transform @ yaw Umeyama transform",
            }
            yaw_dir.mkdir(parents=True, exist_ok=True)
            transform_path.write_text(json.dumps(transform_payload, indent=2) + "\n", encoding="utf-8")

            rotation = float(correction["rotation_degrees"])
            angle_label = f"{rotation:g}°"
            manual_gif = yaw_dir / "gt_surface_overlay_manual_correction_rotating.gif"
            run(
                [
                    python, "scripts/eval/visualization/render_rotating_gt_overlay.py",
                    "--pred-dir", str(pred_dir), "--gt-dir", str(gt_dir),
                    "--alignment-metadata", str(transform_path), "--output", str(manual_gif),
                    "--view-step-degrees", "10", "--hold-ms", "660", "--tick-step-m", "0.2",
                    "--azimuth-start", "0",
                    "--title-prefix", f"Yaw Umeyama + center-scaled manual correction ({angle_label} yaw)",
                ],
                env,
            )

            print(f"Rendered manual correction: {manual_gif}", flush=True)
            if not args.human_icp:
                continue

            icp_dir = root / "alignment_diagnostics" / sample / model / "first_frame_yaw_icp_human_from_manual_correction"
            icp_metrics = icp_dir / "metrics.json"
            run(
                [
                    python, "scripts/eval/evaluate_reconstruction.py",
                    "--pred-dir", str(pred_dir), "--gt-dir", str(gt_dir), "--output-dir", str(icp_dir),
                    "--pred-scene-glob", "dynamic/object_000/frame_*.glb",
                    "--gt-scene-glob", "dynamic/object_000/frame_*.glb",
                    "--alignment", "first_frame_similarity", "--alignment-up-axis", "y",
                    "--alignment-icp-rotation", "yaw", "--alignment-initial-transform-json", str(transform_path),
                    "--alignment-only",
                ],
                env,
            )
            render_args = [
                python, "scripts/eval/visualization/render_rotating_gt_overlay.py",
                "--pred-dir", str(pred_dir), "--gt-dir", str(gt_dir),
                "--alignment-metadata", str(icp_metrics),
                "--view-step-degrees", "10", "--hold-ms", "660", "--tick-step-m", "0.2",
                "--title-prefix", "First-frame yaw ICP initialized by manual correction",
            ]
            run(render_args + ["--output", str(icp_dir / "gt_surface_overlay_rotating.gif")], env)
            run(
                render_args
                + [
                    "--pred-track", "object_000", "--gt-track", "object_000",
                    "--title-prefix", "Human-only first-frame yaw ICP initialized by manual correction",
                    "--output", str(icp_dir / "human_surface_overlay_rotating.gif"),
                ],
                env,
            )

    if requested_samples - set(corrections):
        raise SystemExit(f"Unknown sample(s): {', '.join(sorted(requested_samples - set(corrections)))}")
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
