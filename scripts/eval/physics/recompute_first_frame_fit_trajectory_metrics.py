#!/usr/bin/env python3
"""Recompute trajectory metrics for saved first-frame fits.

The evaluator uses curvesimilarities when installed and its built-in discrete
Frechet fallback otherwise. Existing reconstruction reports and fit transforms
are read from each run's reconstruction/summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
HUMANOID_ROOT = Path("/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_humanoids/inference_part_motion/metrics_first_frame_fit")
ANIMAL_ROOT = Path("/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_animals/metrics_first_frame_fit")
BEHAVE_ROOT = Path("/data/mseizde/com4d/outputs/evaluation/behave_domain_gap/alignment_diagnostics/derived_metrics/reconstruction_human_fit_combined")


def summaries(root: Path, nested_reconstruction: bool) -> list[Path]:
    pattern = "**/reconstruction/summary.csv" if nested_reconstruction else "**/summary.csv"
    return sorted(root.glob(pattern))


def read_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle))


def make_job(summary_path: Path, nested_reconstruction: bool) -> list[str]:
    row = read_row(summary_path)
    fit_path = row.get("fixed_fit_transforms_json", "")
    if not fit_path or not Path(fit_path).is_file():
        raise FileNotFoundError(f"Missing saved fit transform in {summary_path}: {fit_path}")
    pred_dir = row["pred_dir"]
    gt_dir = row["gt_dir"]
    if nested_reconstruction:
        output_dir = summary_path.parent.parent / "trajectory"
    else:
        # summary_path is <derived_metrics>/reconstruction_human_fit_combined/<sample>/<model>/summary.csv.
        output_dir = (
            summary_path.parents[3]
            / "trajectory_human_fit_combined"
            / summary_path.parent.parent.name
            / summary_path.parent.name
        )
    return [
        sys.executable,
        str(REPO_ROOT / "scripts/eval/physics/evaluate_physics.py"),
        "--inference-dir", pred_dir,
        "--gt-glb-dir", gt_dir,
        "--output-dir", str(output_dir),
        "--trajectory-transform-json", fit_path,
        "--gt-frame-offset", row.get("gt_frame_offset", "0"),
        "--up-axis", "y",
        "--metadata-up-axis", "y",
        "--alignment-up-axis", "y",
        "--com-method", "vertex_centroid",
        "--trajectory-only",
    ]


def trajectory_summary_path(summary_path: Path, nested_reconstruction: bool) -> Path:
    if nested_reconstruction:
        return summary_path.parent.parent / "trajectory" / "summary.csv"
    # summary_path is <derived_metrics>/reconstruction_human_fit_combined/<sample>/<model>/summary.csv.
    return (
        summary_path.parents[3]
        / "trajectory_human_fit_combined"
        / summary_path.parent.parent.name
        / summary_path.parent.name
        / "summary.csv"
    )


def has_finite_frechet(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        return math.isfinite(float(row.get("trajectory_discrete_frechet_aligned_mean", "nan")))
    except (OSError, StopIteration, TypeError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("humanoids", "animals", "behave"), default=["humanoids", "animals", "behave"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--only-missing-frechet",
        action="store_true",
        help="Skip trajectory reports that already contain a finite aligned discrete Frechet value.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    roots = {
        "humanoids": (HUMANOID_ROOT, True),
        "animals": (ANIMAL_ROOT, True),
        "behave": (BEHAVE_ROOT, False),
    }
    jobs: list[tuple[Path, list[str]]] = []
    skipped_finite = 0
    for dataset in args.datasets:
        root, nested = roots[dataset]
        for summary_path in summaries(root, nested):
            if not nested and len(summary_path.relative_to(root).parts) != 3:
                continue
            if args.only_missing_frechet and has_finite_frechet(trajectory_summary_path(summary_path, nested)):
                skipped_finite += 1
                continue
            jobs.append((summary_path, make_job(summary_path, nested)))

    env = os.environ.copy()
    env["PYOPENGL_PLATFORM"] = "egl"
    env["EGL_PLATFORM"] = "surfaceless"
    print(
        f"Recomputing {len(jobs)} trajectory reports with {args.workers} worker(s); "
        f"skipping {skipped_finite} reports with finite Frechet values.",
        flush=True,
    )

    def run(job: tuple[Path, list[str]]) -> tuple[Path, int]:
        source_summary, command = job
        output_dir = Path(command[command.index("--output-dir") + 1])
        trajectory_summary = output_dir / "summary.csv"
        result = subprocess.run(command, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            print(f"FAILED trajectory report: {trajectory_summary} (source: {source_summary})\n{result.stdout[-2500:]}", flush=True)
        else:
            print(f"Updated trajectory report: {trajectory_summary}", flush=True)
        return trajectory_summary, result.returncode

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run, job) for job in jobs]
        for future in as_completed(futures):
            path, code = future.result()
            if code:
                failures.append(path)
    print(f"Completed {len(jobs) - len(failures)}/{len(jobs)} trajectory reports.", flush=True)
    if failures:
        raise SystemExit(f"Failed reports: {len(failures)}")


if __name__ == "__main__":
    main()
