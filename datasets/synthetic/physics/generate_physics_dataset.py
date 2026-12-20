#!/usr/bin/env python3

"""Generate a randomized synthetic physics dataset end to end.

This runs, per sample:
  1. PyBullet physics metadata
  2. Blender RGB rendering only

Then it converts all samples into COM4D training format:
  <processed-root>/glb/<sample>/frame_0000.glb
  <processed-root>/preprocessed/<sample>_frame_0000/points.npy
  <processed-root>/render/<sample>/frame_0000.png
  <json-output>

The generated points.npy files include explicit per-ball entries under the
`parts` key. That is required for COM4D physics batches that use true
spatio-temporal mixing over [frame x object] instances.

Example:
  micromamba run -n com4d python datasets/synthetic/physics/generate_physics_dataset.py \
    --num-samples 1000 \
    --num-frames 32 \
    --workers 4 \
    --device GPU \
    --gpu-ids 0,1,2,3 \
    --num-points 8192 \
    --overwrite
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(
    os.environ.get("COM4D_DATA_ROOT", str(PROJECT_ROOT.parent / "datasets" / "processed"))
)
DEFAULT_RAW_ROOT = DATA_ROOT / "physics" / "raw"
DEFAULT_PROCESSED_ROOT = DATA_ROOT / "physics" / "processed"
DEFAULT_JSON_OUTPUT = PROJECT_ROOT / "dataset_json" / "physics.json"
RUN_ONE = SCRIPT_DIR / "run_physics_pipeline.py"
PREPROCESS = SCRIPT_DIR / "preprocess_physics_outputs.py"
CLEAN_BORDER_FRAMES = SCRIPT_DIR / "clean_border_frames.py"
from fit_physics_camera import fit_camera

LOOK_COLORS = {
    "red": [1.0, 0.1, 0.1, 1.0],
    "blue": [0.1, 0.1, 1.0, 1.0],
    "green": [0.1, 0.75, 0.25, 1.0],
    "orange": [1.0, 0.45, 0.05, 1.0],
    "white": [0.95, 0.95, 0.9, 1.0],
    "black": [0.02, 0.02, 0.02, 1.0],
}


SCENARIO_SAMPLING_DEFAULTS = {
    # Training defaults intentionally keep interactions close, level, and in-frame.
    # The evaluation generator keeps wider edge-case ranges separately.
    "two_ball_collision": {
        "radius_range": [0.20, 0.32],
        "mass_range": [0.7, 1.5],
        "height_range": [0.0, 0.06],
        "x_extent_range": [0.55, 0.75],
        "y_offset_range": [-0.06, 0.06],
        "speed_range": [1.2, 2.0],
        "lateral_speed_range": [-0.18, 0.18],
        "vertical_speed_range": [0.0, 0.12],
        "restitution_range": [0.70, 0.92],
        "friction_range": [0.08, 0.32],
        "camera_target": [0.0, 0.0, 0.32],
        "camera_focal_length": 38.0,
        "camera_distance_range": [2.6, 3.4],
        "camera_height_range": [0.45, 1.25],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "ball_drop": {
        "radius_range": [0.20, 0.30],
        "mass_range": [0.8, 1.4],
        "height_range": [0.0, 0.04],
        "drop_height_range": [1.10, 1.55],
        "x_extent_range": [0.0, 0.25],
        "y_offset_range": [-0.06, 0.06],
        "speed_range": [0.15, 0.80],
        "lateral_speed_range": [-0.12, 0.12],
        "vertical_speed_range": [-0.02, 0.04],
        "restitution_range": [0.65, 0.88],
        "friction_range": [0.05, 0.20],
        "camera_target": [0.15, 0.0, 0.75],
        "camera_focal_length": 35.0,
        "camera_distance_range": [2.8, 3.7],
        "camera_height_range": [0.45, 1.35],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "rolling_occluder": {
        "radius_range": [0.20, 0.30],
        "mass_range": [0.8, 1.4],
        "height_range": [0.0, 0.04],
        "x_extent_range": [1.30, 1.70],
        "y_offset_range": [-0.06, 0.06],
        "speed_range": [1.6, 2.8],
        "lateral_speed_range": [-0.08, 0.08],
        "vertical_speed_range": [0.0, 0.04],
        "restitution_range": [0.25, 0.55],
        "friction_range": [0.45, 0.80],
        "occluder_y_range": [-1.05, -0.85],
        "occluder_size_range": [0.34, 0.48],
        "camera_target": [0.0, -0.35, 0.45],
        "camera_focal_length": 38.0,
        "camera_distance_range": [3.2, 4.0],
        "camera_height_range": [0.35, 1.25],
        "camera_azimuth_range": [-25.0, 25.0],
    },
    "ball_bounce_static_cube": {
        "radius_range": [0.18, 0.27],
        "mass_range": [0.8, 1.5],
        "height_range": [0.0, 0.0],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.75, 1.25],
        "y_offset_range": [-0.08, 0.08],
        "speed_range": [1.4, 2.45],
        "lateral_speed_range": [-0.12, 0.12],
        "vertical_speed_range": [-0.10, 0.16],
        "angular_speed_range": [-4.0, 4.0],
        "restitution_range": [0.68, 0.90],
        "friction_range": [0.12, 0.35],
        "occluder_y_range": [-0.10, 0.10],
        "occluder_size_range": [0.36, 0.58],
        "rigid_size_x_range": [0.34, 0.52],
        "rigid_size_y_range": [0.34, 0.52],
        "rigid_size_z_range": [0.34, 0.52],
        "tilt_range": [0.0, 0.0],
        "camera_target": [0.0, 0.0, 0.52],
        "camera_focal_length": 40.0,
        "camera_distance_range": [3.0, 4.2],
        "camera_height_range": [0.45, 1.40],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "sphere_hits_cuboid_occluded": {
        "radius_range": [0.18, 0.26],
        "mass_range": [0.8, 1.5],
        "height_range": [0.0, 0.03],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.68, 0.92],
        "y_offset_range": [-0.07, 0.07],
        "speed_range": [1.05, 1.45],
        "lateral_speed_range": [-0.025, 0.025],
        "vertical_speed_range": [0.25, 0.65],
        "angular_speed_range": [-3.0, 3.0],
        "restitution_range": [0.68, 0.88],
        "friction_range": [0.08, 0.30],
        "occluder_y_range": [-0.76, -0.62],
        "occluder_size_range": [0.34, 0.48],
        "rigid_size_x_range": [0.88, 1.12],
        "rigid_size_y_range": [0.46, 0.66],
        "rigid_size_z_range": [0.42, 0.72],
        "tilt_range": [-4.0, 4.0],
        "camera_target": [0.00, -0.30, 0.42],
        "camera_focal_length": 40.0,
        "camera_distance_range": [3.0, 3.8],
        "camera_height_range": [0.45, 1.05],
        "camera_azimuth_range": [-18.0, 18.0],
    },
    "cuboid_tip_occluded": {
        "radius_range": [0.14, 0.18],
        "mass_range": [0.8, 1.6],
        "height_range": [0.0, 0.0],
        "drop_height_range": [0.75, 1.35],
        "x_extent_range": [0.15, 0.55],
        "y_offset_range": [-0.62, -0.22],
        "speed_range": [0.05, 0.28],
        "lateral_speed_range": [-0.04, 0.04],
        "vertical_speed_range": [-0.04, 0.02],
        "angular_speed_range": [0.65, 2.10],
        "restitution_range": [0.22, 0.45],
        "friction_range": [0.45, 0.80],
        "occluder_y_range": [-0.56, -0.36],
        "occluder_size_range": [0.40, 0.58],
        "rigid_size_x_range": [0.22, 0.34],
        "rigid_size_y_range": [0.22, 0.34],
        "rigid_size_z_range": [1.05, 1.70],
        "tilt_range": [5.0, 14.0],
        "stable_tip_tilt_range": [20.0, 42.0],
        "stable_tip_angular_speed_range": [0.55, 2.2],
        "camera_target": [0.0, -0.30, 0.58],
        "camera_focal_length": 40.0,
        "camera_distance_range": [3.0, 3.8],
        "camera_height_range": [0.55, 1.15],
        "camera_azimuth_range": [-18.0, 18.0],
    },
    "cuboid_fall_occluded": {
        "radius_range": [0.14, 0.18],
        "mass_range": [0.8, 1.6],
        "height_range": [0.0, 0.0],
        "drop_height_range": [1.65, 2.05],
        "x_extent_range": [0.0, 0.42],
        "y_offset_range": [0.22, 0.70],
        "speed_range": [0.05, 0.45],
        "lateral_speed_range": [0.00, 0.18],
        "vertical_speed_range": [-0.08, 0.02],
        "angular_speed_range": [-2.5, 2.5],
        "restitution_range": [0.28, 0.58],
        "friction_range": [0.28, 0.62],
        "occluder_y_range": [-0.76, -0.62],
        "occluder_size_range": [0.36, 0.52],
        "rigid_size_x_range": [0.26, 0.46],
        "rigid_size_y_range": [0.18, 0.36],
        "rigid_size_z_range": [0.48, 0.82],
        "tilt_range": [-5.0, 5.0],
        "camera_target": [0.0, -0.30, 0.75],
        "camera_focal_length": 40.0,
        "camera_distance_range": [3.1, 4.0],
        "camera_height_range": [0.70, 1.30],
        "camera_azimuth_range": [-18.0, 18.0],
    },
    "wall_impact": {
        "radius_range": [0.20, 0.30],
        "mass_range": [0.8, 1.4],
        "height_range": [0.0, 0.12],
        "x_extent_range": [0.60, 1.00],
        "y_offset_range": [-0.10, 0.10],
        "speed_range": [1.8, 3.0],
        "lateral_speed_range": [-0.28, 0.28],
        "vertical_speed_range": [0.0, 0.04],
        "restitution_range": [0.60, 0.88],
        "friction_range": [0.05, 0.20],
        "wall_distance_range": [1.20, 1.80],
        "camera_target": [0.45, 0.0, 0.45],
        "camera_focal_length": 38.0,
        "camera_distance_range": [3.0, 4.2],
        "camera_height_range": [0.45, 1.35],
        "camera_azimuth_range": [-180.0, 0.0],
    },
    "cuboid_drop": {
        "mass_range": [0.7, 1.6],
        "drop_height_range": [1.05, 1.75],
        "x_extent_range": [0.0, 0.35],
        "y_offset_range": [-0.12, 0.12],
        "speed_range": [0.05, 0.65],
        "lateral_speed_range": [-0.18, 0.18],
        "vertical_speed_range": [-0.05, 0.05],
        "angular_speed_range": [-2.5, 2.5],
        "restitution_range": [0.30, 0.65],
        "friction_range": [0.25, 0.70],
        "rigid_size_x_range": [0.24, 0.46],
        "rigid_size_y_range": [0.18, 0.38],
        "rigid_size_z_range": [0.45, 0.90],
        "tilt_range": [-10.0, 10.0],
        "camera_target": [0.0, 0.0, 0.75],
        "camera_focal_length": 36.0,
        "camera_distance_range": [2.8, 3.8],
        "camera_height_range": [0.65, 1.45],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "cuboid_tip": {
        "mass_range": [0.7, 1.6],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.0, 0.20],
        "y_offset_range": [-0.08, 0.08],
        "speed_range": [0.0, 0.08],
        "lateral_speed_range": [-0.04, 0.04],
        "vertical_speed_range": [0.0, 0.0],
        "angular_speed_range": [0.35, 1.40],
        "restitution_range": [0.20, 0.45],
        "friction_range": [0.45, 0.85],
        "rigid_size_x_range": [0.20, 0.36],
        "rigid_size_y_range": [0.20, 0.36],
        "rigid_size_z_range": [0.85, 1.30],
        "tilt_range": [4.0, 13.0],
        "stable_tip_tilt_range": [20.0, 45.0],
        "stable_tip_angular_speed_range": [0.4, 2.5],
        "camera_target": [0.0, 0.0, 0.55],
        "camera_focal_length": 38.0,
        "camera_distance_range": [2.5, 3.5],
        "camera_height_range": [0.55, 1.25],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "cube_slide": {
        "mass_range": [0.7, 1.6],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.80, 1.30],
        "y_offset_range": [-0.12, 0.12],
        "speed_range": [1.0, 2.2],
        "lateral_speed_range": [-0.20, 0.20],
        "vertical_speed_range": [0.0, 0.0],
        "angular_speed_range": [-0.45, 0.45],
        "restitution_range": [0.05, 0.30],
        "friction_range": [0.20, 0.55],
        "rigid_size_x_range": [0.30, 0.52],
        "rigid_size_y_range": [0.30, 0.52],
        "rigid_size_z_range": [0.30, 0.52],
        "tilt_range": [-2.0, 2.0],
        "camera_target": [0.0, 0.0, 0.30],
        "camera_focal_length": 38.0,
        "camera_distance_range": [2.6, 3.5],
        "camera_height_range": [0.35, 1.05],
        "camera_azimuth_range": [0.0, 360.0],
    },

    "table_edge_fall": {
        "mass_range": [0.7, 1.8],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.55, 0.82],
        "y_offset_range": [-0.12, 0.12],
        "speed_range": [0.25, 1.10],
        "lateral_speed_range": [-0.10, 0.10],
        "vertical_speed_range": [0.0, 0.0],
        "angular_speed_range": [-1.5, 1.5],
        "restitution_range": [0.12, 0.35],
        "friction_range": [0.35, 0.75],
        "rigid_size_x_range": [0.24, 0.46],
        "rigid_size_y_range": [0.18, 0.36],
        "rigid_size_z_range": [0.24, 0.58],
        "tilt_range": [-6.0, 6.0],
        "camera_target": [0.35, 0.0, 0.65],
        "camera_focal_length": 38.0,
        "camera_distance_range": [3.0, 3.8],
        "camera_height_range": [0.65, 1.25],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "stacked_cuboids": {
        "mass_range": [0.7, 1.4],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.0, 0.22],
        "y_offset_range": [-0.06, 0.06],
        "speed_range": [0.0, 0.20],
        "lateral_speed_range": [-0.04, 0.04],
        "vertical_speed_range": [0.0, 0.0],
        "angular_speed_range": [-1.2, 1.2],
        "restitution_range": [0.08, 0.28],
        "friction_range": [0.55, 0.90],
        "rigid_size_x_range": [0.32, 0.54],
        "rigid_size_y_range": [0.26, 0.44],
        "rigid_size_z_range": [0.18, 0.32],
        "tilt_range": [-8.0, 8.0],
        "camera_target": [0.0, 0.0, 0.45],
        "camera_focal_length": 40.0,
        "camera_distance_range": [2.6, 3.5],
        "camera_height_range": [0.55, 1.15],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "rigid_push": {
        "radius_range": [0.18, 0.26],
        "mass_range": [0.7, 1.6],
        "height_range": [0.0, 0.02],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.85, 1.20],
        "y_offset_range": [-0.08, 0.08],
        "speed_range": [1.2, 2.4],
        "lateral_speed_range": [-0.16, 0.16],
        "vertical_speed_range": [0.0, 0.0],
        "angular_speed_range": [-0.5, 0.5],
        "restitution_range": [0.22, 0.50],
        "friction_range": [0.25, 0.65],
        "rigid_size_x_range": [0.28, 0.48],
        "rigid_size_y_range": [0.22, 0.40],
        "rigid_size_z_range": [0.30, 0.58],
        "tilt_range": [-3.0, 3.0],
        "camera_target": [-0.15, 0.0, 0.32],
        "camera_focal_length": 38.0,
        "camera_distance_range": [2.8, 3.7],
        "camera_height_range": [0.45, 1.05],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "cylinder_ramp": {
        "mass_range": [0.6, 1.3],
        "drop_height_range": [0.0, 0.0],
        "x_extent_range": [0.55, 0.85],
        "y_offset_range": [-0.08, 0.08],
        "speed_range": [0.15, 0.70],
        "lateral_speed_range": [-0.04, 0.04],
        "vertical_speed_range": [-0.08, 0.02],
        "angular_speed_range": [2.0, 7.0],
        "restitution_range": [0.08, 0.28],
        "friction_range": [0.35, 0.75],
        "rigid_size_x_range": [0.22, 0.44],
        "rigid_size_y_range": [0.22, 0.44],
        "rigid_size_z_range": [0.22, 0.44],
        "tilt_range": [-2.0, 2.0],
        "camera_target": [-0.20, 0.0, 0.45],
        "camera_focal_length": 38.0,
        "camera_distance_range": [2.9, 3.8],
        "camera_height_range": [0.55, 1.20],
        "camera_azimuth_range": [0.0, 360.0],
    },
}



GENERIC_SAMPLING_DEFAULTS = {
    "drop_height_range": [1.25, 1.85],
    "wall_distance_range": [2.1, 2.9],
    "occluder_y_range": [-1.35, -1.05],
    "occluder_size_range": [0.40, 0.58],
    "rigid_size_x_range": [0.25, 0.50],
    "rigid_size_y_range": [0.25, 0.50],
    "rigid_size_z_range": [0.25, 0.80],
    "tilt_range": [-5.0, 5.0],
    "angular_speed_range": [-6.0, 6.0],
}


def parse_range(raw: list[float], name: str) -> tuple[float, float]:
    if len(raw) != 2:
        raise ValueError(f"{name} must contain exactly two values.")
    low, high = float(raw[0]), float(raw[1])
    if high < low:
        low, high = high, low
    return low, high


def sample_range(rng: random.Random, bounds: tuple[float, float]) -> float:
    return rng.uniform(bounds[0], bounds[1])


def quat_from_euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> list[float]:
    rx, ry, rz = (math.radians(value) for value in (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return [
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ]


def quat_xyzw_to_matrix(quat: list[float]) -> list[list[float]]:
    x, y, z, w = (float(value) for value in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-8:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def box_min_corner_z(size: list[float], quat_xyzw: list[float]) -> float:
    rotation = quat_xyzw_to_matrix(quat_xyzw)
    half = [0.5 * float(value) for value in size]
    min_z = float("inf")
    for sx in (-half[0], half[0]):
        for sy in (-half[1], half[1]):
            for sz in (-half[2], half[2]):
                z = rotation[2][0] * sx + rotation[2][1] * sy + rotation[2][2] * sz
                min_z = min(min_z, z)
    return min_z


def lift_box_position_to_floor(position: list[float], size: list[float], quat_xyzw: list[float], clearance: float = 0.0) -> list[float]:
    lifted = [float(value) for value in position]
    min_world_z = lifted[2] + box_min_corner_z(size, quat_xyzw)
    if min_world_z < clearance:
        lifted[2] += clearance - min_world_z
    return lifted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--sample-indices", type=str, help="Comma-separated original sample indices to generate; preserves their numbering.")
    parser.add_argument("--sphere-hit-initial-gap", type=float, help="Desired initial surface gap between the ball and cuboid in sphere_hits_cuboid_occluded.")
    parser.add_argument("--trajectory-fit-camera", action="store_true", help="Fit one fixed camera to all finite object bounds after simulation.")
    parser.add_argument("--camera-fit-margin", type=float, default=0.06, help="Fraction of each image half-width left clear when fitting the camera.")
    parser.add_argument("--camera-fit-min-distance", type=float, default=0.0, help="Minimum horizontal camera distance when fitting the camera.")
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument(
        "--scenarios",
        default="two_ball_collision",
        help="Comma-separated physics tests to cycle through, including cuboid_drop,cuboid_tip,cube_slide,table_edge_fall,stacked_cuboids,rigid_push,cylinder_ramp.",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--preprocess-workers", type=int, default=None)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Skip raw samples that already have metadata and rendered frames.")
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--no-save-camera-metadata", action="store_true", help="Do not persist camera metadata in raw physics_metadata.json files.")
    parser.add_argument("--retries", type=int, default=0, help="Retry failed sample generation commands.")
    parser.add_argument("--min-table-fall", type=float, default=0.1, help="Desired rigid_0 vertical range for table_edge_fall; try doubling outward speed once if missed, then keep the sample.")

    parser.add_argument("--blender-bin", default="blender")
    parser.add_argument("--device", choices=("AUTO", "CPU", "GPU"), default="CPU")
    parser.add_argument("--gpu-ids", default=None, help="Comma-separated GPU ids to cycle across workers.")
    parser.add_argument(
        "--blender-threads",
        type=int,
        default=1,
        help="Threads per Blender render process. Keep low when using multiple workers on CPU.",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--sphere-subdivisions", type=int, default=4)
    parser.add_argument(
        "--sequence-normalize-surfaces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Apply one shared center/scale transform per sequence during preprocessing. "
            "Enabled by default for physics training data; use --no-sequence-normalize-surfaces to disable."
        ),
    )
    parser.add_argument(
        "--include-static-parts",
        action="store_true",
        help="Include floor/wall/occluder static interaction geometry as supervised physics parts during preprocessing.",
    )
    parser.add_argument("--floor-size", type=float, default=5.0, help="Side length for generated floor plane static parts.")
    parser.add_argument(
        "--write-masks",
        action="store_true",
        help="Keep Blender object-mask PNG outputs in the raw sample folders.",
    )
    parser.add_argument(
        "--clean-border-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After preprocessing, remove manifest frames where monitored dynamic object masks touch the image border. "
            "Enabled by default; use --no-clean-border-frames to keep the raw manifest."
        ),
    )
    parser.add_argument(
        "--clean-object-prefix",
        action="append",
        default=None,
        help=(
            "Object name prefix monitored by the border cleaner. Can be repeated. "
            "Defaults to ball_, rigid_, and cylinder_."
        ),
    )
    parser.add_argument("--clean-min-frames", type=int, default=4)
    parser.add_argument("--clean-workers", type=int, default=None)
    parser.add_argument(
        "--clean-backup-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "outputs" / "data_cleanup",
    )
    parser.add_argument("--clean-report", type=Path, default=None)

    parser.add_argument("--radius-range", type=float, nargs=2, default=None)
    parser.add_argument("--mass-range", type=float, nargs=2, default=None)
    parser.add_argument("--height-range", type=float, nargs=2, default=None)
    parser.add_argument("--drop-height-range", type=float, nargs=2, default=None)
    parser.add_argument("--wall-distance-range", type=float, nargs=2, default=None)
    parser.add_argument("--occluder-y-range", type=float, nargs=2, default=None)
    parser.add_argument("--occluder-size-range", type=float, nargs=2, default=None)
    parser.add_argument("--x-extent-range", type=float, nargs=2, default=None)
    parser.add_argument("--y-offset-range", type=float, nargs=2, default=None)
    parser.add_argument("--speed-range", type=float, nargs=2, default=None)
    parser.add_argument("--lateral-speed-range", type=float, nargs=2, default=None)
    parser.add_argument("--vertical-speed-range", type=float, nargs=2, default=None)
    parser.add_argument("--angular-speed-range", type=float, nargs=2, default=[-6.0, 6.0])
    parser.add_argument("--restitution-range", type=float, nargs=2, default=None)
    parser.add_argument("--friction-range", type=float, nargs=2, default=None)

    parser.add_argument("--camera-distance-range", type=float, nargs=2, default=None)
    parser.add_argument("--camera-height-range", type=float, nargs=2, default=None)
    parser.add_argument("--camera-azimuth-range", type=float, nargs=2, default=None)
    parser.add_argument("--light-energy-range", type=float, nargs=2, default=[320.0, 520.0])
    parser.add_argument("--light-size-range", type=float, nargs=2, default=[4.0, 7.0])
    parser.add_argument("--light-distance-range", type=float, nargs=2, default=[2.5, 3.5])
    parser.add_argument("--light-height-range", type=float, nargs=2, default=[2.8, 3.8])
    parser.add_argument(
        "--random-light",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Randomize light azimuth. Disabled by default for clean training data.",
    )
    parser.add_argument(
        "--max-dynamic-abs-xy",
        type=float,
        default=2.35,
        help="Reject generated training samples when any dynamic object center leaves this |x|/|y| bound. Use <=0 to disable.",
    )
    parser.add_argument(
        "--max-dynamic-z",
        type=float,
        default=2.20,
        help="Reject generated training samples when any dynamic object center exceeds this z bound. Use <=0 to disable.",
    )
    parser.add_argument(
        "--looks",
        default="red,blue,green,orange,white",
        help="Comma-separated material look choices to sample.",
    )
    parser.add_argument("--vary-static-colors", action="store_true")
    parser.add_argument("--diverse-colors", action="store_true")
    parser.add_argument(
        "--floor-looks",
        default="gray,light_gray,blue_gray",
        help="Comma-separated floor material look choices to sample.",
    )
    parser.add_argument(
        "--world-color",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        help="Renderer world background color as RGB. Defaults to white for neutral training data.",
    )
    parser.add_argument(
        "--floor-color",
        type=float,
        nargs=4,
        default=None,
        help="Optional fixed floor color as RGBA. If omitted, --floor-looks is sampled.",
    )
    return parser.parse_args()


def scenario_list(raw: str) -> list[str]:
    scenarios = [item.strip() for item in raw.split(",") if item.strip()]
    valid = {"two_ball_collision", "ball_drop", "rolling_occluder", "ball_bounce_static_cube", "sphere_hits_cuboid_occluded", "cuboid_tip_occluded", "cuboid_fall_occluded", "wall_impact", "cuboid_drop", "cuboid_tip", "cube_slide", "table_edge_fall", "stacked_cuboids", "rigid_push", "cylinder_ramp"}
    invalid = [item for item in scenarios if item not in valid]
    if invalid:
        raise ValueError(f"Unknown scenario(s): {invalid}. Valid scenarios: {sorted(valid)}")
    return scenarios or ["two_ball_collision"]


def format_command(cmd: list[str]) -> str:
    return " ".join(subprocess.list2cmdline([part]) for part in cmd)


def run_command(
    cmd: list[str],
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
) -> None:
    if log_path is None:
        subprocess.run(cmd, check=True, env=env)
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now().isoformat(timespec='seconds')}] Running:\n")
        log.write(f"{format_command(cmd)}\n\n")
        log.flush()
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        log.write(f"\n[{datetime.now().isoformat(timespec='seconds')}] Exit code: {result.returncode}\n")
        log.flush()

    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd)


def scenario_default_range(scenario: str, key: str) -> list[float]:
    defaults = SCENARIO_SAMPLING_DEFAULTS.get(scenario, SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"])
    value = defaults.get(key, SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"].get(key, GENERIC_SAMPLING_DEFAULTS.get(key)))
    if value is None:
        raise KeyError(f"No default range for {scenario}.{key}")
    return list(value)


def range_arg(args: argparse.Namespace, scenario: str, attr: str) -> list[float]:
    value = getattr(args, attr, None)
    if value is not None:
        return list(value)
    return scenario_default_range(scenario, attr)


def scenario_camera_target(scenario: str) -> list[float]:
    defaults = SCENARIO_SAMPLING_DEFAULTS.get(scenario, SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"])
    return list(defaults.get("camera_target", SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"]["camera_target"]))


def scenario_camera_focal_length(scenario: str) -> float:
    defaults = SCENARIO_SAMPLING_DEFAULTS.get(scenario, SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"])
    fallback = {"two_ball_collision": 35.0, "ball_drop": 28.0, "rolling_occluder": 35.0, "wall_impact": 30.0}
    return float(defaults.get("camera_focal_length", fallback.get(scenario, 35.0)))


def sample_params(args: argparse.Namespace, sample_idx: int, scenario: str) -> dict[str, object]:
    rng = random.Random(args.seed + sample_idx)
    radius_range = parse_range(range_arg(args, scenario, "radius_range"), "--radius-range")
    mass_range = parse_range(range_arg(args, scenario, "mass_range"), "--mass-range")
    height_range = parse_range(range_arg(args, scenario, "height_range"), "--height-range")
    drop_height_range = parse_range(range_arg(args, scenario, "drop_height_range"), "--drop-height-range")
    wall_distance_range = parse_range(range_arg(args, scenario, "wall_distance_range"), "--wall-distance-range")
    occluder_y_range = parse_range(range_arg(args, scenario, "occluder_y_range"), "--occluder-y-range")
    occluder_size_range = parse_range(range_arg(args, scenario, "occluder_size_range"), "--occluder-size-range")
    x_extent_range = parse_range(range_arg(args, scenario, "x_extent_range"), "--x-extent-range")
    y_offset_range = parse_range(range_arg(args, scenario, "y_offset_range"), "--y-offset-range")
    speed_range = parse_range(range_arg(args, scenario, "speed_range"), "--speed-range")
    lateral_speed_range = parse_range(range_arg(args, scenario, "lateral_speed_range"), "--lateral-speed-range")
    vertical_speed_range = parse_range(range_arg(args, scenario, "vertical_speed_range"), "--vertical-speed-range")
    angular_speed_range = parse_range(range_arg(args, scenario, "angular_speed_range"), "--angular-speed-range")
    restitution_range = parse_range(range_arg(args, scenario, "restitution_range"), "--restitution-range")
    friction_range = parse_range(range_arg(args, scenario, "friction_range"), "--friction-range")
    camera_distance_range = parse_range(range_arg(args, scenario, "camera_distance_range"), "--camera-distance-range")
    camera_height_range = parse_range(range_arg(args, scenario, "camera_height_range"), "--camera-height-range")
    camera_azimuth_range = parse_range(range_arg(args, scenario, "camera_azimuth_range"), "--camera-azimuth-range")
    light_energy_range = parse_range(args.light_energy_range, "--light-energy-range")
    light_size_range = parse_range(args.light_size_range, "--light-size-range")
    light_distance_range = parse_range(args.light_distance_range, "--light-distance-range")
    light_height_range = parse_range(args.light_height_range, "--light-height-range")
    rigid_size_x_range = parse_range(range_arg(args, scenario, "rigid_size_x_range"), "--rigid-size-x-range")
    rigid_size_y_range = parse_range(range_arg(args, scenario, "rigid_size_y_range"), "--rigid-size-y-range")
    rigid_size_z_range = parse_range(range_arg(args, scenario, "rigid_size_z_range"), "--rigid-size-z-range")
    tilt_range = parse_range(range_arg(args, scenario, "tilt_range"), "--tilt-range")
    stable_tip_tilt_range = parse_range(
        range_arg(args, scenario, "stable_tip_tilt_range") if scenario == "cuboid_tip" else range_arg(args, scenario, "tilt_range"),
        "--stable-tip-tilt-range",
    )
    stable_tip_angular_speed_range = parse_range(
        range_arg(args, scenario, "stable_tip_angular_speed_range") if scenario == "cuboid_tip" else range_arg(args, scenario, "angular_speed_range"),
        "--stable-tip-angular-speed-range",
    )
    looks = [look.strip() for look in args.looks.split(",") if look.strip()]
    floor_looks = [look.strip() for look in args.floor_looks.split(",") if look.strip()]

    x0 = sample_range(rng, x_extent_range)
    x1 = sample_range(rng, x_extent_range)
    y0 = sample_range(rng, y_offset_range)
    y1 = sample_range(rng, y_offset_range)
    speed0 = sample_range(rng, speed_range)
    speed1 = sample_range(rng, speed_range)
    lateral0 = sample_range(rng, lateral_speed_range)
    lateral1 = sample_range(rng, lateral_speed_range)
    vertical0 = sample_range(rng, vertical_speed_range)
    vertical1 = sample_range(rng, vertical_speed_range)
    ball_0_radius_value = sample_range(rng, radius_range)
    ball_1_radius_value = sample_range(rng, radius_range)
    ball_0_mass_value = sample_range(rng, mass_range)
    ball_1_mass_value = sample_range(rng, mass_range)
    ball_0_height_value = sample_range(rng, height_range)
    ball_1_height_value = sample_range(rng, height_range)
    rigid_mass_value = sample_range(rng, mass_range)

    ball_0_xy = [-x0, y0]
    ball_1_xy = [x1, y1]
    ball_0_velocity = [speed0, lateral0, vertical0]
    ball_1_velocity = [-speed1, lateral1, vertical1]
    if scenario == "rolling_occluder" and rng.random() < 0.5:
        ball_0_xy = [x0, y0]
        ball_1_xy = [-x1, y1]
        ball_0_velocity = [-speed0, lateral0, vertical0]
        ball_1_velocity = [speed1, lateral1, vertical1]

    rigid_size = [
        sample_range(rng, rigid_size_x_range),
        sample_range(rng, rigid_size_y_range),
        sample_range(rng, rigid_size_z_range),
    ]
    stable_tip_variant = scenario == "cuboid_tip" and rng.random() < 0.25
    if scenario == "cuboid_tip" and stable_tip_variant:
        if rng.random() < 0.5:
            side = rng.uniform(0.38, 0.58)
            rigid_size = [side, side * rng.uniform(0.85, 1.10), side * rng.uniform(0.85, 1.15)]
        else:
            rigid_size = [rng.uniform(0.45, 0.70), rng.uniform(0.32, 0.58), rng.uniform(0.14, 0.30)]
    if scenario == "cube_slide":
        side = sum(rigid_size) / 3.0
        rigid_size = [side, side, side]
    slide_direction = rng.choice([-1.0, 1.0]) if scenario == "cube_slide" else 1.0
    rigid_x = -slide_direction * x0 if scenario == "cube_slide" else rng.uniform(-x0, x0)
    rigid_y = y0
    drop_height = sample_range(rng, drop_height_range)
    rigid_z = max(0.5 * rigid_size[2], drop_height)
    if scenario == "cuboid_tip":
        rigid_z = 0.5 * rigid_size[2]
    if scenario == "cube_slide":
        rigid_z = 0.5 * rigid_size[2]
    tilt = sample_range(rng, stable_tip_tilt_range if stable_tip_variant else tilt_range)
    tilt_axis_sign = -1.0 if rng.random() < 0.5 else 1.0
    rigid_quaternion = quat_from_euler_xyz(tilt_axis_sign * tilt, rng.uniform(-abs(tilt), abs(tilt)), rng.uniform(0.0, 360.0))
    rigid_position = lift_box_position_to_floor([rigid_x, rigid_y, rigid_z], rigid_size, rigid_quaternion)
    rigid_velocity = [speed0, lateral0, vertical0]
    if scenario in {"cuboid_drop", "cuboid_tip"}:
        rigid_velocity = [rng.choice([-1.0, 1.0]) * speed0, lateral0, vertical0]
    rigid_angular_velocity = [sample_range(rng, angular_speed_range) for _ in range(3)]
    if scenario == "cuboid_tip":
        if stable_tip_variant:
            tip_speed = sample_range(rng, stable_tip_angular_speed_range)
        else:
            tip_speed = abs(sample_range(rng, angular_speed_range))
        rigid_angular_velocity = [0.0, rng.choice([-1.0, 1.0]) * tip_speed, 0.0]
    if scenario == "cube_slide":
        rigid_velocity = [slide_direction * speed0, lateral0, vertical0]
    scenario_config = None
    if scenario == "table_edge_fall":
        table_height = rng.uniform(0.48, 0.68)
        top_thickness = 0.10
        table_size = [rng.uniform(1.35, 1.75), rng.uniform(0.78, 1.02), top_thickness]
        leg_radius = rng.uniform(0.035, 0.055)
        scenario_config = {
            "objects": {
                "rigid_0": {"type": "box", "dynamic": True, "size": rigid_size, "mass": sample_range(rng, mass_range)},
                "table": {
                    "type": "table",
                    "dynamic": False,
                    "size": table_size,
                    "position": [0.0, 0.0, 0.0],
                    "top_height": table_height,
                    "top_thickness": top_thickness,
                    "leg_radius": leg_radius,
                    "leg_count": 4,
                },
                "floor": {"type": "plane", "dynamic": False},
            }
        }
        rigid_position = [rng.uniform(0.55, 0.78), rigid_y, table_height + top_thickness + 0.5 * rigid_size[2]]
        rigid_velocity = [abs(speed0), lateral0, 0.0]  # +X is toward the table edge.
    if scenario == "rigid_push":
        rigid_position = [rng.uniform(-0.05, 0.25), rigid_y, 0.5 * rigid_size[2]]
        rigid_velocity = [0.0, 0.0, 0.0]
        rigid_angular_velocity = [0.0, 0.0, 0.0]
        ball_0_xy = [-x0, y0]
        ball_0_velocity = [speed0, lateral0, 0.0]
    if scenario == "stacked_cuboids":
        base_size = rigid_size
        mid_size = [rng.uniform(0.34, 0.50), rng.uniform(0.28, 0.42), rng.uniform(0.18, 0.32)]
        top_size = [rng.uniform(0.28, 0.44), rng.uniform(0.24, 0.38), rng.uniform(0.16, 0.30)]
        base_z = 0.5 * base_size[2] + rng.uniform(0.00, 0.04)
        mid_z = base_size[2] + 0.5 * mid_size[2] + rng.uniform(0.04, 0.16)
        top_z = base_size[2] + mid_size[2] + 0.5 * top_size[2] + rng.uniform(0.06, 0.20)
        yaw1 = rng.uniform(-12.0, 12.0)
        yaw2 = rng.uniform(-18.0, 18.0)
        scenario_config = {
            "objects": {
                "rigid_0": {"type": "box", "dynamic": True, "size": base_size, "mass": sample_range(rng, mass_range), "color": LOOK_COLORS.get(rng.choice(looks), LOOK_COLORS["red"])},
                "rigid_1": {"type": "box", "dynamic": True, "size": mid_size, "mass": sample_range(rng, mass_range), "color": LOOK_COLORS.get(rng.choice(looks), LOOK_COLORS["blue"])},
                "rigid_2": {"type": "box", "dynamic": True, "size": top_size, "mass": sample_range(rng, mass_range), "color": LOOK_COLORS.get(rng.choice(looks), LOOK_COLORS["green"])},
                "floor": {"type": "plane", "dynamic": False},
            },
            "rigid_0_position": [rng.uniform(-0.04, 0.04), rigid_y, base_z],
            "rigid_1_position": [rng.uniform(0.02, 0.14), rigid_y + rng.uniform(-0.04, 0.04), mid_z],
            "rigid_2_position": [rng.uniform(0.08, 0.22), rigid_y + rng.uniform(-0.05, 0.05), top_z],
            "rigid_0_quaternion": quat_from_euler_xyz(rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-4.0, 4.0)),
            "rigid_1_quaternion": quat_from_euler_xyz(rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0), yaw1),
            "rigid_2_quaternion": quat_from_euler_xyz(rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), yaw2),
            "rigid_0_velocity": [0.0, 0.0, rng.uniform(-0.08, 0.0)],
            "rigid_1_velocity": [rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03), rng.uniform(-0.12, 0.0)],
            "rigid_2_velocity": [rng.uniform(-0.08, 0.08), rng.uniform(-0.04, 0.04), rng.uniform(-0.14, 0.0)],
            "rigid_0_angular_velocity": [rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.2)],
            "rigid_1_angular_velocity": [rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), rng.uniform(-0.35, 0.35)],
            "rigid_2_angular_velocity": [rng.uniform(-0.70, 0.70), rng.uniform(-0.70, 0.70), rng.uniform(-0.55, 0.55)],
        }
        rigid_position = scenario_config["rigid_0_position"]
        rigid_velocity = scenario_config["rigid_0_velocity"]
        rigid_angular_velocity = scenario_config["rigid_0_angular_velocity"]
    if scenario == "ball_bounce_static_cube":
        occluder_width = rng.uniform(0.68, 1.02)
        occluder_depth = rng.uniform(0.28, 0.46)
        occluder_height = rng.uniform(0.78, 1.18)
        occluder_center = [rng.uniform(-0.08, 0.08), sample_range(rng, occluder_y_range), 0.5 * occluder_height]
        shell_radius = rng.uniform(0.65, 1.20)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        phi = rng.uniform(math.radians(5.0), math.radians(88.0))
        direction_from_center = [
            math.sin(phi) * math.cos(theta),
            math.sin(phi) * math.sin(theta),
            math.cos(phi),
        ]
        ball_position = [occluder_center[i] + shell_radius * direction_from_center[i] for i in range(3)]
        occluder_top = occluder_center[2] + 0.5 * occluder_height
        ball_position[2] = max(occluder_top + 0.15 + 0.5 * ball_0_radius_value, ball_position[2])
        impact_target = [
            occluder_center[0] + rng.uniform(-0.18 * occluder_width, 0.18 * occluder_width),
            occluder_center[1] + rng.uniform(-0.18 * occluder_depth, 0.18 * occluder_depth),
            occluder_center[2] + rng.uniform(-0.15 * occluder_height, 0.30 * occluder_height),
        ]
        to_center = [impact_target[i] - ball_position[i] for i in range(3)]
        norm = max(1e-6, math.sqrt(sum(value * value for value in to_center)))
        aim = [value / norm for value in to_center]
        deviation = [rng.uniform(-0.10, 0.10), rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.10)]
        ball_0_velocity = [speed0 * aim[i] + deviation[i] for i in range(3)]
        ball_0_xy = ball_position[:2]
        ball_0_height_value = max(0.0, ball_position[2] - ball_0_radius_value)
        scenario_config = {
            "objects": {
                "ball_0": {"type": "sphere", "dynamic": True, "radius": ball_0_radius_value, "mass": ball_0_mass_value},
                "occluder_box": {"type": "box", "dynamic": False, "size": [occluder_width, occluder_depth, occluder_height], "position": occluder_center},
                "floor": {"type": "plane", "dynamic": False},
            },
            "ball_0_position": ball_position,
        }

    if scenario == "sphere_hits_cuboid_occluded":
        target_x = rng.uniform(-0.12, 0.12)
        target_y = y0
        rigid_position = [target_x, target_y, 0.5 * rigid_size[2]]
        rigid_quaternion = quat_from_euler_xyz(rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-6.0, 6.0))
        rigid_velocity = [0.0, 0.0, 0.0]
        rigid_angular_velocity = [0.0, 0.0, 0.0]
        approach_side = rng.choice([-1.0, 1.0])
        if args.sphere_hit_initial_gap is None:
            spawn_offset = x0
        else:
            if args.sphere_hit_initial_gap < 0:
                raise ValueError("--sphere-hit-initial-gap must be nonnegative")
            spawn_offset = 0.5 * rigid_size[0] + ball_0_radius_value + args.sphere_hit_initial_gap
        ball_0_xy = [target_x - approach_side * spawn_offset, target_y + rng.uniform(-0.01, 0.01)]
        ball_0_height_value = max(0.0, 0.5 * rigid_size[2] - ball_0_radius_value + rng.uniform(-0.015, 0.015))
        ball_0_velocity = [approach_side * speed0, lateral0, abs(vertical0)]
        rigid_mass_value = rng.uniform(3.0, 5.5)
        occluder_width = rng.uniform(0.64, 0.88)
        occluder_depth = rng.uniform(0.22, 0.30)
        occluder_height = rng.uniform(0.78, 1.08)
        occluder_y = sample_range(rng, occluder_y_range)
        scenario_config = {
            "objects": {
                "ball_0": {"type": "sphere", "dynamic": True, "radius": ball_0_radius_value, "mass": ball_0_mass_value},
                "rigid_0": {"type": "box", "dynamic": True, "size": rigid_size, "mass": rigid_mass_value},
                "occluder_box": {"type": "box", "dynamic": False, "size": [occluder_width, occluder_depth, occluder_height], "position": [-0.05, occluder_y, 0.5 * occluder_height]},
                "floor": {"type": "plane", "dynamic": False},
            },
            "approach_side": "left" if approach_side > 0.0 else "right",
        }
    if scenario == "cuboid_tip_occluded":
        occluder_width = rng.uniform(0.68, 0.96)
        occluder_depth = rng.uniform(0.28, 0.42)
        occluder_height = rng.uniform(0.82, 1.18)
        occluder_y = sample_range(rng, occluder_y_range)
        occluder_center = [0.0, occluder_y, 0.5 * occluder_height]
        beside = rng.choice([-1.0, 1.0])
        rigid_quaternion = quat_from_euler_xyz(
            tilt_axis_sign * sample_range(rng, stable_tip_tilt_range),
            rng.uniform(-8.0, 8.0),
            rng.uniform(0.0, 360.0),
        )
        y_clearance = 0.5 * occluder_depth + 0.5 * max(rigid_size[0], rigid_size[1]) + rng.uniform(0.08, 0.20)
        x_offset = beside * rng.uniform(0.12, 0.34)
        rigid_position = [x_offset, occluder_y + y_clearance, 0.5 * rigid_size[2]]
        rigid_position = lift_box_position_to_floor(rigid_position, rigid_size, rigid_quaternion, clearance=0.012)
        target = [rigid_position[0] * rng.uniform(0.35, 0.70), occluder_y - rng.uniform(0.04, 0.14), 0.5 * rigid_size[2]]
        to_target = [target[i] - rigid_position[i] for i in range(3)]
        norm = max(1e-6, math.sqrt(sum(value * value for value in to_target)))
        rigid_velocity = [speed0 * value / norm for value in to_target]
        rigid_velocity[2] = min(rigid_velocity[2], 0.0)
        tip_speed = abs(sample_range(rng, angular_speed_range))
        rigid_angular_velocity = [rng.uniform(-0.20, 0.20), rng.choice([-1.0, 1.0]) * tip_speed, rng.uniform(-0.20, 0.20)]
        scenario_config = {
            "objects": {
                "rigid_0": {"type": "box", "dynamic": True, "size": rigid_size, "mass": rigid_mass_value},
                "occluder_box": {"type": "box", "dynamic": False, "size": [occluder_width, occluder_depth, occluder_height], "position": occluder_center},
                "floor": {"type": "plane", "dynamic": False},
            },
            "occluder_clearance_y": y_clearance,
        }

    if scenario == "cuboid_fall_occluded":
        occluder_width = rng.uniform(0.70, 0.98)
        occluder_depth = rng.uniform(0.28, 0.44)
        occluder_height = rng.uniform(0.92, 1.24)
        occluder_y = sample_range(rng, occluder_y_range)
        occluder_center = [0.0, occluder_y, 0.5 * occluder_height]
        behind_y = occluder_y + rng.uniform(0.34, 0.82)
        rigid_position = [rng.uniform(-x0, x0), behind_y, min(2.15, max(drop_height + 0.25, 0.5 * rigid_size[2] + occluder_height + 0.42))]
        rigid_quaternion = quat_from_euler_xyz(tilt_axis_sign * tilt, rng.uniform(-abs(tilt), abs(tilt)), rng.uniform(0.0, 360.0))
        target = [rng.uniform(-0.22, 0.22), occluder_y + rng.uniform(0.46, 0.94), 0.5 * rigid_size[2]]
        to_target = [target[i] - rigid_position[i] for i in range(3)]
        norm = max(1e-6, math.sqrt(sum(value * value for value in to_target)))
        rigid_velocity = [speed0 * value / norm + (lateral0 if i == 1 else 0.0) for i, value in enumerate(to_target)]
        rigid_velocity[1] = abs(rigid_velocity[1])
        rigid_angular_velocity = [sample_range(rng, angular_speed_range) for _ in range(3)]
        scenario_config = {
            "objects": {
                "rigid_0": {"type": "box", "dynamic": True, "size": rigid_size, "mass": rigid_mass_value},
                "occluder_box": {"type": "box", "dynamic": False, "size": [occluder_width, occluder_depth, occluder_height], "position": occluder_center},
                "floor": {"type": "plane", "dynamic": False},
            }
        }


    if scenario == "cylinder_ramp":
        ramp_length = rng.uniform(1.35, 1.85)
        ramp_width = rng.uniform(0.72, 1.02)
        ramp_height = rng.uniform(0.26, 0.56)
        cyl_radius = sample_range(rng, radius_range)
        cyl_height = rng.uniform(0.34, 0.58)
        axis_angle = rng.uniform(0.0, 2.0 * math.pi)
        slope = ramp_height / ramp_length
        normal_len = math.sqrt(slope * slope + 1.0)
        normal = [-slope / normal_len, 0.0, 1.0 / normal_len]
        down = [-1.0 / normal_len, 0.0, -slope / normal_len]
        across = [0.0, 1.0, 0.0]
        axis = [math.cos(axis_angle) * down[i] + math.sin(axis_angle) * across[i] for i in range(3)]
        # Quaternion rotating local +Z cylinder axis to the sampled in-ramp-plane axis.
        cross = [-axis[1], axis[0], 0.0]
        dot = axis[2]
        norm = math.sqrt(sum(v * v for v in cross))
        if norm < 1e-8:
            cyl_quat = [0.0, 0.0, 0.0, 1.0] if dot > 0 else [1.0, 0.0, 0.0, 0.0]
        else:
            angle = math.acos(max(-1.0, min(1.0, dot)))
            sin_half = math.sin(0.5 * angle)
            cyl_quat = [cross[0] / norm * sin_half, cross[1] / norm * sin_half, cross[2] / norm * sin_half, math.cos(0.5 * angle)]
        local_x = rng.uniform(-0.35 * ramp_length, 0.30 * ramp_length)
        local_y = rng.uniform(-0.22 * ramp_width, 0.22 * ramp_width)
        local_z = ramp_height * (local_x + 0.5 * ramp_length) / ramp_length
        cyl_position = [local_x + cyl_radius * normal[0], local_y + cyl_radius * normal[1], local_z + cyl_radius * normal[2] + 0.01]
        scenario_config = {
            "objects": {
                "cylinder_0": {"type": "cylinder", "dynamic": True, "radius": cyl_radius, "height": cyl_height, "mass": sample_range(rng, mass_range)},
                "ramp": {"type": "triangular_ramp", "dynamic": False, "size": [ramp_length, ramp_width, ramp_height], "position": [0.0, 0.0, 0.0]},
                "floor": {"type": "plane", "dynamic": False},
            },
            "cylinder_0_position": cyl_position,
            "cylinder_0_quaternion": cyl_quat,
            "cylinder_0_velocity": [speed0 * down[0], lateral0, speed0 * down[2]],
            "cylinder_0_angular_velocity": [axis[i] * (speed0 / max(cyl_radius, 1e-4)) for i in range(3)],
            "cylinder_axis_angle_to_downhill_rad": axis_angle,
        }
        rigid_velocity = [speed0, lateral0, vertical0]

    return {
        "seed": args.seed + sample_idx,
        "ball_0_radius": ball_0_radius_value,
        "ball_1_radius": ball_1_radius_value,
        "ball_0_mass": ball_0_mass_value,
        "ball_1_mass": ball_1_mass_value,
        "ball_0_xy": ball_0_xy,
        "ball_1_xy": ball_1_xy,
        "ball_0_height": ball_0_height_value,
        "ball_1_height": ball_1_height_value,
        "ball_0_position": scenario_config.get("ball_0_position") if isinstance(scenario_config, dict) else None,
        "drop_height": drop_height,
        "wall_distance": sample_range(rng, wall_distance_range),
        "occluder_y": sample_range(rng, occluder_y_range),
        "occluder_size": sample_range(rng, occluder_size_range),
        "ball_0_velocity": ball_0_velocity,
        "ball_1_velocity": ball_1_velocity,
        "ball_0_angular_velocity": [sample_range(rng, angular_speed_range) for _ in range(3)],
        "ball_1_angular_velocity": [sample_range(rng, angular_speed_range) for _ in range(3)],
        "rigid_size": rigid_size,
        "rigid_mass": rigid_mass_value,
        "rigid_position": rigid_position,
        "rigid_quaternion": rigid_quaternion,
        "rigid_velocity": rigid_velocity,
        "rigid_angular_velocity": rigid_angular_velocity,
        "restitution": sample_range(rng, restitution_range),
        "lateral_friction": sample_range(rng, friction_range),
        "camera_distance": sample_range(rng, camera_distance_range),
        "camera_height": sample_range(rng, camera_height_range),
        "camera_azimuth": sample_range(rng, camera_azimuth_range),
        "camera_target": scenario_camera_target(scenario),
        "camera_focal_length": scenario_camera_focal_length(scenario),
        "light_energy": sample_range(rng, light_energy_range),
        "light_size": sample_range(rng, light_size_range),
        "light_distance": sample_range(rng, light_distance_range),
        "light_height": sample_range(rng, light_height_range),
        "ball_0_look": (ball_0_look := rng.choice(looks)),
        "ball_1_look": rng.choice([look for look in looks if look != ball_0_look] or looks),
        "rigid_look": rng.choice(looks),
        "floor_look": rng.choice(floor_looks),
        "scenario_config": scenario_config,
    }


def cli_float(value: float) -> str:
    text = f"{float(value):.17f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def extend_vec(cmd: list[str], flag: str, values: list[float]) -> None:
    cmd.append(flag)
    cmd.extend(cli_float(value) for value in values)


def build_sample_command(args: argparse.Namespace, sample_idx: int, sample_dir: Path, scenario: str) -> list[str]:
    params = sample_params(args, sample_idx, scenario)
    cmd = [
        sys.executable,
        str(RUN_ONE),
        "--output-dir",
        str(sample_dir),
        "--blender-bin",
        args.blender_bin,
        "--scenario",
        scenario,
        "--num-frames",
        str(args.num_frames),
        "--fps",
        str(args.fps),
        "--seed",
        str(params["seed"]),
        "--ball-0-radius",
        str(params["ball_0_radius"]),
        "--ball-1-radius",
        str(params["ball_1_radius"]),
        "--ball-0-mass",
        str(params["ball_0_mass"]),
        "--ball-1-mass",
        str(params["ball_1_mass"]),
        "--ball-0-height",
        str(params["ball_0_height"]),
        "--ball-1-height",
        str(params["ball_1_height"]),
        "--restitution",
        str(params["restitution"]),
        "--lateral-friction",
        str(params["lateral_friction"]),
        "--resolution",
        str(args.resolution),
        "--samples",
        str(args.samples),
        "--device",
        args.device,
        "--blender-threads",
        str(args.blender_threads),
        "--random-view",
        "--view-seed",
        str(params["seed"]),
        "--camera-target",
        *(str(value) for value in params["camera_target"]),
        "--camera-distance",
        str(params["camera_distance"]),
        "--camera-height",
        str(params["camera_height"]),
        "--camera-azimuth",
        str(params["camera_azimuth"]),
        "--camera-focal-length",
        str(params["camera_focal_length"]),
        "--light-seed",
        str(params["seed"]),
        "--light-energy",
        str(params["light_energy"]),
        "--light-size",
        str(params["light_size"]),
        "--light-distance",
        str(params["light_distance"]),
        "--light-height",
        str(params["light_height"]),
        "--light-location",
        "0.0",
        "-2.7",
        "3.3",
        "--max-dynamic-abs-xy",
        str(args.max_dynamic_abs_xy),
        "--max-dynamic-z",
        str(args.max_dynamic_z),
        "--ball-0-look",
        str(params["ball_0_look"]),
        "--ball-1-look",
        str(params["ball_1_look"]),
        "--rigid-look",
        str(params["rigid_look"]),
        "--floor-look",
        str(params["floor_look"]),
        "--world-color",
        *(str(value) for value in args.world_color),
        "--skip-transforms",
        "--skip-canonical-meshes",
    ]
    scenario_config = params.get("scenario_config")
    if scenario_config:
        config_path = sample_dir / "scenario_config.json"
        config_path.write_text(json.dumps(scenario_config, indent=2), encoding="utf-8")
        cmd.extend(["--scenario-config", str(config_path)])
    if args.no_save_camera_metadata:
        cmd.append("--skip-camera-metadata")
    if args.floor_color is not None:
        extend_vec(cmd, "--floor-color", args.floor_color)
    if args.vary_static_colors:
        cmd.append("--vary-static-colors")
    if args.diverse_colors:
        cmd.append("--diverse-colors")
    if args.random_light:
        cmd.append("--random-light")
    if args.write_masks:
        cmd.append("--write-amodal-masks")
    else:
        cmd.append("--skip-masks")
    cmd.extend(["--drop-height", str(params["drop_height"])])
    extend_vec(cmd, "--rigid-size", params["rigid_size"])  # type: ignore[arg-type]
    cmd.extend(["--rigid-mass", str(params["rigid_mass"])])
    extend_vec(cmd, "--rigid-position", params["rigid_position"])  # type: ignore[arg-type]
    extend_vec(cmd, "--rigid-quaternion", params["rigid_quaternion"])  # type: ignore[arg-type]
    extend_vec(cmd, "--rigid-velocity", params["rigid_velocity"])  # type: ignore[arg-type]
    extend_vec(cmd, "--rigid-angular-velocity", params["rigid_angular_velocity"])  # type: ignore[arg-type]
    extend_vec(cmd, "--wall-position", [params["wall_distance"], 0.0, 1.0])  # type: ignore[list-item]
    extend_vec(cmd, "--wall-half-extents", [0.05, 2.5, 1.0])
    extend_vec(cmd, "--occluder-position", [0.0, params["occluder_y"], params["occluder_size"]])  # type: ignore[list-item]
    extend_vec(cmd, "--occluder-half-extents", [params["occluder_size"], params["occluder_size"], params["occluder_size"]])  # type: ignore[list-item]
    if params.get("ball_0_position") is not None:
        extend_vec(cmd, "--ball-0-position", params["ball_0_position"])  # type: ignore[arg-type]
    extend_vec(cmd, "--ball-0-xy", params["ball_0_xy"])  # type: ignore[arg-type]
    extend_vec(cmd, "--ball-1-xy", params["ball_1_xy"])  # type: ignore[arg-type]
    extend_vec(cmd, "--ball-0-velocity", params["ball_0_velocity"])  # type: ignore[arg-type]
    extend_vec(cmd, "--ball-1-velocity", params["ball_1_velocity"])  # type: ignore[arg-type]
    extend_vec(cmd, "--ball-0-angular-velocity", params["ball_0_angular_velocity"])  # type: ignore[arg-type]
    extend_vec(cmd, "--ball-1-angular-velocity", params["ball_1_angular_velocity"])  # type: ignore[arg-type]
    return cmd


def raw_sample_complete(sample_dir: Path, num_frames: int, require_masks: bool) -> bool:
    metadata_path = sample_dir / "physics_metadata.json"
    if not metadata_path.is_file():
        return False
    try:
        if len(json.loads(metadata_path.read_text())["frames"]) != num_frames:
            return False
    except (OSError, ValueError, KeyError):
        return False
    for idx in range(num_frames):
        frame = f"frame_{idx:04d}.png"
        if not (sample_dir / "render_rgb" / frame).is_file():
            return False
        if require_masks and not (sample_dir / "masks" / "rigid_0" / frame).is_file():
            return False
    return True


def table_fall_range(metadata_path: Path) -> float:
    metadata = json.loads(metadata_path.read_text())
    z_values = [
        float(frame["objects"]["rigid_0"]["position"][2])
        for frame in metadata["frames"]
    ]
    return max(z_values) - min(z_values) if z_values else 0.0


def run_sample(args: argparse.Namespace, sample_number: int, gpu_ids: list[str]) -> str:
    sample_idx = args.start_index + sample_number
    scenarios = scenario_list(args.scenarios)
    scenario = scenarios[sample_number % len(scenarios)]
    sample_name = f"{scenario}_{sample_idx:06d}"
    sample_dir = args.raw_root / sample_name
    if sample_dir.exists() and args.overwrite:
        shutil.rmtree(sample_dir)
    if args.skip_existing and raw_sample_complete(sample_dir, args.num_frames, args.write_masks):
        return sample_name
    sample_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = gpu_ids[sample_number % len(gpu_ids)]

    env["PYTHONUNBUFFERED"] = "1"
    if args.blender_threads > 0:
        thread_count = str(args.blender_threads)
        env["OMP_NUM_THREADS"] = thread_count
        env["OPENBLAS_NUM_THREADS"] = thread_count
        env["MKL_NUM_THREADS"] = thread_count
        env["NUMEXPR_NUM_THREADS"] = thread_count
    env["TMPDIR"] = str(sample_dir / "tmp")
    env["BLENDER_USER_CONFIG"] = str(sample_dir / "blender_user_config")
    env["BLENDER_USER_CACHE"] = str(sample_dir / "blender_user_cache")
    env["BLENDER_USER_DATAFILES"] = str(sample_dir / "blender_user_datafiles")
    for env_dir in (
        env["TMPDIR"],
        env["BLENDER_USER_CONFIG"],
        env["BLENDER_USER_CACHE"],
        env["BLENDER_USER_DATAFILES"],
    ):
        Path(env_dir).mkdir(parents=True, exist_ok=True)

    log_path = sample_dir / "pipeline.log"
    max_attempts = max(1, int(args.retries) + 1)
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            retry_sample_idx = sample_idx if attempt == 1 else sample_idx + attempt * 1_000_000
            if attempt > 1:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(
                        f"\nRetrying sample after failure: attempt {attempt}/{max_attempts}; "
                        f"resample_index={retry_sample_idx}\n"
                    )
                for child in sample_dir.iterdir():
                    if child == log_path:
                        continue
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                for env_dir in (
                    env["TMPDIR"],
                    env["BLENDER_USER_CONFIG"],
                    env["BLENDER_USER_CACHE"],
                    env["BLENDER_USER_DATAFILES"],
                ):
                    Path(env_dir).mkdir(parents=True, exist_ok=True)
            cmd = build_sample_command(args, retry_sample_idx, sample_dir, scenario)
            if scenario == "table_edge_fall":
                run_command(cmd + ["--skip-render"], env=env, log_path=log_path)
                if args.min_table_fall > 0:
                    fall_range = table_fall_range(sample_dir / "physics_metadata.json")
                    if fall_range < args.min_table_fall:
                        boosted = cmd.copy()
                        velocity_index = boosted.index("--rigid-velocity") + 1
                        boosted[velocity_index] = str(2.0 * float(boosted[velocity_index]))
                        with log_path.open("a", encoding="utf-8") as log:
                            log.write(f"Table fall {fall_range:.4f} < {args.min_table_fall:.4f}; doubling outward speed once.\n")
                        run_command(boosted + ["--skip-render"], env=env, log_path=log_path)
                        fall_range = table_fall_range(sample_dir / "physics_metadata.json")
                        cmd = boosted
                    if fall_range < args.min_table_fall:
                        with log_path.open("a", encoding="utf-8") as log:
                            log.write(f"Keeping table-edge sample with vertical range {fall_range:.4f} < {args.min_table_fall:.4f}.\n")
                run_command(cmd + ["--skip-simulation"], env=env, log_path=log_path)
            elif args.trajectory_fit_camera:
                run_command(cmd + ["--skip-render"], env=env, log_path=log_path)
                metadata = json.loads((sample_dir / "physics_metadata.json").read_text())
                azimuth = float(cmd[cmd.index("--camera-azimuth") + 1])
                height = float(cmd[cmd.index("--camera-height") + 1])
                lens = float(cmd[cmd.index("--camera-focal-length") + 1])
                if not 0 <= args.camera_fit_margin < 0.5 or args.camera_fit_min_distance < 0:
                    raise ValueError('Camera fit margin must be in [0, 0.5), and minimum distance must be nonnegative')
                target, distance = fit_camera(metadata, azimuth, height, lens, margin=args.camera_fit_margin, min_distance=args.camera_fit_min_distance)
                fitted = cmd.copy()
                idx = fitted.index("--camera-target") + 1
                fitted[idx:idx + 3] = [str(value) for value in target]
                fitted[fitted.index("--camera-distance") + 1] = str(distance)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"Fitted camera target={target}, distance={distance:.4f}\n")
                run_command(fitted + ["--skip-simulation"], env=env, log_path=log_path)
            else:
                run_command(cmd, env=env, log_path=log_path)
            return sample_name
        except subprocess.CalledProcessError as exc:
            last_error = exc
            if attempt < max_attempts:
                continue

    raise RuntimeError(
        f"{sample_name} failed after {max_attempts} attempt(s). "
        f"See log: {log_path}"
    ) from last_error


def run_preprocess(args: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        str(PREPROCESS),
        "--input-root",
        str(args.raw_root),
        "--output-root",
        str(args.processed_root),
        "--json-output",
        str(args.json_output),
        "--num-points",
        str(args.num_points),
        "--sphere-subdivisions",
        str(args.sphere_subdivisions),
        "--workers",
        str(args.preprocess_workers if args.preprocess_workers is not None else args.workers),
        "--include-parts",
    ]
    if args.include_static_parts:
        cmd.append("--include-static-parts")
        cmd.extend(["--floor-size", str(args.floor_size)])
    if args.sequence_normalize_surfaces:
        cmd.append("--sequence-normalize-surfaces")
    if args.write_masks:
        cmd.extend(["--copy-masks", "--require-masks"])
    if args.overwrite:
        cmd.append("--overwrite")
    run_command(cmd)


def run_quality_cleaner(args: argparse.Namespace) -> None:
    if not args.clean_border_frames:
        return
    prefixes = args.clean_object_prefix or ["ball_", "rigid_", "cylinder_"]
    report = args.clean_report
    if report is None:
        report = args.json_output.with_name(f"{args.json_output.stem}_clean_report.json")

    cmd = [
        sys.executable,
        str(CLEAN_BORDER_FRAMES),
        "--manifest",
        str(args.json_output),
        "--apply",
        "--min-frames",
        str(args.clean_min_frames),
        "--workers",
        str(args.clean_workers if args.clean_workers is not None else args.preprocess_workers or args.workers),
        "--backup-dir",
        str(args.clean_backup_dir),
        "--report",
        str(report),
    ]
    for prefix in prefixes:
        cmd.extend(["--object-prefix", prefix])
    run_command(cmd)


def main() -> None:
    args = parse_args()
    args.raw_root = args.raw_root.expanduser().resolve()
    args.processed_root = args.processed_root.expanduser().resolve()
    args.json_output = args.json_output.expanduser().resolve()
    args.clean_backup_dir = args.clean_backup_dir.expanduser().resolve()
    if args.clean_report is not None:
        args.clean_report = args.clean_report.expanduser().resolve()

    if args.overwrite:
        if args.raw_root.exists():
            shutil.rmtree(args.raw_root)
        if args.processed_root.exists():
            shutil.rmtree(args.processed_root)

    args.raw_root.mkdir(parents=True, exist_ok=True)
    args.processed_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = []
    if args.gpu_ids:
        gpu_ids = [gpu.strip() for gpu in args.gpu_ids.split(",") if gpu.strip()]

    sample_numbers = ([int(value) - args.start_index for value in args.sample_indices.split(",")]
                      if args.sample_indices else list(range(args.num_samples)))
    if len(sample_numbers) != len(set(sample_numbers)) or not sample_numbers:
        raise ValueError("--sample-indices must contain distinct integers")
    worker_count = min(max(1, int(args.workers)), len(sample_numbers))
    if worker_count == 1:
        for sample_number in tqdm(sample_numbers, desc="Generating physics samples"):
            run_sample(args, sample_number, gpu_ids)
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(run_sample, args, sample_number, gpu_ids)
                for sample_number in sample_numbers
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating physics samples"):
                future.result()

    run_preprocess(args)
    run_quality_cleaner(args)

    if not args.keep_raw:
        shutil.rmtree(args.raw_root)

    print(f"Processed dataset: {args.processed_root}")
    print(f"Dataset JSON: {args.json_output}")


if __name__ == "__main__":
    main()
