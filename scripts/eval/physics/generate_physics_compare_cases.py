#!/usr/bin/env python3

"""Generate varied synthetic physics comparison cases and prepare COM4D inference inputs."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT.parent
PHYSICS_DIR = REPO_ROOT / "datasets" / "synthetic" / "physics"
RUN_ONE = REPO_ROOT / "datasets" / "synthetic" / "physics" / "run_physics_pipeline.py"
PREPARE_INPUT = REPO_ROOT / "scripts" / "eval" / "prepare_physics_inference_input.py"
DEFAULT_ROOT = Path("/mnt/mocap_b/work/com4d/datasets/synthetic/physics_compare")
DEFAULT_BLENDER = PROJECT_ROOT / "tools" / "blender-3.6.5-linux-x64" / "blender"


BASE_SCENARIOS = {"two_ball_collision", "ball_drop", "rolling_occluder", "wall_impact"}
EXTENDED_SCENARIOS = {
    "cuboid_fall_occluded",
    "cuboid_tip_occluded",
    "sphere_hits_cuboid_occluded",
    "ball_bounce_static_cube",
    "cuboid_drop",
    "cuboid_tip",
    "cube_slide",
    "table_edge_fall",
    "stacked_cuboids",
    "rigid_push",
    "cylinder_ramp",
}
ALL_SCENARIOS = BASE_SCENARIOS | EXTENDED_SCENARIOS


SCENARIO_SAMPLING_DEFAULTS = {
    "two_ball_collision": {
        "radius_range": [0.18, 0.38],
        "mass_range": [0.6, 1.8],
        "height_range": [0.0, 0.12],
        "x_extent_range": [0.65, 0.95],
        "y_offset_range": [-0.18, 0.18],
        "speed_range": [1.6, 2.8],
        "lateral_speed_range": [-0.35, 0.35],
        "vertical_speed_range": [0.0, 0.35],
        "restitution_range": [0.65, 0.98],
        "friction_range": [0.05, 0.45],
        "camera_target": [0.0, 0.0, 0.35],
        "camera_focal_length": 35.0,
        "camera_distance_range": [3.4, 5.4],
        "camera_height_range": [0.8, 4.8],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "ball_drop": {
        "radius_range": [0.20, 0.32],
        "mass_range": [0.7, 1.6],
        "height_range": [0.0, 0.08],
        "drop_height_range": [1.25, 1.85],
        "x_extent_range": [0.0, 0.45],
        "y_offset_range": [-0.10, 0.10],
        "speed_range": [0.25, 1.6],
        "lateral_speed_range": [-0.08, 0.08],
        "vertical_speed_range": [-0.03, 0.08],
        "restitution_range": [0.65, 0.95],
        "friction_range": [0.03, 0.22],
        "camera_target": [0.0, 0.0, 0.8],
        "camera_focal_length": 28.0,
        "camera_distance_range": [3.8, 5.8],
        "camera_height_range": [0.8, 5.0],
        "camera_azimuth_range": [0.0, 360.0],
    },
    "rolling_occluder": {
        "radius_range": [0.20, 0.32],
        "mass_range": [0.7, 1.6],
        "height_range": [0.0, 0.05],
        "x_extent_range": [2.2, 2.8],
        "y_offset_range": [-0.10, 0.10],
        "speed_range": [3.7, 4.8],
        "lateral_speed_range": [-0.18, 0.18],
        "vertical_speed_range": [0.0, 0.08],
        "restitution_range": [0.25, 0.65],
        "friction_range": [0.35, 0.85],
        "occluder_y_range": [-1.35, -1.05],
        "occluder_size_range": [0.40, 0.58],
        "camera_target": [0.0, -0.4, 0.5],
        "camera_focal_length": 35.0,
        "camera_distance_range": [4.0, 6.2],
        "camera_height_range": [0.25, 4.4],
        "camera_azimuth_range": [-25.0, 25.0],
    },
    "wall_impact": {
        "radius_range": [0.20, 0.32],
        "mass_range": [0.7, 1.6],
        "height_range": [0.0, 0.06],
        "x_extent_range": [0.8, 1.6],
        "y_offset_range": [-0.18, 0.18],
        "speed_range": [2.6, 5.0],
        "lateral_speed_range": [-0.65, 0.65],
        "vertical_speed_range": [0.0, 0.08],
        "restitution_range": [0.55, 0.95],
        "friction_range": [0.03, 0.25],
        "wall_distance_range": [1.2, 2.8],
        "camera_target": [0.8, 0.0, 0.5],
        "camera_focal_length": 30.0,
        "camera_distance_range": [4.0, 7.0],
        "camera_height_range": [0.8, 5.2],
        "camera_azimuth_range": [-180.0, 0.0],
    },
}



GENERIC_SAMPLING_DEFAULTS = {
    "drop_height_range": [1.25, 1.85],
    "wall_distance_range": [2.1, 2.9],
    "occluder_y_range": [-1.35, -1.05],
    "occluder_size_range": [0.40, 0.58],
}


def parse_range(raw: list[float], name: str) -> tuple[float, float]:
    if len(raw) != 2:
        raise ValueError(f"{name} must have exactly two values")
    low, high = float(raw[0]), float(raw[1])
    return (low, high) if low <= high else (high, low)


def sample_range(rng: random.Random, bounds: tuple[float, float]) -> float:
    return rng.uniform(bounds[0], bounds[1])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--num-samples", type=int, default=9)
    ap.add_argument("--name-template", default="physics_eval_{index:03d}")
    ap.add_argument("--seed", type=int, default=124)
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument(
        "--scenarios",
        default="two_ball_collision",
        help=(
            "Comma-separated physics tests to cycle through, including "
            "two_ball_collision,ball_drop,rolling_occluder,wall_impact,"
            "cuboid_drop,cuboid_tip,cube_slide,table_edge_fall,stacked_cuboids,"
            "rigid_push,cylinder_ramp,ball_bounce_static_cube,sphere_hits_cuboid_occluded,cuboid_tip_occluded,cuboid_fall_occluded."
        ),
    )
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--blender-bin", type=Path, default=DEFAULT_BLENDER)
    ap.add_argument("--device", choices=("AUTO", "CPU", "GPU"), default="CPU")
    ap.add_argument("--blender-threads", type=int, default=1)
    ap.add_argument("--resolution", type=int, default=518)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument(
        "--render-timeout",
        type=float,
        default=0.0,
        help="Maximum seconds to allow each Blender render subprocess to run. Use 0 to disable.",
    )
    ap.add_argument("--input-mode", choices=("symlink", "copy"), default="copy")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="Skip cases with raw metadata, rendered frames, and prepared masks.")
    ap.add_argument("--retries", type=int, default=0, help="Retry failed case generation with a resampled seed/index.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-save-depth", action="store_true")
    ap.add_argument("--no-save-normals", action="store_true")
    ap.add_argument("--no-save-camera-metadata", action="store_true", help="Do not persist camera metadata in generated physics_metadata.json files.")

    ap.add_argument("--radius-range", type=float, nargs=2, default=None)
    ap.add_argument("--sphere-hit-initial-gap", type=float, default=None)
    ap.add_argument("--mass-range", type=float, nargs=2, default=None)
    ap.add_argument("--height-range", type=float, nargs=2, default=None)
    ap.add_argument("--drop-height-range", type=float, nargs=2, default=None)
    ap.add_argument("--wall-distance-range", type=float, nargs=2, default=None)
    ap.add_argument("--occluder-y-range", type=float, nargs=2, default=None)
    ap.add_argument("--occluder-size-range", type=float, nargs=2, default=None)
    ap.add_argument("--x-extent-range", type=float, nargs=2, default=None)
    ap.add_argument("--y-offset-range", type=float, nargs=2, default=None)
    ap.add_argument("--speed-range", type=float, nargs=2, default=None)
    ap.add_argument("--lateral-speed-range", type=float, nargs=2, default=None)
    ap.add_argument("--vertical-speed-range", type=float, nargs=2, default=None)
    ap.add_argument("--angular-speed-range", type=float, nargs=2, default=[-6.0, 6.0])
    ap.add_argument("--restitution-range", type=float, nargs=2, default=None)
    ap.add_argument("--friction-range", type=float, nargs=2, default=None)
    ap.add_argument("--rigid-size-x-range", type=float, nargs=2, default=None)
    ap.add_argument("--rigid-size-y-range", type=float, nargs=2, default=None)
    ap.add_argument("--rigid-size-z-range", type=float, nargs=2, default=None)
    ap.add_argument("--tilt-range", type=float, nargs=2, default=None)
    ap.add_argument("--stable-tip-tilt-range", type=float, nargs=2, default=None)
    ap.add_argument("--stable-tip-angular-speed-range", type=float, nargs=2, default=None)
    ap.add_argument("--looks", default="red,blue,green,orange,white,black,basketball,football")
    ap.add_argument("--floor-looks", default="gray,light_gray,blue_gray")
    ap.add_argument("--camera-distance-range", type=float, nargs=2, default=None)
    ap.add_argument("--camera-height-range", type=float, nargs=2, default=None)
    ap.add_argument("--camera-azimuth-range", type=float, nargs=2, default=None)
    ap.add_argument("--light-energy-range", type=float, nargs=2, default=[350.0, 750.0])
    ap.add_argument("--light-size-range", type=float, nargs=2, default=[2.0, 6.0])
    ap.add_argument("--light-distance-range", type=float, nargs=2, default=[3.0, 5.5])
    ap.add_argument("--light-height-range", type=float, nargs=2, default=[3.0, 6.0])
    return ap.parse_args()


def scenario_list(raw: str) -> list[str]:
    scenarios = [item.strip() for item in raw.split(",") if item.strip()]
    invalid = [item for item in scenarios if item not in ALL_SCENARIOS]
    if invalid:
        raise ValueError(f"Unknown scenario(s): {invalid}. Valid scenarios: {sorted(ALL_SCENARIOS)}")
    return scenarios or ["two_ball_collision"]


def extend_vec(cmd: list[str], flag: str, values: list[float]) -> None:
    cmd.append(flag)
    cmd.extend(cli_float(value) for value in values)


def cli_float(value: float) -> str:
    text = f"{float(value):.17f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def scenario_default_range(scenario: str, key: str) -> list[float]:
    defaults = SCENARIO_SAMPLING_DEFAULTS.get(scenario, SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"])
    value = defaults.get(key, SCENARIO_SAMPLING_DEFAULTS["two_ball_collision"].get(key, GENERIC_SAMPLING_DEFAULTS.get(key)))
    if value is None:
        raise KeyError(f"No default range for {scenario}.{key}")
    return list(value)


def range_arg(args: argparse.Namespace, scenario: str, attr: str) -> list[float]:
    value = getattr(args, attr)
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


def extended_sample_params(args: argparse.Namespace, sample_index: int, scenario: str) -> dict[str, object]:
    sys.path.insert(0, str(PHYSICS_DIR))
    import generate_physics_dataset as sampler  # type: ignore

    return sampler.sample_params(args, sample_index, scenario)


def sample_params(args: argparse.Namespace, sample_index: int, scenario: str) -> dict[str, object]:
    if scenario in EXTENDED_SCENARIOS:
        return extended_sample_params(args, sample_index, scenario)

    rng = random.Random(args.seed + sample_index)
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
    angular_speed_range = parse_range(args.angular_speed_range, "--angular-speed-range")
    restitution_range = parse_range(range_arg(args, scenario, "restitution_range"), "--restitution-range")
    friction_range = parse_range(range_arg(args, scenario, "friction_range"), "--friction-range")
    camera_distance_range = parse_range(range_arg(args, scenario, "camera_distance_range"), "--camera-distance-range")
    camera_height_range = parse_range(range_arg(args, scenario, "camera_height_range"), "--camera-height-range")
    camera_azimuth_range = parse_range(range_arg(args, scenario, "camera_azimuth_range"), "--camera-azimuth-range")
    light_energy_range = parse_range(args.light_energy_range, "--light-energy-range")
    light_size_range = parse_range(args.light_size_range, "--light-size-range")
    light_distance_range = parse_range(args.light_distance_range, "--light-distance-range")
    light_height_range = parse_range(args.light_height_range, "--light-height-range")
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
    ball_0_radius = sample_range(rng, radius_range)
    ball_1_radius = sample_range(rng, radius_range)
    drop_height = sample_range(rng, drop_height_range)
    ball_0_height = sample_range(rng, height_range)

    ball_0_xy = [-x0, y0]
    ball_1_xy = [x1, y1]
    ball_0_velocity = [speed0, lateral0, vertical0]
    ball_1_velocity = [-speed1, lateral1, vertical1]
    if scenario == "rolling_occluder" and rng.random() < 0.5:
        ball_0_xy = [x0, y0]
        ball_1_xy = [-x1, y1]
        ball_0_velocity = [-speed0, lateral0, vertical0]
        ball_1_velocity = [speed1, lateral1, vertical1]

    # The scenario simulator uses ball_0_height as the actual offset above
    # the sphere's radius. Keep the falling ball at drop_height even when the
    # generic low-height range is supplied for other scenarios.
    if scenario == "ball_drop":
        ball_0_height = max(0.0, drop_height - ball_0_radius)

    return {
        "seed": args.seed + sample_index,
        "ball_0_radius": ball_0_radius,
        "ball_1_radius": ball_1_radius,
        "ball_0_mass": sample_range(rng, mass_range),
        "ball_1_mass": sample_range(rng, mass_range),
        "ball_0_xy": ball_0_xy,
        "ball_1_xy": ball_1_xy,
        "ball_0_height": ball_0_height,
        "ball_1_height": sample_range(rng, height_range),
        "drop_height": drop_height,
        "wall_distance": sample_range(rng, wall_distance_range),
        "occluder_y": sample_range(rng, occluder_y_range),
        "occluder_size": sample_range(rng, occluder_size_range),
        "ball_0_velocity": ball_0_velocity,
        "ball_1_velocity": ball_1_velocity,
        "ball_0_angular_velocity": [sample_range(rng, angular_speed_range) for _ in range(3)],
        "ball_1_angular_velocity": [sample_range(rng, angular_speed_range) for _ in range(3)],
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
        "ball_0_look": rng.choice(looks),
        "ball_1_look": rng.choice(looks),
        "floor_look": rng.choice(floor_looks),
    }


def run(cmd: list[str], *, dry_run: bool) -> None:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    if not dry_run:
        subprocess.run([str(part) for part in cmd], check=True)


def build_pipeline_cmd(args: argparse.Namespace, raw_dir: Path, params: dict[str, object], scenario: str) -> list[str]:
    cmd = [
        sys.executable,
        RUN_ONE,
        "--output-dir",
        raw_dir,
        "--blender-bin",
        args.blender_bin,
        "--scenario",
        scenario,
        "--num-frames",
        args.num_frames,
        "--fps",
        args.fps,
        "--seed",
        params["seed"],
        "--ball-0-radius",
        params["ball_0_radius"],
        "--ball-1-radius",
        params["ball_1_radius"],
        "--ball-0-mass",
        params["ball_0_mass"],
        "--ball-1-mass",
        params["ball_1_mass"],
        "--ball-0-height",
        params["ball_0_height"],
        "--ball-1-height",
        params["ball_1_height"],
        "--restitution",
        params["restitution"],
        "--lateral-friction",
        params["lateral_friction"],
        "--random-view",
        "--view-seed",
        params["seed"],
        "--camera-target",
        *(str(value) for value in params["camera_target"]),
        "--camera-distance",
        params["camera_distance"],
        "--camera-height",
        params["camera_height"],
        "--camera-azimuth",
        params["camera_azimuth"],
        "--camera-focal-length",
        params["camera_focal_length"],
        "--random-light",
        "--light-seed",
        params["seed"],
        "--light-energy",
        params["light_energy"],
        "--light-size",
        params["light_size"],
        "--light-distance",
        params["light_distance"],
        "--light-height",
        params["light_height"],
        "--ball-0-look",
        params["ball_0_look"],
        "--ball-1-look",
        params["ball_1_look"],
        "--rigid-look",
        params.get("rigid_look", params["ball_0_look"]),
        "--floor-look",
        params["floor_look"],
        "--resolution",
        args.resolution,
        "--samples",
        args.samples,
        "--render-timeout",
        cli_float(args.render_timeout),
        "--device",
        args.device,
        "--blender-threads",
        args.blender_threads,
        "--diverse-colors",
    ]
    if not args.no_save_depth:
        cmd.append("--save-depth")
    if not args.no_save_normals:
        cmd.append("--save-normals")
    if args.no_save_camera_metadata:
        cmd.append("--skip-camera-metadata")

    scenario_config = params.get("scenario_config")
    if scenario_config:
        config_path = raw_dir / "scenario_config_eval.json"
        if not args.dry_run:
            raw_dir.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(scenario_config, indent=2), encoding="utf-8")
        cmd.extend(["--scenario-config", str(config_path)])

    cmd.extend(["--drop-height", str(params["drop_height"])])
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
    if "rigid_size" in params:
        extend_vec(cmd, "--rigid-size", params["rigid_size"])  # type: ignore[arg-type]
    if "rigid_mass" in params:
        cmd.extend(["--rigid-mass", str(params["rigid_mass"])])
    if "rigid_position" in params:
        extend_vec(cmd, "--rigid-position", params["rigid_position"])  # type: ignore[arg-type]
    if "rigid_quaternion" in params:
        extend_vec(cmd, "--rigid-quaternion", params["rigid_quaternion"])  # type: ignore[arg-type]
    if "rigid_velocity" in params:
        extend_vec(cmd, "--rigid-velocity", params["rigid_velocity"])  # type: ignore[arg-type]
    if "rigid_angular_velocity" in params:
        extend_vec(cmd, "--rigid-angular-velocity", params["rigid_angular_velocity"])  # type: ignore[arg-type]
    return cmd


def raw_case_complete(raw_dir: Path, input_dir: Path) -> bool:
    return (
        (raw_dir / "physics_metadata.json").is_file()
        and any((raw_dir / "render_rgb").glob("frame_*.png"))
        and any(input_dir.glob("frames/frame_*.png"))
        and any(input_dir.glob("masks/frame_*_object_*.png"))
    )


def fit_camera_command(cmd: list[str], metadata_path: Path) -> list[str]:
    sys.path.insert(0, str(PHYSICS_DIR))
    from fit_physics_camera import fit_camera  # type: ignore

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    azimuth = float(cmd[cmd.index("--camera-azimuth") + 1])
    height = float(cmd[cmd.index("--camera-height") + 1])
    lens = float(cmd[cmd.index("--camera-focal-length") + 1])
    target, distance = fit_camera(metadata, azimuth, height, lens, margin=0.08)
    fitted = cmd.copy()
    idx = fitted.index("--camera-target") + 1
    fitted[idx:idx + 3] = [cli_float(value) for value in target]
    fitted[fitted.index("--camera-distance") + 1] = cli_float(distance)
    return fitted

def main() -> None:
    args = parse_args()
    root = args.dataset_root.expanduser().resolve()
    raw_root = root / "gt_raw"
    input_root = root / "inference_input"
    raw_root.mkdir(parents=True, exist_ok=True)
    input_root.mkdir(parents=True, exist_ok=True)

    for offset in range(args.num_samples):
        sample_index = args.start_index + offset
        scenarios = scenario_list(args.scenarios)
        scenario = scenarios[offset % len(scenarios)]
        sample_name = args.name_template.format(index=sample_index, scenario=scenario)
        raw_dir = raw_root / sample_name
        input_dir = input_root / sample_name
        if args.overwrite:
            for path in (raw_dir, input_dir):
                if path.exists() and not args.dry_run:
                    shutil.rmtree(path)
        if args.skip_existing and raw_case_complete(raw_dir, input_dir):
            print(f"Skipping existing case: {sample_name}", flush=True)
            continue
        max_attempts = max(1, int(args.retries) + 1)
        last_error: subprocess.CalledProcessError | None = None
        for attempt in range(1, max_attempts + 1):
            retry_sample_index = sample_index if attempt == 1 else sample_index + attempt * 1_000_000
            if attempt > 1:
                print(
                    f"Retrying {sample_name}: attempt {attempt}/{max_attempts}; "
                    f"resample_index={retry_sample_index}",
                    flush=True,
                )
                for path in (raw_dir, input_dir):
                    if path.exists() and not args.dry_run:
                        shutil.rmtree(path)
            params = sample_params(args, retry_sample_index, scenario)
            try:
                cmd = build_pipeline_cmd(args, raw_dir, params, scenario)
                if args.dry_run:
                    run(cmd, dry_run=True)
                else:
                    run(cmd + ["--skip-render"], dry_run=False)
                    fitted_cmd = fit_camera_command(cmd, raw_dir / "physics_metadata.json")
                    run(fitted_cmd + ["--skip-simulation"], dry_run=False)
                run(
                    [
                        sys.executable,
                        PREPARE_INPUT,
                        "--raw-dir",
                        raw_dir,
                        "--output-dir",
                        input_dir,
                        "--mode",
                        args.input_mode,
                        "--overwrite",
                    ],
                    dry_run=args.dry_run,
                )
                break
            except subprocess.CalledProcessError as exc:
                last_error = exc
                if attempt >= max_attempts:
                    raise


if __name__ == "__main__":
    main()
