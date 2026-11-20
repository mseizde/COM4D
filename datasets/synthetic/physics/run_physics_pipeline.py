#!/usr/bin/env python3

"""Run synthetic physics generation and Blender rendering in one command.

Example:
  micromamba run -n com4d python datasets/synthetic/physics/run_physics_pipeline.py \
    --output-dir outputs/physics/seed_0001 \
    --num-frames 96 \
    --seed 1 \
    --position-jitter 0.08 \
    --height-jitter 0.15 \
    --velocity-jitter 0.25 \
    --mass-jitter 0.2 \
    --random-view \
    --view-seed 1 \
    --resolution 512 \
    --samples 32 \
    --device CPU
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "physics"
DEFAULT_BLEND_FILE = SCRIPT_DIR / "physics_scene.blend" 
GENERATOR = SCRIPT_DIR / "generate_physics_metadata.py"
SCENARIO_GENERATOR = SCRIPT_DIR / "simulate_physics_scenario.py"
RENDERER = SCRIPT_DIR / "render_physics_outputs.py"


SCENARIO_CAMERA_DEFAULTS = {
    "two_ball_collision": {"target": [0.0, 0.0, 0.32], "distance": 3.0, "height": 0.85, "azimuth": 0.0, "focal_length": 38.0},
    "ball_drop": {"target": [0.15, 0.0, 0.75], "distance": 3.2, "height": 0.9, "azimuth": 8.0, "focal_length": 35.0},
    "rolling_occluder": {"target": [0.0, -0.35, 0.45], "distance": 3.5, "height": 0.8, "azimuth": 0.0, "focal_length": 38.0},
    "ball_bounce_static_cube": {"target": [0.05, -0.30, 0.48], "distance": 3.5, "height": 0.85, "azimuth": 0.0, "focal_length": 40.0},
    "sphere_hits_cuboid_occluded": {"target": [0.00, -0.30, 0.42], "distance": 3.4, "height": 0.75, "azimuth": 0.0, "focal_length": 40.0},
    "cuboid_tip_occluded": {"target": [0.0, -0.30, 0.58], "distance": 3.3, "height": 0.85, "azimuth": 0.0, "focal_length": 40.0},
    "cuboid_fall_occluded": {"target": [0.0, -0.30, 0.75], "distance": 3.5, "height": 1.00, "azimuth": 0.0, "focal_length": 40.0},
    "wall_impact": {"target": [0.45, 0.0, 0.45], "distance": 3.5, "height": 0.9, "azimuth": -10.0, "focal_length": 38.0},
    "cuboid_drop": {"target": [0.0, 0.0, 0.75], "distance": 3.3, "height": 1.05, "azimuth": 12.0, "focal_length": 36.0},
    "cuboid_tip": {"target": [0.0, 0.0, 0.55], "distance": 3.0, "height": 0.85, "azimuth": 15.0, "focal_length": 38.0},
    "cube_slide": {"target": [0.0, 0.0, 0.30], "distance": 3.0, "height": 0.65, "azimuth": 0.0, "focal_length": 38.0},
    "table_edge_fall": {"target": [0.35, 0.0, 0.65], "distance": 3.4, "height": 0.95, "azimuth": 20.0, "focal_length": 38.0},
    "stacked_cuboids": {"target": [0.0, 0.0, 0.45], "distance": 3.0, "height": 0.85, "azimuth": 25.0, "focal_length": 40.0},
    "rigid_push": {"target": [-0.15, 0.0, 0.32], "distance": 3.2, "height": 0.70, "azimuth": 0.0, "focal_length": 38.0},
    "cylinder_ramp": {"target": [-0.20, 0.0, 0.45], "distance": 3.3, "height": 0.85, "azimuth": 20.0, "focal_length": 38.0},
}


def add_vec3_arg(parser: argparse.ArgumentParser, name: str) -> None:
    parser.add_argument(name, type=float, nargs=3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--blender-bin", default="blender")
    parser.add_argument("--blend-file", type=Path, default=DEFAULT_BLEND_FILE)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--skip-simulation", action="store_true", help="Render existing physics_metadata.json without rerunning PyBullet.")
    parser.add_argument(
        "--render-timeout",
        type=float,
        default=0.0,
        help="Maximum seconds to allow the Blender render subprocess to run. Use 0 to disable.",
    )
    parser.add_argument(
        "--scenario",
        choices=("two_ball_collision", "ball_drop", "rolling_occluder", "ball_bounce_static_cube", "sphere_hits_cuboid_occluded", "cuboid_tip_occluded", "cuboid_fall_occluded", "wall_impact", "cuboid_drop", "cuboid_tip", "cube_slide", "table_edge_fall", "stacked_cuboids", "rigid_push", "cylinder_ramp"),
        default="two_ball_collision",
        help="Physics test to generate.",
    )
    parser.add_argument("--scenario-config", type=Path, help="JSON fields that override simulator scenario defaults.")

    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--frame-limit", type=int, help="Render only the first N frames after generating full physics metadata.")
    parser.add_argument("--ball-radius", type=float, default=0.25)
    parser.add_argument("--ball-0-radius", type=float)
    parser.add_argument("--ball-1-radius", type=float)
    parser.add_argument("--ball-mass", type=float, default=1.0)
    parser.add_argument("--ball-0-mass", type=float)
    parser.add_argument("--ball-1-mass", type=float)
    parser.add_argument("--gravity", type=float, nargs=3, default=[0.0, 0.0, -9.81])
    parser.add_argument("--ball-0-xy", type=float, nargs=2, default=[-1.0, 0.0])
    parser.add_argument("--ball-1-xy", type=float, nargs=2, default=[1.0, 0.0])
    parser.add_argument("--ball-0-height", type=float, default=0.0)
    parser.add_argument("--ball-1-height", type=float, default=0.0)
    add_vec3_arg(parser, "--ball-0-position")
    add_vec3_arg(parser, "--ball-1-position")
    parser.add_argument("--ball-0-velocity", type=float, nargs=3, default=[2.0, 0.0, 0.0])
    parser.add_argument("--ball-1-velocity", type=float, nargs=3, default=[-2.0, 0.0, 0.0])
    parser.add_argument("--ball-0-angular-velocity", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--ball-1-angular-velocity", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--restitution", type=float, default=0.9)
    parser.add_argument("--lateral-friction", type=float, default=0.2)
    parser.add_argument("--rolling-friction", type=float, default=0.01)
    parser.add_argument("--spinning-friction", type=float, default=0.01)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--position-jitter", type=float, default=0.0)
    parser.add_argument("--height-jitter", type=float, default=0.0)
    parser.add_argument("--velocity-jitter", type=float, default=0.0)
    parser.add_argument("--mass-jitter", type=float, default=0.0)
    parser.add_argument("--drop-height", type=float)
    add_vec3_arg(parser, "--rigid-size")
    parser.add_argument("--rigid-mass", type=float)
    add_vec3_arg(parser, "--rigid-position")
    parser.add_argument("--rigid-quaternion", type=float, nargs=4)
    add_vec3_arg(parser, "--rigid-velocity")
    add_vec3_arg(parser, "--rigid-angular-velocity")
    add_vec3_arg(parser, "--wall-position")
    add_vec3_arg(parser, "--wall-half-extents")
    add_vec3_arg(parser, "--occluder-position")
    add_vec3_arg(parser, "--occluder-half-extents")

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", choices=("AUTO", "CPU", "GPU"), default="AUTO")
    parser.add_argument(
        "--blender-threads",
        type=int,
        default=0,
        help="Threads passed to Blender with --threads. Use 0 to keep Blender's default.",
    )
    parser.add_argument("--engine", choices=("CYCLES", "BLENDER_EEVEE"), default="CYCLES")
    parser.add_argument("--view-seed", type=int)
    add_vec3_arg(parser, "--camera-location")
    parser.add_argument("--camera-target", type=float, nargs=3)
    parser.add_argument("--camera-distance", type=float)
    parser.add_argument("--camera-height", type=float)
    parser.add_argument("--camera-azimuth", type=float)
    parser.add_argument("--camera-elevation-jitter", type=float, default=0.0)
    parser.add_argument("--camera-focal-length", type=float)
    parser.add_argument("--random-view", action="store_true")
    parser.add_argument(
        "--ball-0-look",
        choices=("basketball", "black", "blue", "football", "green", "orange", "red", "white"),
        default="red",
    )
    parser.add_argument(
        "--ball-1-look",
        choices=("basketball", "black", "blue", "football", "green", "orange", "red", "white"),
        default="blue",
    )
    parser.add_argument("--ball-0-color", type=float, nargs=4)
    parser.add_argument("--ball-1-color", type=float, nargs=4)
    parser.add_argument(
        "--rigid-look",
        choices=("basketball", "black", "blue", "football", "green", "orange", "red", "white"),
        default="green",
    )
    parser.add_argument("--rigid-color", type=float, nargs=4)
    parser.add_argument(
        "--floor-look",
        choices=("blue_gray", "dark_gray", "gray", "green_gray", "light_gray"),
        default="gray",
    )
    parser.add_argument("--floor-color", type=float, nargs=4)
    parser.add_argument("--vary-static-colors", action="store_true")
    parser.add_argument("--diverse-colors", action="store_true")
    parser.add_argument("--world-color", type=float, nargs=3)
    parser.add_argument("--material-roughness", type=float, default=0.45)
    parser.add_argument("--light-seed", type=int)
    add_vec3_arg(parser, "--light-location")
    parser.add_argument("--light-energy", type=float, default=420.0)
    parser.add_argument("--light-size", type=float, default=5.5)
    parser.add_argument("--random-light", action="store_true")
    parser.add_argument("--light-distance", type=float, default=3.0)
    parser.add_argument("--light-height", type=float, default=3.3)
    parser.add_argument("--light-energy-jitter", type=float, default=0.0)
    parser.add_argument("--light-size-jitter", type=float, default=0.0)
    parser.add_argument("--skip-masks", action="store_true")
    parser.add_argument("--write-amodal-masks", action="store_true")
    parser.add_argument(
        "--no-clean-masks",
        action="store_true",
        help="Do not binarize rendered object masks after rendering.",
    )
    parser.add_argument("--save-depth", action="store_true")
    parser.add_argument("--save-normals", action="store_true")
    parser.add_argument("--skip-transforms", action="store_true")
    parser.add_argument("--skip-canonical-meshes", action="store_true")
    parser.add_argument("--skip-camera-metadata", action="store_true")
    parser.add_argument("--max-dynamic-abs-xy", type=float, default=0.0)
    parser.add_argument("--max-dynamic-z", type=float, default=0.0)
    return parser.parse_args()


def append_optional(cmd: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        text = cli_float(value) if isinstance(value, float) else str(value)
        cmd.extend([flag, text])


def cli_float(value: float) -> str:
    text = f"{float(value):.17f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def append_vec(cmd: list[str], flag: str, values: list[float] | None) -> None:
    if values is not None:
        cmd.append(flag)
        cmd.extend(cli_float(value) for value in values)


def run(cmd: list[str], timeout: float | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, timeout=timeout)


def clean_rendered_masks(output_dir: Path) -> None:
    from PIL import Image

    mask_root = output_dir / "masks"
    if not mask_root.is_dir():
        return
    total = 0
    changed = 0
    unreadable = 0
    for path in sorted(mask_root.glob("*/*.png")):
        try:
            with Image.open(path) as source:
                image = source.convert("L")
                image.load()
        except (OSError, ValueError) as exc:
            # Interrupted Blender renders can leave a truncated PNG behind.
            # Ignore that partial artifact; the resumed full render overwrites it.
            unreadable += 1
            print(f"Ignoring unreadable partial mask {path}: {exc}", flush=True)
            total += 1
            continue
        cleaned = image.point(lambda value: 255 if value == 255 else 0, mode="L")
        if image.tobytes() != cleaned.tobytes():
            cleaned.save(path)
            changed += 1
        total += 1
    print(
        f"Cleaned rendered masks: changed {changed}/{total} files under {mask_root}; "
        f"ignored {unreadable} unreadable partial file(s)",
        flush=True,
    )


def apply_scenario_camera_defaults(args: argparse.Namespace) -> None:
    defaults = SCENARIO_CAMERA_DEFAULTS[args.scenario]
    if args.camera_target is None:
        args.camera_target = list(defaults["target"])
    if args.camera_distance is None:
        args.camera_distance = float(defaults["distance"])
    if args.camera_height is None:
        args.camera_height = float(defaults["height"])
    if args.camera_azimuth is None and args.random_view:
        args.camera_azimuth = float(defaults["azimuth"])
    if args.camera_focal_length is None:
        args.camera_focal_length = float(defaults["focal_length"])


def build_generator_cmd(args: argparse.Namespace) -> list[str]:
    if args.scenario != "two_ball_collision":
        cmd = [
            sys.executable,
            str(SCENARIO_GENERATOR),
            "--scenario",
            args.scenario,
            "--out",
            str(args.output_dir),
            "--fps",
            str(args.fps),
            "--num-frames",
            str(args.num_frames),
        ]
        append_optional(cmd, "--seed", args.seed)
        append_optional(cmd, "--scenario-config", args.scenario_config)
        append_optional(cmd, "--ball-radius", args.ball_0_radius if args.ball_0_radius is not None else args.ball_radius)
        append_optional(cmd, "--ball-mass", args.ball_0_mass if args.ball_0_mass is not None else args.ball_mass)
        append_optional(cmd, "--restitution", args.restitution)
        append_optional(cmd, "--friction", args.lateral_friction)
        append_optional(cmd, "--drop-height", args.drop_height)
        append_vec(cmd, "--rigid-size", args.rigid_size)
        append_optional(cmd, "--rigid-mass", args.rigid_mass)
        append_vec(cmd, "--rigid-position", args.rigid_position)
        append_vec(cmd, "--rigid-quaternion", args.rigid_quaternion)
        append_vec(cmd, "--rigid-velocity", args.rigid_velocity)
        append_vec(cmd, "--rigid-angular-velocity", args.rigid_angular_velocity)
        append_vec(cmd, "--ball-0-xy", args.ball_0_xy)
        append_vec(cmd, "--ball-0-position", args.ball_0_position)
        append_optional(cmd, "--ball-0-height", args.ball_0_height)
        append_vec(cmd, "--ball-0-velocity", args.ball_0_velocity)
        append_vec(cmd, "--ball-1-xy", args.ball_1_xy)
        append_vec(cmd, "--ball-1-position", args.ball_1_position)
        append_optional(cmd, "--ball-1-height", args.ball_1_height)
        append_vec(cmd, "--ball-1-velocity", args.ball_1_velocity)
        append_vec(cmd, "--wall-position", args.wall_position)
        append_vec(cmd, "--wall-half-extents", args.wall_half_extents)
        append_vec(cmd, "--occluder-position", args.occluder_position)
        append_vec(cmd, "--occluder-half-extents", args.occluder_half_extents)
        append_optional(cmd, "--max-dynamic-abs-xy", args.max_dynamic_abs_xy if args.max_dynamic_abs_xy > 0 else None)
        append_optional(cmd, "--max-dynamic-z", args.max_dynamic_z if args.max_dynamic_z > 0 else None)
        return cmd

    cmd = [
        sys.executable,
        str(GENERATOR),
        "--output-dir",
        str(args.output_dir),
        "--fps",
        str(args.fps),
        "--num-frames",
        str(args.num_frames),
        "--ball-radius",
        str(args.ball_radius),
        "--ball-mass",
        str(args.ball_mass),
        "--gravity",
        *(str(value) for value in args.gravity),
        "--ball-0-xy",
        *(str(value) for value in args.ball_0_xy),
        "--ball-1-xy",
        *(str(value) for value in args.ball_1_xy),
        "--ball-0-height",
        str(args.ball_0_height),
        "--ball-1-height",
        str(args.ball_1_height),
        "--ball-0-velocity",
        *(str(value) for value in args.ball_0_velocity),
        "--ball-1-velocity",
        *(str(value) for value in args.ball_1_velocity),
        "--ball-0-angular-velocity",
        *(str(value) for value in args.ball_0_angular_velocity),
        "--ball-1-angular-velocity",
        *(str(value) for value in args.ball_1_angular_velocity),
        "--restitution",
        str(args.restitution),
        "--lateral-friction",
        str(args.lateral_friction),
        "--rolling-friction",
        str(args.rolling_friction),
        "--spinning-friction",
        str(args.spinning_friction),
        "--position-jitter",
        str(args.position_jitter),
        "--height-jitter",
        str(args.height_jitter),
        "--velocity-jitter",
        str(args.velocity_jitter),
        "--mass-jitter",
        str(args.mass_jitter),
    ]
    append_optional(cmd, "--ball-0-mass", args.ball_0_mass)
    append_optional(cmd, "--ball-1-mass", args.ball_1_mass)
    append_optional(cmd, "--ball-0-radius", args.ball_0_radius)
    append_optional(cmd, "--ball-1-radius", args.ball_1_radius)
    append_optional(cmd, "--seed", args.seed)
    append_optional(cmd, "--max-dynamic-abs-xy", args.max_dynamic_abs_xy if args.max_dynamic_abs_xy > 0 else None)
    append_optional(cmd, "--max-dynamic-z", args.max_dynamic_z if args.max_dynamic_z > 0 else None)
    append_vec(cmd, "--ball-0-position", args.ball_0_position)
    append_vec(cmd, "--ball-1-position", args.ball_1_position)
    return cmd


def build_renderer_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        args.blender_bin,
        "--background",
        str(args.blend_file),
        "--python",
        str(RENDERER),
        "--",
        "--base-dir",
        str(args.output_dir),
        "--blend-file",
        str(args.blend_file),
        "--resolution",
        str(args.resolution),
        "--samples",
        str(args.samples),
        "--device",
        args.device,
        "--engine",
        args.engine,
        "--camera-target",
        *(cli_float(value) for value in args.camera_target),
        "--camera-distance",
        cli_float(args.camera_distance),
        "--camera-height",
        cli_float(args.camera_height),
        "--camera-elevation-jitter",
        cli_float(args.camera_elevation_jitter),
        "--camera-focal-length",
        cli_float(args.camera_focal_length),
        "--ball-0-look",
        args.ball_0_look,
        "--ball-1-look",
        args.ball_1_look,
        "--rigid-look",
        args.rigid_look,
        "--floor-look",
        args.floor_look,
        "--material-roughness",
        cli_float(args.material_roughness),
        "--light-energy",
        cli_float(args.light_energy),
        "--light-size",
        cli_float(args.light_size),
        "--light-distance",
        cli_float(args.light_distance),
        "--light-height",
        cli_float(args.light_height),
        "--light-energy-jitter",
        cli_float(args.light_energy_jitter),
        "--light-size-jitter",
        cli_float(args.light_size_jitter),
    ]
    if args.blender_threads > 0:
        cmd[1:1] = ["--threads", str(args.blender_threads)]
    append_optional(cmd, "--view-seed", args.view_seed)
    append_optional(cmd, "--camera-azimuth", args.camera_azimuth)
    append_optional(cmd, "--light-seed", args.light_seed)
    append_vec(cmd, "--camera-location", args.camera_location)
    append_vec(cmd, "--light-location", args.light_location)
    append_vec(cmd, "--ball-0-color", args.ball_0_color)
    append_vec(cmd, "--ball-1-color", args.ball_1_color)
    append_vec(cmd, "--rigid-color", args.rigid_color)
    append_vec(cmd, "--floor-color", args.floor_color)
    append_vec(cmd, "--world-color", args.world_color)
    if args.vary_static_colors:
        cmd.append("--vary-static-colors")
    if args.diverse_colors:
        cmd.append("--diverse-colors")
    if args.random_view:
        cmd.append("--random-view")
    if args.random_light:
        cmd.append("--random-light")
    if args.skip_masks:
        cmd.append("--skip-masks")
    if args.write_amodal_masks:
        cmd.append("--write-amodal-masks")
        cmd.extend(["--mask-mode", "material"])
    if args.save_depth:
        cmd.append("--save-depth")
    if args.save_normals:
        cmd.append("--save-normals")
    if args.skip_transforms:
        cmd.append("--skip-transforms")
    append_optional(cmd, "--frame-limit", args.frame_limit)
    if args.skip_canonical_meshes:
        cmd.append("--skip-canonical-meshes")
    if args.skip_camera_metadata:
        cmd.append("--skip-camera-metadata")
    return cmd


def main() -> None:
    args = parse_args()
    apply_scenario_camera_defaults(args)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.blend_file = args.blend_file.expanduser().resolve()

    if not args.skip_simulation:
        run(build_generator_cmd(args))
    elif not (args.output_dir / "physics_metadata.json").is_file():
        raise FileNotFoundError(args.output_dir / "physics_metadata.json")
    if not args.skip_render:
        run(build_renderer_cmd(args), timeout=args.render_timeout if args.render_timeout > 0 else None)
        if not args.skip_masks and not args.no_clean_masks:
            clean_rendered_masks(args.output_dir)


if __name__ == "__main__":
    main()
