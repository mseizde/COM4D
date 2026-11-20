#!/usr/bin/env python3

"""Render RGB frames, object masks, transforms, and GLB meshes in Blender.

Cluster/headless example with the included prepared scene:
  micromamba run -n com4d blender --background datasets/synthetic/physics/physics_scene.blend \
    --python datasets/synthetic/physics/render_physics_outputs.py -- \
    --base-dir outputs/physics \
    --device CPU

Cluster/headless example using the script's default scene lookup:
  micromamba run -n com4d blender --background \
    --python datasets/synthetic/physics/render_physics_outputs.py -- \
    --base-dir outputs/physics \
    --device CPU

When Blender is launched without an explicit .blend, this script opens
physics_scene.blend from this folder by default. If no prepared scene is
available, it can still create a simple fallback scene with ball_0 and ball_1.
"""

from __future__ import annotations

import argparse
import hashlib
import colorsys
import json
import math
import random
import sys
from pathlib import Path

import bpy
import mathutils


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BLEND_FILE = SCRIPT_DIR / "physics_scene.blend" 
DEFAULT_BASE_DIR = PROJECT_ROOT / "outputs" / "physics"
LOOK_COLORS = {
    "red": (1.0, 0.1, 0.1, 1.0),
    "blue": (0.1, 0.1, 1.0, 1.0),
    "green": (0.1, 0.75, 0.25, 1.0),
    "orange": (1.0, 0.45, 0.05, 1.0),
    "white": (0.95, 0.95, 0.9, 1.0),
    "black": (0.02, 0.02, 0.02, 1.0),
    "basketball": (0.95, 0.35, 0.08, 1.0),
    "football": (0.38, 0.16, 0.06, 1.0),
}
FLOOR_COLORS = {
    "gray": (0.75, 0.75, 0.75, 1.0),
    "dark_gray": (0.35, 0.35, 0.35, 1.0),
    "light_gray": (0.86, 0.86, 0.82, 1.0),
    "blue_gray": (0.48, 0.56, 0.62, 1.0),
    "green_gray": (0.48, 0.58, 0.48, 1.0),
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    script_args = argv[argv.index("--") + 1 :] if "--" in argv else []

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Directory containing physics_metadata.json and receiving render outputs.",
    )
    parser.add_argument(
        "--blend-file",
        type=Path,
        default=DEFAULT_BLEND_FILE,
        help="Prepared .blend to open when Blender was launched without one.",
    )
    parser.add_argument(
        "--no-open-default-blend",
        action="store_true",
        help="Do not auto-open physics_scene.blend when Blender was launched without a .blend.",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--frame-limit", type=int, default=None)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--view-seed",
        type=int,
        help="Seed for deterministic random camera viewpoint selection.",
    )
    parser.add_argument(
        "--camera-location",
        type=float,
        nargs=3,
        help="Override camera location as X Y Z.",
    )
    parser.add_argument(
        "--camera-target",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.35],
        help="Point the camera looks at when setting or randomizing the camera.",
    )
    parser.add_argument(
        "--camera-distance",
        type=float,
        default=5.0,
        help="Camera distance for randomized viewpoints.",
    )
    parser.add_argument(
        "--camera-height",
        type=float,
        default=2.0,
        help="Camera height for randomized viewpoints.",
    )
    parser.add_argument(
        "--camera-azimuth",
        type=float,
        help="Camera azimuth in degrees. If omitted with --random-view, sampled uniformly.",
    )
    parser.add_argument(
        "--camera-elevation-jitter",
        type=float,
        default=0.0,
        help="Uniform random jitter added to camera Z when --random-view is used.",
    )
    parser.add_argument("--camera-focal-length", type=float)
    parser.add_argument(
        "--random-view",
        action="store_true",
        help="Randomize camera azimuth around the interaction using --view-seed.",
    )
    parser.add_argument("--ball-0-look", choices=sorted(LOOK_COLORS), default="red")
    parser.add_argument("--ball-1-look", choices=sorted(LOOK_COLORS), default="blue")
    parser.add_argument("--ball-0-color", type=float, nargs=4)
    parser.add_argument("--ball-1-color", type=float, nargs=4)
    parser.add_argument("--rigid-look", choices=sorted(LOOK_COLORS), default="green")
    parser.add_argument("--rigid-color", type=float, nargs=4)
    parser.add_argument("--floor-look", choices=sorted(FLOOR_COLORS), default="gray")
    parser.add_argument("--floor-color", type=float, nargs=4)
    parser.add_argument("--vary-static-colors", action="store_true", help="Use a stable, contrasting static palette per sequence.")
    parser.add_argument("--diverse-colors", action="store_true", help="Use reproducible continuous colors for rigid and static objects.")
    parser.add_argument("--world-color", type=float, nargs=3, default=[0.78, 0.78, 0.78])
    parser.add_argument("--material-roughness", type=float, default=0.45)
    parser.add_argument("--light-seed", type=int)
    parser.add_argument("--light-location", type=float, nargs=3)
    parser.add_argument("--light-energy", type=float, default=500.0)
    parser.add_argument("--light-size", type=float, default=4.0)
    parser.add_argument("--random-light", action="store_true")
    parser.add_argument("--light-distance", type=float, default=4.0)
    parser.add_argument("--light-height", type=float, default=5.0)
    parser.add_argument("--light-energy-jitter", type=float, default=0.0)
    parser.add_argument("--light-size-jitter", type=float, default=0.0)
    parser.add_argument("--skip-rgb", action="store_true", help="Skip the expensive RGB render pass.")
    parser.add_argument("--skip-masks", action="store_true")
    parser.add_argument(
        "--write-amodal-masks",
        action="store_true",
        help="Additionally render each mask object in isolation under masks_amodal/.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("material", "compositor"),
        default="material",
        help="Object-mask writer. material avoids Blender 3.6 compositor OutputFile crashes on some clusters.",
    )
    parser.add_argument("--save-depth", action="store_true", help="Save ground-truth Z depth pass as OpenEXR files.")
    parser.add_argument("--save-normals", action="store_true", help="Save ground-truth normal pass as OpenEXR files.")
    parser.add_argument("--skip-transforms", action="store_true")
    parser.add_argument("--skip-canonical-meshes", action="store_true")
    parser.add_argument(
        "--frame-glb-root",
        type=Path,
        help=("Export each dynamic object's posed mesh as frame GLBs under "
              "<root>/dynamic/<object>/frame_####.glb. This is useful for "
              "geometry-only evaluation and does not render RGB or masks."),
    )
    parser.add_argument(
        "--skip-camera-metadata",
        action="store_true",
        help="Do not add the rendered camera intrinsics/extrinsics to physics_metadata.json.",
    )
    parser.add_argument(
        "--device",
        choices=("AUTO", "CPU", "GPU"),
        default="AUTO",
        help="Cycles device. AUTO tries GPU and falls back to CPU.",
    )
    parser.add_argument(
        "--engine",
        choices=("CYCLES", "BLENDER_EEVEE"),
        default="CYCLES",
        help="Render engine to use.",
    )
    parser.add_argument(
        "--no-create-missing-balls",
        action="store_true",
        help="Fail if ball_0 or ball_1 is missing instead of creating a simple demo scene.",
    )
    return parser.parse_args(script_args)


def scene_has_required_balls() -> bool:
    return bpy.data.objects.get("ball_0") is not None and bpy.data.objects.get("ball_1") is not None


def open_default_blend_if_needed(blend_file: Path, enabled: bool) -> None:
    if not enabled or bpy.data.filepath:
        return

    blend_file = blend_file.expanduser().resolve()
    if not blend_file.exists():
        print(f"Default blend file not found, using current scene: {blend_file}")
        return

    print(f"Opening default blend file: {blend_file}")
    bpy.ops.wm.open_mainfile(filepath=str(blend_file))


def look_at(obj: bpy.types.Object, target: list[float]) -> None:
    direction = mathutils.Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def configure_camera_view(args: argparse.Namespace) -> None:
    scene = bpy.context.scene
    if scene.camera is None:
        ensure_camera_and_light()

    camera = scene.camera
    if camera is None:
        raise RuntimeError("No camera is available after scene setup.")

    target = list(args.camera_target)
    if args.camera_focal_length is not None:
        camera.data.lens = args.camera_focal_length
    should_update_camera = args.camera_location is not None or args.random_view or args.camera_azimuth is not None
    if not should_update_camera:
        return

    if args.camera_location is not None:
        camera.location = args.camera_location
    else:
        rng = random.Random(args.view_seed)
        azimuth = args.camera_azimuth
        if azimuth is None:
            azimuth = rng.uniform(0.0, 360.0)
        azimuth_rad = math.radians(azimuth)
        height = args.camera_height
        if args.camera_elevation_jitter:
            height += rng.uniform(-args.camera_elevation_jitter, args.camera_elevation_jitter)

        camera.location = (
            target[0] + args.camera_distance * math.sin(azimuth_rad),
            target[1] - args.camera_distance * math.cos(azimuth_rad),
            target[2] + height,
        )

    look_at(camera, target)
    print(
        "Camera view:",
        {
            "location": [round(v, 6) for v in camera.location],
            "target": target,
        },
    )


def build_camera_metadata(scene: bpy.types.Scene, args: argparse.Namespace) -> dict:
    """Serialize the actual static Blender camera used for rendering."""
    bpy.context.view_layer.update()
    camera = scene.camera
    if camera is None or camera.type != "CAMERA":
        raise RuntimeError("Cannot save camera metadata without an active camera")

    scale = float(scene.render.resolution_percentage) / 100.0
    width = int(round(scene.render.resolution_x * scale))
    height = int(round(scene.render.resolution_y * scale))
    pixel_aspect = float(scene.render.pixel_aspect_y) / float(scene.render.pixel_aspect_x)
    fit = camera.data.sensor_fit
    if fit == "VERTICAL":
        fy = float(camera.data.lens) * height / float(camera.data.sensor_height)
        fx = fy / pixel_aspect
    else:
        fx = float(camera.data.lens) * width / float(camera.data.sensor_width)
        fy = fx * pixel_aspect
    cx = width * (0.5 - float(camera.data.shift_x))
    cy = height * (0.5 + float(camera.data.shift_y))
    matrix_world = [[float(value) for value in row] for row in camera.matrix_world]

    return {
        "static": True,
        "coordinate_system": "blender_world",
        "camera_convention": "opencv_values_with_blender_camera_to_world_minus_z_forward_y_up",
        "location": [float(value) for value in camera.location],
        "target": [float(value) for value in args.camera_target],
        "camera_to_world": matrix_world,
        "lens_mm": float(camera.data.lens),
        "sensor_width_mm": float(camera.data.sensor_width),
        "sensor_height_mm": float(camera.data.sensor_height),
        "sensor_fit": str(camera.data.sensor_fit),
        "shift_x": float(camera.data.shift_x),
        "shift_y": float(camera.data.shift_y),
        "clip_start": float(camera.data.clip_start),
        "clip_end": float(camera.data.clip_end),
        "resolution": [width, height],
        "intrinsics": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
    }


def configure_cycles(device: str, samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True

    if device == "CPU":
        scene.cycles.device = "CPU"
        return

    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        scene.cycles.device = "CPU"
        return

    cycles_prefs = prefs.preferences
    enabled_gpu = False
    for compute_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL", "NONE"):
        try:
            cycles_prefs.compute_device_type = compute_type
            cycles_prefs.get_devices()
        except Exception:
            continue

        for cycles_device in cycles_prefs.devices:
            if cycles_device.type != "CPU":
                cycles_device.use = True
                enabled_gpu = True
            elif device == "GPU":
                cycles_device.use = False

        if enabled_gpu:
            scene.cycles.device = "GPU"
            print(f"Using Cycles GPU backend: {compute_type}")
            return

    if device == "GPU":
        raise RuntimeError("Requested --device GPU, but Blender did not expose a Cycles GPU device.")

    scene.cycles.device = "CPU"
    print("No Cycles GPU device found; using CPU.")


def export_selected_glb(obj: bpy.types.Object, out_path: Path) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )


def get_or_create_material(
    name: str,
    color: tuple[float, float, float, float],
    roughness: float = 0.45,
) -> bpy.types.Material:
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
    return material


def get_or_create_emission_material(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new(type="ShaderNodeOutputMaterial")
    emission = tree.nodes.new(type="ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def replace_materials(obj: bpy.types.Object, material: bpy.types.Material) -> None:
    if not hasattr(obj.data, "materials"):
        return
    obj.data.materials.clear()
    obj.data.materials.append(material)


def mesh_has_materials(obj: bpy.types.Object) -> bool:
    return hasattr(obj.data, "materials") and any(material is not None for material in obj.data.materials)


def use_mesh_vertex_colors(obj: bpy.types.Object, name: str, roughness: float) -> None:
    """Display glTF COLOR_0 imported as a Blender mesh color attribute."""
    colors = getattr(obj.data, "color_attributes", None)
    if not colors or len(colors) == 0:
        raise ValueError(f"{name} requested vertex colors but its mesh has none")
    layer = colors.active_color or colors[0]
    material = get_or_create_material(f"{name}_vertex_color", (1.0, 1.0, 1.0, 1.0), roughness)
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    attribute = material.node_tree.nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = layer.name
    material.node_tree.links.new(attribute.outputs["Color"], bsdf.inputs["Base Color"])
    replace_materials(obj, material)


def should_override_mesh_material(spec: dict, args: argparse.Namespace) -> bool:
    return isinstance(spec.get("color"), list) or args.rigid_color is not None


def render_material_masks(
    scene: bpy.types.Scene,
    objects: dict[str, bpy.types.Object],
    render_names: list[str],
    dynamic_names: list[str],
    mask_dirs: dict[str, Path],
    amodal_mask_dirs: dict[str, Path] | None,
    frame_idx: int,
) -> None:
    if not dynamic_names:
        return

    original_engine = scene.render.engine
    original_filepath = scene.render.filepath
    original_film_transparent = scene.render.film_transparent
    original_world_color = tuple(scene.world.color) if scene.world is not None else None
    original_materials = {
        name: list(obj.data.materials)
        for name, obj in objects.items()
        if hasattr(obj.data, "materials")
    }
    original_hide_render = {name: obj.hide_render for name, obj in objects.items()}

    black = get_or_create_emission_material("mask_black_emission", (0.0, 0.0, 0.0, 1.0))
    white = get_or_create_emission_material("mask_white_emission", (1.0, 1.0, 1.0, 1.0))

    try:
        scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = 1
        scene.render.film_transparent = False
        if scene.world is not None:
            scene.world.color = (0.0, 0.0, 0.0)

        for name in render_names:
            obj = objects.get(name)
            if obj is not None:
                obj.hide_render = False
                replace_materials(obj, black)

        for target_name in dynamic_names:
            target = objects.get(target_name)
            if target is None:
                continue
            replace_materials(target, white)
            scene.render.filepath = str(mask_dirs[target_name] / f"frame_{frame_idx:04d}.png")
            bpy.ops.render.render(write_still=True)
            if amodal_mask_dirs is not None and target_name in amodal_mask_dirs:
                for name in render_names:
                    obj = objects.get(name)
                    if obj is not None:
                        obj.hide_render = name != target_name
                scene.render.filepath = str(
                    amodal_mask_dirs[target_name] / f"frame_{frame_idx:04d}.png"
                )
                bpy.ops.render.render(write_still=True)
                for name in render_names:
                    obj = objects.get(name)
                    if obj is not None:
                        obj.hide_render = False
            replace_materials(target, black)
    finally:
        for name, materials in original_materials.items():
            obj = objects.get(name)
            if obj is None:
                continue
            obj.data.materials.clear()
            for material in materials:
                obj.data.materials.append(material)
        for name, hidden in original_hide_render.items():
            if name in objects:
                objects[name].hide_render = hidden
        if scene.world is not None and original_world_color is not None:
            scene.world.color = original_world_color
        scene.render.film_transparent = original_film_transparent
        scene.render.engine = original_engine
        scene.render.filepath = original_filepath


def material_color(look: str, explicit_color: list[float] | None) -> tuple[float, float, float, float]:
    if explicit_color is not None:
        return tuple(explicit_color)  # type: ignore[return-value]
    return LOOK_COLORS[look]


def floor_color(look: str, explicit_color: list[float] | None) -> tuple[float, float, float, float]:
    if explicit_color is not None:
        return tuple(explicit_color)  # type: ignore[return-value]
    return FLOOR_COLORS[look]


def metadata_object_specs(data: dict) -> dict[str, dict]:
    objects = data.get("objects")
    if isinstance(objects, dict) and objects:
        return objects
    specs = {}
    for name in data.get("render_objects", ["ball_0", "ball_1", "floor"]):
        if name.startswith("ball_"):
            specs[name] = {"type": "sphere", "dynamic": True, "radius": ball_radius(data, name)}
        elif name == "floor":
            specs[name] = {"type": "plane", "dynamic": False}
        elif name in {"wall", "occluder_box"}:
            specs[name] = {"type": "box", "dynamic": False, "size": [1.0, 1.0, 1.0]}
    return specs


def render_object_names(data: dict) -> list[str]:
    names = data.get("render_objects")
    if isinstance(names, list) and names:
        return [name for name in names if isinstance(name, str)]
    return list(metadata_object_specs(data))


def dynamic_object_names(data: dict) -> list[str]:
    specs = metadata_object_specs(data)
    names = [name for name in render_object_names(data) if bool(specs.get(name, {}).get("dynamic", name.startswith("ball_")))]
    return names or [name for name in ("ball_0", "ball_1") if name in specs]


def static_mask_object_names(data: dict) -> list[str]:
    specs = metadata_object_specs(data)
    return [
        name
        for name in render_object_names(data)
        if not bool(specs.get(name, {}).get("dynamic", name.startswith("ball_")))
    ]


def frame_state_map(frame: dict) -> dict:
    objects = frame.get("objects")
    return objects if isinstance(objects, dict) else frame


STATIC_PALETTES = (
    {"floor": (0.82, 0.82, 0.78, 1.0), "table": (0.28, 0.47, 0.66, 1.0), "wall": (0.40, 0.48, 0.62, 1.0), "occluder_box": (0.65, 0.37, 0.27, 1.0)},
    {"floor": (0.78, 0.82, 0.86, 1.0), "table": (0.65, 0.43, 0.27, 1.0), "wall": (0.58, 0.39, 0.32, 1.0), "occluder_box": (0.28, 0.48, 0.44, 1.0)},
    {"floor": (0.83, 0.78, 0.71, 1.0), "table": (0.30, 0.53, 0.42, 1.0), "wall": (0.36, 0.43, 0.62, 1.0), "occluder_box": (0.55, 0.32, 0.50, 1.0)},
)


def static_palette(args: argparse.Namespace) -> dict[str, tuple[float, float, float, float]]:
    sequence = Path(args.base_dir).name.encode("utf-8")
    index = int.from_bytes(hashlib.sha256(sequence).digest()[:4], "big") % len(STATIC_PALETTES)
    return STATIC_PALETTES[index]


def diverse_colors(args: argparse.Namespace) -> dict[str, tuple[float, float, float, float]]:
    """Stable per-sequence colors sampled continuously, with visible table/floor contrast."""
    sequence = Path(args.base_dir).name.encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(sequence).digest()[:8], "big")
    rng = random.Random(seed)
    floor_value = rng.uniform(0.72, 0.88)
    floor_tint = rng.uniform(-0.045, 0.045)
    floor = (floor_value + floor_tint, floor_value, floor_value - floor_tint, 1.0)
    table_hue = rng.random()
    rigid_hue = (table_hue + rng.uniform(0.20, 0.80)) % 1.0
    ramp_hue = rng.random()
    cylinder_hue = (ramp_hue + rng.uniform(0.20, 0.80)) % 1.0

    def hsv(hue: float, saturation: float, value: float) -> tuple[float, float, float, float]:
        return (*colorsys.hsv_to_rgb(hue, saturation, value), 1.0)

    return {
        "floor": floor,
        "table": hsv(table_hue, rng.uniform(0.40, 0.75), rng.uniform(0.40, 0.68)),
        "rigid": hsv(rigid_hue, rng.uniform(0.55, 0.90), rng.uniform(0.60, 0.90)),
        "ramp": hsv(ramp_hue, rng.uniform(0.40, 0.75), rng.uniform(0.42, 0.72)),
        "cylinder": hsv(cylinder_hue, rng.uniform(0.55, 0.90), rng.uniform(0.60, 0.90)),
        "ball_0": hsv((table_hue + rng.uniform(0.20, 0.80)) % 1.0, rng.uniform(0.55, 0.90), rng.uniform(0.60, 0.90)),
        "ball_1": hsv((table_hue + rng.uniform(0.20, 0.80)) % 1.0, rng.uniform(0.55, 0.90), rng.uniform(0.60, 0.90)),
        "wall": hsv(rng.random(), rng.uniform(0.28, 0.58), rng.uniform(0.38, 0.67)),
        "occluder_box": hsv(rng.random(), rng.uniform(0.38, 0.70), rng.uniform(0.35, 0.64)),
    }


def object_material(name: str, args: argparse.Namespace, spec: dict | None = None) -> bpy.types.Material:
    if args.diverse_colors and (name.startswith(("rigid_", "cylinder_")) or name in {"ball_0", "ball_1", "table", "ramp", "wall", "occluder_box"}):
        role = "rigid" if name.startswith("rigid_") else "cylinder" if name.startswith("cylinder_") else name
        return get_or_create_material(f"{name}_material", diverse_colors(args)[role], args.material_roughness)
    if spec and isinstance(spec.get("color"), list):
        color = tuple(float(value) for value in spec["color"][:4])
        return get_or_create_material(f"{name}_material", color, args.material_roughness)
    if args.vary_static_colors and name in {"table", "wall", "occluder_box"}:
        return get_or_create_material(f"{name}_material", static_palette(args)[name], args.material_roughness)
    if name == "ball_0":
        color = material_color(args.ball_0_look, args.ball_0_color)
    elif name == "ball_1":
        color = material_color(args.ball_1_look, args.ball_1_color)
    elif name == "wall":
        color = (0.48, 0.48, 0.48, 1.0)
    elif name == "occluder_box":
        color = (0.35, 0.35, 0.35, 1.0)
    elif name.startswith(("rigid_", "cylinder_", "asset_")):
        color = material_color(args.rigid_look, args.rigid_color)
    elif name in {"table", "ramp"} or name.startswith(("support_", "static_")):
        color = floor_color(args.floor_look, args.floor_color)
    else:
        color = LOOK_COLORS.get("green", (0.1, 0.75, 0.25, 1.0))
    return get_or_create_material(f"{name}_material", color, args.material_roughness)


def ensure_box_object(name: str, spec: dict) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    size = spec.get("size")
    if size is None and "half_extents" in spec:
        size = [2.0 * float(value) for value in spec["half_extents"]]
    if size is None:
        size = [1.0, 1.0, 1.0]
    if obj is None:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=spec.get("position", [0.0, 0.0, 0.5]))
        obj = bpy.context.object
        obj.name = name
    obj.dimensions = tuple(float(value) for value in size)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.select_set(False)
    return obj



def ensure_cylinder_object(name: str, spec: dict) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    radius = float(spec.get("radius", 0.20))
    depth = float(spec.get("height", spec.get("length", 0.40)))
    if obj is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius, depth=depth, location=spec.get("position", [0.0, 0.0, 0.5]))
        obj = bpy.context.object
        obj.name = name
    else:
        obj.dimensions = (2.0 * radius, 2.0 * radius, depth)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.select_set(False)
    return obj


def box_mesh_vertices_faces(center, size):
    cx, cy, cz = (float(v) for v in center)
    sx, sy, sz = (0.5 * float(v) for v in size)
    vertices = [
        [cx - sx, cy - sy, cz - sz], [cx + sx, cy - sy, cz - sz],
        [cx + sx, cy + sy, cz - sz], [cx - sx, cy + sy, cz - sz],
        [cx - sx, cy - sy, cz + sz], [cx + sx, cy - sy, cz + sz],
        [cx + sx, cy + sy, cz + sz], [cx - sx, cy + sy, cz + sz],
    ]
    faces = [
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ]
    return vertices, faces


def combine_mesh_parts(parts):
    vertices = []
    faces = []
    for part_vertices, part_faces in parts:
        offset = len(vertices)
        vertices.extend(part_vertices)
        faces.extend([[a + offset, b + offset, c + offset] for a, b, c in part_faces])
    return vertices, faces


def ramp_mesh_vertices_faces(size):
    length, width, height = (float(v) for v in size)
    lx = 0.5 * length
    wy = 0.5 * width
    vertices = [
        [-lx, -wy, 0.0], [lx, -wy, 0.0], [lx, -wy, height],
        [-lx, wy, 0.0], [lx, wy, 0.0], [lx, wy, height],
    ]
    faces = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [0, 3, 5], [0, 5, 2], [0, 2, 1], [3, 4, 5]]
    return vertices, faces


def table_mesh_vertices_faces(spec):
    top_size = spec.get("size", [1.6, 0.9, 0.10])
    top_height = float(spec.get("top_height", 0.58))
    top_thickness = float(spec.get("top_thickness", top_size[2] if len(top_size) > 2 else 0.10))
    leg_radius = float(spec.get("leg_radius", 0.045))
    leg_count = int(spec.get("leg_count", 4))
    parts = [box_mesh_vertices_faces([0.0, 0.0, top_height + 0.5 * top_thickness], [top_size[0], top_size[1], top_thickness])]
    leg_size = [2.0 * leg_radius, 2.0 * leg_radius, top_height]
    if leg_count == 1:
        leg_centers = [[0.0, 0.0, 0.5 * top_height]]
    else:
        inset_x = max(0.0, 0.5 * float(top_size[0]) - 2.5 * leg_radius)
        inset_y = max(0.0, 0.5 * float(top_size[1]) - 2.5 * leg_radius)
        leg_centers = [[sx * inset_x, sy * inset_y, 0.5 * top_height] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    parts.extend(box_mesh_vertices_faces(center, leg_size) for center in leg_centers)
    return combine_mesh_parts(parts)


def ensure_mesh_from_vertices(name: str, vertices, faces, location) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    if obj is None:
        mesh = bpy.data.meshes.new(f"{name}_mesh")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
    else:
        mesh = obj.data
        mesh.clear_geometry()
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
    obj.location = tuple(float(value) for value in location)
    return obj


def ensure_triangular_ramp_object(name: str, spec: dict) -> bpy.types.Object:
    vertices, faces = ramp_mesh_vertices_faces(spec.get("size", [1.5, 0.8, 0.35]))
    return ensure_mesh_from_vertices(name, vertices, faces, spec.get("position", [0.0, 0.0, 0.0]))


def ensure_table_object(name: str, spec: dict) -> bpy.types.Object:
    vertices, faces = table_mesh_vertices_faces(spec)
    return ensure_mesh_from_vertices(name, vertices, faces, spec.get("position", [0.0, 0.0, 0.0]))


def ensure_mesh_object(name: str, spec: dict) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    mesh_path = spec.get("mesh_path") or spec.get("render_mesh_path")
    if obj is None and mesh_path:
        path = Path(mesh_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Mesh asset for {name} not found: {path}")
        if path.suffix.lower() == ".obj":
            if hasattr(bpy.ops, "wm") and hasattr(bpy.ops.wm, "obj_import"):
                bpy.ops.wm.obj_import(filepath=str(path))
            else:
                bpy.ops.import_scene.obj(filepath=str(path))
        else:
            bpy.ops.import_scene.gltf(filepath=str(path))
        imported = [item for item in bpy.context.selected_objects if item.type == "MESH"]
        if not imported:
            raise RuntimeError(f"No mesh objects imported from {path}")
        obj = imported[0]
        for extra in imported[1:]:
            extra.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if len(imported) > 1:
            bpy.ops.object.join()
            obj = bpy.context.object
        obj.name = name
    if obj is None:
        return ensure_box_object(name, spec)
    scale = spec.get("mesh_scale", spec.get("scale"))
    if scale is not None:
        if isinstance(scale, (int, float)):
            obj.scale = (float(scale), float(scale), float(scale))
        else:
            obj.scale = tuple(float(value) for value in scale[:3])
    return obj


def ensure_render_objects(data: dict, args: argparse.Namespace, create_missing: bool) -> dict[str, bpy.types.Object]:
    specs = metadata_object_specs(data)
    objects = {}
    if create_missing:
        remove_default_cube()
    for name in render_object_names(data):
        spec = specs.get(name, {})
        object_type = str(spec.get("type", "sphere" if name.startswith("ball_") else "box")).lower()
        if name == "floor" or object_type == "plane":
            obj = ensure_floor()
        elif object_type in {"sphere", "ball"}:
            obj = bpy.data.objects.get(name)
            radius = float(spec.get("radius", ball_radius(data, name)))
            if obj is None:
                if not create_missing:
                    raise KeyError(f"Missing required Blender object: {name}")
                bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=(0.0, 0.0, radius))
                obj = bpy.context.object
                obj.name = name
            else:
                set_object_radius(obj, radius)
            obj.data.materials.clear()
            obj.data.materials.append(object_material(name, args, spec))
        elif object_type in {"box", "cube", "cuboid"}:
            obj = ensure_box_object(name, spec)
            obj.data.materials.clear()
            obj.data.materials.append(object_material(name, args, spec))
        elif object_type == "cylinder":
            obj = ensure_cylinder_object(name, spec)
            obj.data.materials.clear()
            obj.data.materials.append(object_material(name, args, spec))
        elif object_type in {"triangular_ramp", "ramp"}:
            obj = ensure_triangular_ramp_object(name, spec)
            obj.data.materials.clear()
            obj.data.materials.append(object_material(name, args, spec))
        elif object_type == "table":
            obj = ensure_table_object(name, spec)
            obj.data.materials.clear()
            obj.data.materials.append(object_material(name, args, spec))
        elif object_type in {"mesh", "asset"}:
            obj = ensure_mesh_object(name, spec)
            axis_correction = spec.get("blender_mesh_axis_correction_degrees")
            if axis_correction is not None:
                # Trimesh GLB exports can arrive in Blender with their vertices
                # rotated into glTF's Y-up basis. Correct mesh-local vertices
                # before applying the per-frame URDF link pose.
                obj.data.transform(mathutils.Matrix.Rotation(math.radians(float(axis_correction)), 4, "X"))
                obj.data.update()
            if spec.get("use_vertex_colors") and not should_override_mesh_material(spec, args):
                use_mesh_vertex_colors(obj, name, args.material_roughness)
            elif should_override_mesh_material(spec, args) or not mesh_has_materials(obj):
                obj.data.materials.clear()
                obj.data.materials.append(object_material(name, args, spec))
        else:
            obj = bpy.data.objects.get(name)
            if obj is None:
                if not create_missing:
                    raise KeyError(f"Missing required Blender object: {name}")
                continue
        objects[name] = obj
    if create_missing:
        ensure_camera_and_light()
    return objects


def ensure_camera_and_light() -> None:
    if bpy.context.scene.camera is None:
        bpy.ops.object.camera_add(location=(0.0, -4.0, 1.8), rotation=(1.2, 0.0, 0.0))
        bpy.context.scene.camera = bpy.context.object

    if not any(obj.type == "LIGHT" for obj in bpy.context.scene.objects):
        bpy.ops.object.light_add(type="AREA", location=(0.0, -3.0, 4.0))
        light = bpy.context.object
        light.name = "key_light"
        light.data.energy = 500.0
        light.data.size = 4.0


def ensure_floor() -> bpy.types.Object:
    existing = bpy.data.objects.get("floor")
    if existing is not None:
        return existing
    bpy.ops.mesh.primitive_plane_add(size=5.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.object
    floor.name = "floor"
    floor.data.materials.append(get_or_create_material("floor_gray", FLOOR_COLORS["gray"]))
    return floor


def configure_floor_material(args: argparse.Namespace) -> None:
    floor = ensure_floor()
    floor.data.materials.clear()
    floor.data.materials.append(
        get_or_create_material(
            "floor_material",
            (diverse_colors(args)["floor"] if args.diverse_colors else
             static_palette(args)["floor"] if args.vary_static_colors and args.floor_color is None
             else floor_color(args.floor_look, args.floor_color)),
            args.material_roughness,
        )
    )


def remove_default_cube() -> None:
    cube = bpy.data.objects.get("Cube")
    if cube is not None and cube.type == "MESH":
        bpy.data.objects.remove(cube, do_unlink=True)


def object_radius(obj: bpy.types.Object) -> float:
    return max(obj.dimensions) / 2.0


def set_object_radius(obj: bpy.types.Object, radius: float) -> None:
    current_radius = object_radius(obj)
    if current_radius <= 0:
        return
    scale_factor = radius / current_radius
    obj.scale = tuple(value * scale_factor for value in obj.scale)


def ball_radius(data: dict, name: str) -> float:
    return float(data.get("ball_radii", {}).get(name, data.get("ball_radius", 0.25)))


def ensure_ball_objects(
    data: dict,
    args: argparse.Namespace,
    create_missing: bool,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    ball_radii = {
        "ball_0": ball_radius(data, "ball_0"),
        "ball_1": ball_radius(data, "ball_1"),
    }
    materials = {
        "ball_0": get_or_create_material(
            "ball_0_material",
            material_color(args.ball_0_look, args.ball_0_color),
            args.material_roughness,
        ),
        "ball_1": get_or_create_material(
            "ball_1_material",
            material_color(args.ball_1_look, args.ball_1_color),
            args.material_roughness,
        ),
    }

    if create_missing and (bpy.data.objects.get("ball_0") is None or bpy.data.objects.get("ball_1") is None):
        remove_default_cube()

    for name, x in (("ball_0", -1.0), ("ball_1", 1.0)):
        obj = bpy.data.objects.get(name)
        if obj is None:
            if not create_missing:
                raise KeyError(f"Missing required Blender object: {name}")
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=64,
                ring_count=32,
                radius=ball_radii[name],
                location=(x, 0.0, ball_radii[name]),
            )
            obj = bpy.context.object
            obj.name = name
        else:
            set_object_radius(obj, ball_radii[name])
        obj.data.materials.clear()
        obj.data.materials.append(materials[name])

    if create_missing:
        ensure_floor()
        ensure_camera_and_light()

    return bpy.data.objects["ball_0"], bpy.data.objects["ball_1"]


def configure_lighting(args: argparse.Namespace) -> None:
    ensure_camera_and_light()
    lights = [obj for obj in bpy.context.scene.objects if obj.type == "LIGHT"]
    if not lights:
        return

    light = lights[0]
    rng = random.Random(args.light_seed)
    energy = args.light_energy
    size = args.light_size
    if args.light_energy_jitter:
        energy = max(0.0, energy + rng.uniform(-args.light_energy_jitter, args.light_energy_jitter))
    if args.light_size_jitter:
        size = max(0.01, size + rng.uniform(-args.light_size_jitter, args.light_size_jitter))

    if args.light_location is not None:
        light.location = args.light_location
    elif args.random_light:
        azimuth = math.radians(rng.uniform(0.0, 360.0))
        light.location = (
            args.light_distance * math.sin(azimuth),
            -args.light_distance * math.cos(azimuth),
            args.light_height,
        )

    light.data.energy = energy
    if hasattr(light.data, "size"):
        light.data.size = size
    print(
        "Light setup:",
        {
            "name": light.name,
            "location": [round(v, 6) for v in light.location],
            "energy": round(energy, 6),
            "size": round(size, 6),
        },
    )


def configure_compositor_outputs(
    mask_dirs: dict[str, Path],
    depth_dir: Path | None,
    normal_dir: Path | None,
) -> None:
    scene = bpy.context.scene
    scene.use_nodes = True

    view_layer = bpy.context.view_layer
    view_layer.use_pass_object_index = bool(mask_dirs)
    view_layer.use_pass_z = depth_dir is not None
    view_layer.use_pass_normal = normal_dir is not None

    tree = scene.node_tree
    tree.nodes.clear()

    render_layers = tree.nodes.new(type="CompositorNodeRLayers")

    for name, mask_dir in sorted(mask_dirs.items()):
        obj = bpy.data.objects.get(name)
        if obj is None or obj.pass_index <= 0:
            continue
        id_mask = tree.nodes.new(type="CompositorNodeIDMask")
        id_mask.index = obj.pass_index
        mask_output = tree.nodes.new(type="CompositorNodeOutputFile")
        mask_output.base_path = str(mask_dir)
        mask_output.file_slots[0].path = "frame_####"
        mask_output.format.file_format = "PNG"
        mask_output.format.color_mode = "BW"
        tree.links.new(render_layers.outputs["IndexOB"], id_mask.inputs["ID value"])
        tree.links.new(id_mask.outputs["Alpha"], mask_output.inputs[0])

    if depth_dir is not None:
        depth_output = tree.nodes.new(type="CompositorNodeOutputFile")
        depth_output.base_path = str(depth_dir)
        depth_output.file_slots[0].path = "frame_####"
        depth_output.format.file_format = "OPEN_EXR"
        depth_output.format.color_mode = "RGB"
        depth_output.format.color_depth = "32"
        tree.links.new(render_layers.outputs["Depth"], depth_output.inputs[0])

    if normal_dir is not None:
        normal_output = tree.nodes.new(type="CompositorNodeOutputFile")
        normal_output.base_path = str(normal_dir)
        normal_output.file_slots[0].path = "frame_####"
        normal_output.format.file_format = "OPEN_EXR"
        normal_output.format.color_mode = "RGB"
        normal_output.format.color_depth = "32"
        tree.links.new(render_layers.outputs["Normal"], normal_output.inputs[0])


def disable_compositor_outputs() -> None:
    scene = bpy.context.scene
    scene.use_nodes = False
    if scene.node_tree is not None:
        scene.node_tree.nodes.clear()


def main() -> None:
    args = parse_args()
    open_default_blend_if_needed(args.blend_file, enabled=not args.no_open_default_blend)

    base_dir = args.base_dir.expanduser().resolve()
    json_path = base_dir / "physics_metadata.json"
    rgb_dir = base_dir / "render_rgb"
    depth_dir = base_dir / "depth"
    normal_dir = base_dir / "normals"
    transform_dir = base_dir / "transforms"
    mesh_dir = base_dir / "meshes"

    with json_path.open("r") as f:
        data = json.load(f)

    render_names = render_object_names(data)
    dynamic_names = dynamic_object_names(data)
    mask_names = dynamic_names + static_mask_object_names(data)
    mask_dirs = {name: base_dir / "masks" / name for name in mask_names}
    amodal_mask_dirs = (
        {name: base_dir / "masks_amodal" / name for name in mask_names}
        if args.write_amodal_masks else None
    )

    output_dirs = [] if args.skip_rgb else [rgb_dir]
    if not args.skip_masks:
        output_dirs.extend(mask_dirs.values())
        if amodal_mask_dirs is not None:
            output_dirs.extend(amodal_mask_dirs.values())
    if args.save_depth:
        output_dirs.append(depth_dir)
    if args.save_normals:
        output_dirs.append(normal_dir)
    if not args.skip_transforms:
        output_dirs.append(transform_dir)
    if not args.skip_canonical_meshes:
        output_dirs.append(mesh_dir)
    if args.frame_glb_root is not None:
        output_dirs.extend(args.frame_glb_root / "dynamic" / name for name in dynamic_names)

    for directory in output_dirs:
        directory.mkdir(parents=True, exist_ok=True)

    missing = [name for name in render_names if bpy.data.objects.get(name) is None and name != "floor"]
    if missing:
        print(f"Scene is missing render objects that will be created if allowed: {missing}")

    objects = ensure_render_objects(data, args, create_missing=not args.no_create_missing_balls)
    keep_names = set(render_names)
    for obj in bpy.data.objects:
        keep = obj.name in keep_names or obj.type in {"CAMERA", "LIGHT"}
        obj.hide_render = not keep
        obj.hide_viewport = not keep
        if obj.name not in mask_names:
            obj.pass_index = 0
    configure_floor_material(args)
    if bpy.context.scene.world is not None and args.world_color is not None:
        bpy.context.scene.world.color = tuple(float(value) for value in args.world_color)
    configure_camera_view(args)
    configure_lighting(args)

    scene = bpy.context.scene
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.fps = data["fps"]

    if not args.skip_camera_metadata:
        data["camera"] = build_camera_metadata(scene, args)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)

    if args.engine == "CYCLES":
        configure_cycles(args.device, args.samples)
    else:
        scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = max(1, int(args.samples))
            scene.eevee.use_gtao = True
            scene.eevee.gtao_distance = 3.0
            scene.eevee.gtao_factor = 1.2

    for pass_index, name in enumerate(mask_names, start=1):
        if name in objects:
            objects[name].pass_index = pass_index

    if not args.skip_canonical_meshes:
        for name in render_names:
            obj = objects.get(name)
            if obj is not None and name != "floor":
                export_selected_glb(obj, mesh_dir / f"{name}.glb")
    if args.write_amodal_masks and args.mask_mode != "material":
        raise ValueError("--write-amodal-masks requires --mask-mode material")
    compositor_mask_dirs = mask_dirs if (not args.skip_masks and args.mask_mode == "compositor") else {}
    if compositor_mask_dirs or args.save_depth or args.save_normals:
        configure_compositor_outputs(
            mask_dirs=compositor_mask_dirs,
            depth_dir=depth_dir if args.save_depth else None,
            normal_dir=normal_dir if args.save_normals else None,
        )
    else:
        disable_compositor_outputs()

    render_frames = data["frames"] if args.frame_limit is None else data["frames"][:args.frame_limit]
    for frame in render_frames:
        idx = frame["frame"]
        states = frame_state_map(frame)
        for name, state in states.items():
            obj = objects.get(name)
            if obj is None or not isinstance(state, dict):
                continue
            pos = state.get("position")
            quat = state.get("quaternion")
            if pos is None or quat is None:
                continue
            obj.location = pos
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = [quat[3], quat[0], quat[1], quat[2]]

        scene.frame_set(idx)
        if args.frame_glb_root is not None:
            bpy.context.view_layer.update()
            for name in dynamic_names:
                obj = objects.get(name)
                if obj is not None:
                    export_selected_glb(
                        obj,
                        args.frame_glb_root / "dynamic" / name / f"frame_{idx:04d}.glb",
                    )

        if not args.skip_transforms:
            transform_data = {"frame": idx, "objects": {}}
            for name in render_names:
                obj = objects.get(name)
                if obj is None:
                    continue
                item = {
                    "location": list(obj.location),
                    "quaternion_blender_wxyz": list(obj.rotation_quaternion),
                    "pass_index": obj.pass_index,
                }
                transform_data["objects"][name] = item
                transform_data[name] = item

            with (transform_dir / f"frame_{idx:04d}.json").open("w") as f:
                json.dump(transform_data, f, indent=2)

        if not args.skip_rgb:
            scene.render.filepath = str(rgb_dir / f"frame_{idx:04d}.png")
            bpy.ops.render.render(write_still=True)

        if not args.skip_masks and args.mask_mode == "material":
            render_material_masks(
                scene, objects, render_names, mask_names, mask_dirs,
                amodal_mask_dirs, idx,
            )

    print(f"Finished rendering outputs under: {base_dir}")


if __name__ == "__main__":
    main()
