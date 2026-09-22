import argparse
import json
import math
import random
import time
from pathlib import Path

import pybullet as p
import pybullet_data


SCENARIO_DEFAULTS = {
    "two_ball_collision": {
        "fps": 30,
        "num_frames": 48,
        "active_objects": ["ball_0", "ball_1", "floor"],
        "render_objects": ["ball_0", "ball_1", "floor"],
        "physics_objects": ["ball_0", "ball_1", "floor"],
        "ball_radius": 0.25,
        "ball_mass": 1.0,
        "restitution": 0.7,
        "friction": 0.2,
        "ball_0_position": [-1.0, 0.0, 0.25],
        "ball_1_position": [1.0, 0.0, 0.25],
        "ball_0_velocity": [2.0, 0.0, 0.0],
        "ball_1_velocity": [-2.0, 0.0, 0.0],
    },

    "ball_drop": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["ball_0", "floor"],
        "render_objects": ["ball_0", "floor"],
        "physics_objects": ["ball_0", "floor"],
        "ball_radius": 0.25,
        "ball_mass": 1.0,
        "restitution": 0.8,
        "friction": 0.1,
        "height": 1.5,
        "ball_0_velocity": [1.5, 0.0, 0.0],
    },

    "rolling_occluder": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["ball_0", "floor", "occluder_box"],
        "render_objects": ["ball_0", "floor", "occluder_box"],
        "physics_objects": ["ball_0", "floor", "occluder_box"],
        "ball_radius": 0.25,
        "ball_mass": 1.0,
        "restitution": 0.4,
        "friction": 0.6,
        "ball_0_position": [-2.0, 0.0, 0.25],
        "ball_0_velocity": [3.0, 0.0, 0.0],
        "occluder_position": [0.0, -1.2, 0.6],
        "occluder_half_extents": [0.6, 0.6, 0.6],
    },

    "ball_bounce_static_cube": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["ball_0", "occluder_box", "floor"],
        "render_objects": ["ball_0", "occluder_box", "floor"],
        "physics_objects": ["ball_0", "occluder_box", "floor"],
        "objects": {
            "ball_0": {"type": "sphere", "dynamic": True, "radius": 0.22, "mass": 1.0},
            "occluder_box": {"type": "box", "dynamic": False, "size": [0.72, 0.34, 0.92], "position": [0.0, 0.0, 0.46]},
            "floor": {"type": "plane", "dynamic": False},
        },
        "ball_0_position": [-1.05, 0.0, 0.72],
        "ball_0_velocity": [2.15, 0.0, -0.45],
        "restitution": 0.78,
        "friction": 0.18,
    },

    "sphere_hits_cuboid_occluded": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["ball_0", "rigid_0", "occluder_box", "floor"],
        "render_objects": ["ball_0", "rigid_0", "occluder_box", "floor"],
        "physics_objects": ["ball_0", "rigid_0", "occluder_box", "floor"],
        "objects": {
            "ball_0": {"type": "sphere", "dynamic": True, "radius": 0.22, "mass": 1.0},
            "rigid_0": {"type": "box", "dynamic": True, "size": [0.70, 0.52, 0.62], "mass": 1.4},
            "occluder_box": {"type": "box", "dynamic": False, "size": [0.72, 0.26, 0.92], "position": [-0.10, -0.70, 0.46]},
            "floor": {"type": "plane", "dynamic": False},
        },
        "ball_0_position": [-1.05, 0.0, 0.22],
        "ball_0_velocity": [2.45, 0.0, 0.02],
        "rigid_0_position": [0.12, 0.0, 0.31],
        "rigid_0_quaternion": [0.0, 0.0, 0.0, 1.0],
        "rigid_0_velocity": [0.0, 0.0, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.0, 0.0],
        "restitution": 0.48,
        "friction": 0.32,
    },

    "cuboid_tip_occluded": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["rigid_0", "occluder_box", "floor"],
        "render_objects": ["rigid_0", "occluder_box", "floor"],
        "physics_objects": ["rigid_0", "occluder_box", "floor"],
        "objects": {
            "rigid_0": {"type": "box", "dynamic": True, "size": [0.26, 0.26, 1.35], "mass": 1.0},
            "occluder_box": {"type": "box", "dynamic": False, "size": [0.72, 0.30, 0.92], "position": [0.0, -0.48, 0.46]},
            "floor": {"type": "plane", "dynamic": False},
        },
        "rigid_0_position": [0.12, -0.18, 0.675],
        "rigid_0_quaternion": [0.0872, 0.0, 0.0, 0.9962],
        "rigid_0_velocity": [0.0, 0.0, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.85, 0.0],
        "restitution": 0.35,
        "friction": 0.65,
    },

    "cuboid_fall_occluded": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["rigid_0", "occluder_box", "floor"],
        "render_objects": ["rigid_0", "occluder_box", "floor"],
        "physics_objects": ["rigid_0", "occluder_box", "floor"],
        "objects": {
            "rigid_0": {"type": "box", "dynamic": True, "size": [0.34, 0.24, 0.70], "mass": 1.0},
            "occluder_box": {"type": "box", "dynamic": False, "size": [0.76, 0.30, 1.00], "position": [0.0, -0.48, 0.50]},
            "floor": {"type": "plane", "dynamic": False},
        },
        "rigid_0_position": [-0.15, -0.16, 1.75],
        "rigid_0_quaternion": [0.0436, 0.0, 0.0, 0.9990],
        "rigid_0_velocity": [0.45, 0.0, -0.05],
        "rigid_0_angular_velocity": [0.0, 0.6, 0.0],
        "restitution": 0.45,
        "friction": 0.45,
    },

    "wall_impact": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["ball_0", "floor", "wall"],
        "render_objects": ["ball_0", "floor", "wall"],
        "physics_objects": ["ball_0", "floor", "wall"],
        "ball_radius": 0.25,
        "ball_mass": 1.0,
        "restitution": 0.8,
        "friction": 0.1,
        "ball_0_position": [-1.5, 0.0, 0.25],
        "ball_0_velocity": [4.0, 0.0, 0.0],
        "wall_position": [2.5, 0.0, 1.0],
        "wall_half_extents": [0.05, 2.5, 1.0],
    },

    "cuboid_drop": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["rigid_0", "floor"],
        "render_objects": ["rigid_0", "floor"],
        "physics_objects": ["rigid_0", "floor"],
        "rigid_0_size": [0.35, 0.25, 0.70],
        "rigid_0_mass": 1.0,
        "rigid_0_position": [0.0, 0.0, 1.45],
        "rigid_0_quaternion": [0.0, 0.0, 0.0, 1.0],
        "rigid_0_velocity": [0.35, 0.0, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.0, 0.0],
        "restitution": 0.55,
        "friction": 0.45,
    },

    "cuboid_tip": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["rigid_0", "floor"],
        "render_objects": ["rigid_0", "floor"],
        "physics_objects": ["rigid_0", "floor"],
        "rigid_0_size": [0.28, 0.28, 1.05],
        "rigid_0_mass": 1.0,
        "rigid_0_position": [0.0, 0.0, 0.525],
        "rigid_0_quaternion": [0.0872, 0.0, 0.0, 0.9962],
        "rigid_0_velocity": [0.0, 0.0, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.65, 0.0],
        "restitution": 0.35,
        "friction": 0.65,
    },

    "cube_slide": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["rigid_0", "floor"],
        "render_objects": ["rigid_0", "floor"],
        "physics_objects": ["rigid_0", "floor"],
        "rigid_0_size": [0.42, 0.42, 0.42],
        "rigid_0_mass": 1.0,
        "rigid_0_position": [-1.10, 0.0, 0.21],
        "rigid_0_quaternion": [0.0, 0.0, 0.0, 1.0],
        "rigid_0_velocity": [1.70, 0.05, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.0, 0.0],
        "restitution": 0.20,
        "friction": 0.35,
    },

    "table_edge_fall": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["rigid_0", "table", "floor"],
        "render_objects": ["rigid_0", "table", "floor"],
        "physics_objects": ["rigid_0", "table", "floor"],
        "objects": {
            "rigid_0": {"type": "box", "dynamic": True, "size": [0.34, 0.24, 0.46], "mass": 1.0},
            "table": {"type": "box", "dynamic": False, "size": [1.60, 0.92, 0.12], "position": [0.0, 0.0, 0.58]},
            "floor": {"type": "plane", "dynamic": False},
        },
        "rigid_0_position": [0.68, 0.0, 0.93],
        "rigid_0_quaternion": [0.0, 0.0, 0.0, 1.0],
        "rigid_0_velocity": [0.85, 0.0, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.4, 0.0],
        "restitution": 0.25,
        "friction": 0.45,
    },

    "stacked_cuboids": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["rigid_0", "rigid_1", "rigid_2", "floor"],
        "render_objects": ["rigid_0", "rigid_1", "rigid_2", "floor"],
        "physics_objects": ["rigid_0", "rigid_1", "rigid_2", "floor"],
        "objects": {
            "rigid_0": {"type": "box", "dynamic": True, "size": [0.46, 0.38, 0.24], "mass": 1.0},
            "rigid_1": {"type": "box", "dynamic": True, "size": [0.42, 0.34, 0.24], "mass": 0.9},
            "rigid_2": {"type": "box", "dynamic": True, "size": [0.36, 0.30, 0.24], "mass": 0.8},
            "floor": {"type": "plane", "dynamic": False},
        },
        "rigid_0_position": [0.0, 0.0, 0.12],
        "rigid_1_position": [0.08, 0.0, 0.36],
        "rigid_2_position": [0.18, 0.0, 0.60],
        "rigid_0_quaternion": [0.0, 0.0, 0.0, 1.0],
        "rigid_1_quaternion": [0.0, 0.0, 0.0872, 0.9962],
        "rigid_2_quaternion": [0.0, 0.0, 0.1305, 0.9914],
        "rigid_2_velocity": [0.15, 0.0, 0.0],
        "rigid_2_angular_velocity": [0.0, 0.0, 0.7],
        "restitution": 0.20,
        "friction": 0.70,
    },

    "rigid_push": {
        "fps": 30,
        "num_frames": 64,
        "active_objects": ["ball_0", "rigid_0", "floor"],
        "render_objects": ["ball_0", "rigid_0", "floor"],
        "physics_objects": ["ball_0", "rigid_0", "floor"],
        "objects": {
            "ball_0": {"type": "sphere", "dynamic": True, "radius": 0.22, "mass": 0.8},
            "rigid_0": {"type": "box", "dynamic": True, "size": [0.38, 0.30, 0.42], "mass": 1.1},
            "floor": {"type": "plane", "dynamic": False},
        },
        "ball_0_position": [-1.10, 0.0, 0.22],
        "ball_0_velocity": [2.00, 0.04, 0.0],
        "rigid_0_position": [0.15, 0.02, 0.21],
        "rigid_0_quaternion": [0.0, 0.0, 0.0, 1.0],
        "rigid_0_velocity": [0.0, 0.0, 0.0],
        "rigid_0_angular_velocity": [0.0, 0.0, 0.0],
        "restitution": 0.35,
        "friction": 0.45,
    },

    "cylinder_ramp": {
        "fps": 30,
        "num_frames": 72,
        "active_objects": ["cylinder_0", "ramp", "floor"],
        "render_objects": ["cylinder_0", "ramp", "floor"],
        "physics_objects": ["cylinder_0", "ramp", "floor"],
        "objects": {
            "cylinder_0": {"type": "cylinder", "dynamic": True, "radius": 0.20, "height": 0.42, "mass": 0.9},
            "ramp": {"type": "box", "dynamic": False, "size": [1.55, 0.82, 0.10], "position": [-0.15, 0.0, 0.42], "quaternion": [0.0, 0.2164, 0.0, 0.9763]},
            "floor": {"type": "plane", "dynamic": False},
        },
        "cylinder_0_position": [-0.72, 0.0, 0.88],
        "cylinder_0_quaternion": [0.7071, 0.0, 0.0, 0.7071],
        "cylinder_0_velocity": [0.45, 0.0, -0.05],
        "cylinder_0_angular_velocity": [0.0, 5.0, 0.0],
        "restitution": 0.20,
        "friction": 0.55,
    },
}


CONTACT_PAIRS = {
    "two_ball_collision": [("ball_0", "ball_1")],
    "ball_drop": [("ball_0", "floor")],
    "rolling_occluder": [("ball_0", "occluder_box")],
    "ball_bounce_static_cube": [("ball_0", "floor"), ("ball_0", "occluder_box")],
    "sphere_hits_cuboid_occluded": [("ball_0", "rigid_0")],
    "cuboid_tip_occluded": [("rigid_0", "occluder_box"), ("rigid_0", "floor")],
    "cuboid_fall_occluded": [("rigid_0", "occluder_box"), ("rigid_0", "floor")],
    "wall_impact": [("ball_0", "wall")],
    "cuboid_drop": [("rigid_0", "floor")],
    "cuboid_tip": [("rigid_0", "floor")],
    "cube_slide": [("rigid_0", "floor")],
    "table_edge_fall": [("rigid_0", "table"), ("rigid_0", "floor")],
    "stacked_cuboids": [("rigid_0", "rigid_1"), ("rigid_1", "rigid_2"), ("rigid_0", "floor")],
    "rigid_push": [("ball_0", "rigid_0")],
    "cylinder_ramp": [("cylinder_0", "ramp"), ("cylinder_0", "floor")],
}


def deep_copy_dict(d):
    return json.loads(json.dumps(d))


def object_specs_from_config(config):
    explicit = config.get("objects")
    if isinstance(explicit, dict) and explicit:
        specs = {}
        for name, raw_spec in explicit.items():
            if not isinstance(name, str) or not isinstance(raw_spec, dict):
                continue
            spec = dict(raw_spec)
            object_type = str(spec.get("type", "box")).lower()
            spec["type"] = object_type
            spec["dynamic"] = bool(spec.get("dynamic", name.startswith(("ball_", "rigid_", "cylinder_"))))
            if config.get(f"{name}_size") is not None:
                spec["size"] = list(config[f"{name}_size"])
                spec.pop("half_extents", None)
            if config.get(f"{name}_radius") is not None:
                spec["radius"] = config[f"{name}_radius"]
            if config.get(f"{name}_height") is not None:
                spec["height"] = config[f"{name}_height"]
            if object_type in {"box", "cube", "cuboid", "mesh"} and "size" in spec:
                spec["size"] = [float(value) for value in spec["size"]]
                spec.setdefault("half_extents", [0.5 * float(value) for value in spec["size"]])
            if object_type in {"sphere", "ball"}:
                spec["radius"] = float(spec.get("radius", config.get("ball_radius", 0.25)))
            if object_type == "cylinder":
                spec["radius"] = float(spec.get("radius", 0.20))
                spec["height"] = float(spec.get("height", spec.get("length", 0.40)))
            if spec["dynamic"]:
                spec["mass"] = float(config.get(f"{name}_mass", spec.get("mass", config.get("rigid_mass", config.get("ball_mass", 1.0)))))
            specs[name] = spec
        return specs

    specs = {}
    radius = float(config.get("ball_radius", 0.25))
    mass = float(config.get("ball_mass", 1.0))
    for name in config.get("render_objects", []):
        if name.startswith("ball_"):
            specs[name] = {
                "type": "sphere",
                "dynamic": True,
                "radius": radius,
                "mass": float(config.get(f"{name}_mass", mass)),
            }
        elif name == "floor":
            specs[name] = {"type": "plane", "dynamic": False}
        elif name == "wall":
            half_extents = config.get("wall_half_extents", [0.05, 2.5, 1.0])
            specs[name] = {
                "type": "box",
                "dynamic": False,
                "half_extents": half_extents,
                "size": [2.0 * float(value) for value in half_extents],
                "position": config.get("wall_position", [0.0, 0.0, 0.0]),
            }
        elif name == "occluder_box":
            half_extents = config.get("occluder_half_extents", [0.6, 0.6, 0.6])
            specs[name] = {
                "type": "box",
                "dynamic": False,
                "half_extents": half_extents,
                "size": [2.0 * float(value) for value in half_extents],
                "position": config.get("occluder_position", [0.0, 0.0, 0.0]),
            }
        elif name.startswith("rigid_"):
            size = config.get(f"{name}_size", config.get("rigid_size", [0.4, 0.4, 0.4]))
            specs[name] = {
                "type": "box",
                "dynamic": True,
                "size": [float(value) for value in size],
                "half_extents": [0.5 * float(value) for value in size],
                "mass": float(config.get(f"{name}_mass", config.get("rigid_mass", 1.0))),
            }
    return specs


def initial_position(full_position, xy, height, radius):
    if full_position is not None:
        return list(full_position)
    return [float(xy[0]), float(xy[1]), float(radius) + float(height)]


def quat_xyzw_to_matrix(quat):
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


def box_min_corner_z(size, quat_xyzw):
    rotation = quat_xyzw_to_matrix(quat_xyzw)
    half = [0.5 * float(value) for value in size]
    min_z = float("inf")
    for sx in (-half[0], half[0]):
        for sy in (-half[1], half[1]):
            for sz in (-half[2], half[2]):
                z = rotation[2][0] * sx + rotation[2][1] * sy + rotation[2][2] * sz
                min_z = min(min_z, z)
    return min_z


def lift_box_position_to_floor(position, size, quat_xyzw, clearance=0.0):
    lifted = [float(value) for value in position]
    min_world_z = lifted[2] + box_min_corner_z(size, quat_xyzw)
    if min_world_z < clearance:
        lifted[2] += clearance - min_world_z
    return lifted


def apply_overrides(config, args):
    if args.ball_radius is not None:
        config["ball_radius"] = args.ball_radius
    if args.ball_mass is not None:
        config["ball_mass"] = args.ball_mass
    if args.restitution is not None:
        config["restitution"] = args.restitution
    if args.friction is not None:
        config["friction"] = args.friction
    if args.ball_0_velocity is not None:
        config["ball_0_velocity"] = list(args.ball_0_velocity)
    if args.ball_1_velocity is not None:
        config["ball_1_velocity"] = list(args.ball_1_velocity)

    radius = float(config.get("ball_radius", 0.25))
    if args.ball_0_position is not None or args.ball_0_xy is not None or args.ball_0_height is not None:
        xy = args.ball_0_xy if args.ball_0_xy is not None else config.get("ball_0_position", [0.0, 0.0, radius])[:2]
        height = args.ball_0_height if args.ball_0_height is not None else 0.0
        config["ball_0_position"] = initial_position(args.ball_0_position, xy, height, radius)
    if args.ball_1_position is not None or args.ball_1_xy is not None or args.ball_1_height is not None:
        xy = args.ball_1_xy if args.ball_1_xy is not None else config.get("ball_1_position", [1.0, 0.0, radius])[:2]
        height = args.ball_1_height if args.ball_1_height is not None else 0.0
        config["ball_1_position"] = initial_position(args.ball_1_position, xy, height, radius)

    if args.drop_height is not None:
        config["height"] = max(radius, args.drop_height)
    elif config.get("scenario") == "ball_drop" and args.ball_0_height is not None:
        config["height"] = max(radius, radius + args.ball_0_height)

    if args.wall_position is not None:
        config["wall_position"] = list(args.wall_position)
    if args.wall_half_extents is not None:
        config["wall_half_extents"] = list(args.wall_half_extents)
    if args.occluder_position is not None:
        config["occluder_position"] = list(args.occluder_position)
    if args.occluder_half_extents is not None:
        config["occluder_half_extents"] = list(args.occluder_half_extents)
    if args.rigid_size is not None:
        config["rigid_0_size"] = list(args.rigid_size)
    if args.rigid_mass is not None:
        config["rigid_0_mass"] = args.rigid_mass
    if args.rigid_position is not None:
        config["rigid_0_position"] = list(args.rigid_position)
    if args.rigid_quaternion is not None:
        config["rigid_0_quaternion"] = list(args.rigid_quaternion)
    if args.rigid_velocity is not None:
        config["rigid_0_velocity"] = list(args.rigid_velocity)
    if args.rigid_angular_velocity is not None:
        config["rigid_0_angular_velocity"] = list(args.rigid_angular_velocity)


def create_ball(radius, mass, position, color):
    collision = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
    visual = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color)
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
    )


def create_wall(position, half_extents):
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=[0.5, 0.5, 0.5, 1],
    )
    return p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
    )


def create_box(position, half_extents, color=[0.4, 0.4, 0.4, 1.0], mass=0.0, quaternion=None):
    collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )
    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=color,
    )
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
        baseOrientation=quaternion or [0.0, 0.0, 0.0, 1.0],
    )



def create_cylinder(position, radius, height, color=[0.4, 0.4, 0.4, 1.0], mass=0.0, quaternion=None):
    collision = p.createCollisionShape(p.GEOM_CYLINDER, radius=float(radius), height=float(height))
    visual = p.createVisualShape(
        p.GEOM_CYLINDER,
        radius=float(radius),
        length=float(height),
        rgbaColor=color,
    )
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
        baseOrientation=quaternion or [0.0, 0.0, 0.0, 1.0],
    )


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
    faces = [
        [0, 1, 4], [0, 4, 3],      # base
        [1, 2, 5], [1, 5, 4],      # tall back
        [0, 3, 5], [0, 5, 2],      # sloped face
        [0, 2, 1],                 # side
        [3, 4, 5],                 # side
    ]
    return vertices, faces


def table_mesh_vertices_faces(spec):
    top_size = spec.get("size", [1.6, 0.9, 0.10])
    top_height = float(spec.get("top_height", 0.58))
    top_thickness = float(spec.get("top_thickness", top_size[2] if len(top_size) > 2 else 0.10))
    leg_radius = float(spec.get("leg_radius", 0.045))
    leg_count = int(spec.get("leg_count", 4))
    top_center = [0.0, 0.0, top_height + 0.5 * top_thickness]
    parts = [box_mesh_vertices_faces(top_center, [top_size[0], top_size[1], top_thickness])]
    leg_size = [2.0 * leg_radius, 2.0 * leg_radius, top_height]
    if leg_count == 1:
        leg_centers = [[0.0, 0.0, 0.5 * top_height]]
    else:
        inset_x = max(0.0, 0.5 * float(top_size[0]) - 2.5 * leg_radius)
        inset_y = max(0.0, 0.5 * float(top_size[1]) - 2.5 * leg_radius)
        leg_centers = [[sx * inset_x, sy * inset_y, 0.5 * top_height] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    parts.extend(box_mesh_vertices_faces(center, leg_size) for center in leg_centers)
    return combine_mesh_parts(parts)


def create_mesh_body(position, quaternion, vertices, faces, color, mass=0.0):
    indices = [idx for face in faces for idx in face]
    collision = p.createCollisionShape(p.GEOM_MESH, vertices=vertices, indices=indices)
    visual = p.createVisualShape(p.GEOM_MESH, vertices=vertices, indices=indices, rgbaColor=color)
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
        baseOrientation=quaternion or [0.0, 0.0, 0.0, 1.0],
    )


def object_state(config, spec, name):
    position = list(config.get(f"{name}_position", spec.get("position", [0.0, 0.0, 0.0])))
    quaternion = list(config.get(f"{name}_quaternion", spec.get("quaternion", [0.0, 0.0, 0.0, 1.0])))
    velocity = list(config.get(f"{name}_velocity", spec.get("velocity", [0.0, 0.0, 0.0])))
    angular_velocity = list(config.get(f"{name}_angular_velocity", spec.get("angular_velocity", [0.0, 0.0, 0.0])))
    return position, quaternion, velocity, angular_velocity


def create_body_from_spec(name, spec, config):
    object_type = str(spec.get("collision_type", spec.get("type", "box"))).lower()
    position, quaternion, velocity, angular_velocity = object_state(config, spec, name)
    dynamic = bool(spec.get("dynamic", name.startswith(("ball_", "rigid_", "cylinder_"))))
    mass = float(spec.get("mass", 1.0)) if dynamic else 0.0
    color = [0.1, 0.75, 0.25, 1.0] if dynamic else [0.45, 0.45, 0.45, 1.0]

    if object_type in {"plane", "floor"}:
        body_id = p.loadURDF("plane.urdf")
        if position != [0.0, 0.0, 0.0] or quaternion != [0.0, 0.0, 0.0, 1.0]:
            p.resetBasePositionAndOrientation(body_id, position, quaternion)
        return body_id
    if object_type in {"sphere", "ball"}:
        body_id = create_ball(float(spec.get("radius", 0.25)), mass, position, color)
    elif object_type in {"cylinder"}:
        body_id = create_cylinder(position, float(spec.get("radius", 0.2)), float(spec.get("height", 0.4)), color, mass, quaternion)
    elif object_type in {"triangular_ramp", "ramp"}:
        vertices, faces = ramp_mesh_vertices_faces(spec.get("size", [1.5, 0.8, 0.35]))
        body_id = create_mesh_body(position, quaternion, vertices, faces, color, mass)
    elif object_type == "table":
        vertices, faces = table_mesh_vertices_faces(spec)
        body_id = create_mesh_body(position, quaternion, vertices, faces, color, mass)
    else:
        half_extents = spec.get("half_extents")
        if half_extents is None:
            size = spec.get("collision_size", spec.get("size", [0.4, 0.4, 0.4]))
            half_extents = [0.5 * float(value) for value in size]
        body_id = create_box(position, half_extents, color=color, mass=mass, quaternion=quaternion)

    if dynamic:
        p.resetBaseVelocity(body_id, linearVelocity=velocity, angularVelocity=angular_velocity)
    return body_id


def dynamic_bounds_ok(frames, dynamic_names, max_abs_xy=None, max_z=None):
    if (max_abs_xy is None or max_abs_xy <= 0) and (max_z is None or max_z <= 0):
        return True, None
    for frame in frames:
        frame_idx = frame.get("frame")
        objects = frame.get("objects", {})
        for name in dynamic_names:
            state = objects.get(name, {})
            pos = state.get("position")
            if pos is None:
                continue
            if max_abs_xy is not None and max_abs_xy > 0 and (abs(float(pos[0])) > max_abs_xy or abs(float(pos[1])) > max_abs_xy):
                return False, {"frame": frame_idx, "object": name, "position": pos, "reason": "xy_bound"}
            if max_z is not None and max_z > 0 and float(pos[2]) > max_z:
                return False, {"frame": frame_idx, "object": name, "position": pos, "reason": "z_bound"}
    return True, None


def simulate(config, out_dir, use_gui=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fps = config["fps"]
    num_frames = config["num_frames"]
    dt = 1.0 / fps

    mode = p.GUI if use_gui else p.DIRECT
    p.connect(mode)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(dt)
    p.setPhysicsEngineParameter(numSubSteps=4)

    object_ids = {}
    specs = object_specs_from_config(config)
    radius = config.get("ball_radius", 0.25)
    mass = config.get("ball_mass", 1.0)

    for name in config.get("physics_objects", config.get("render_objects", [])):
        spec = specs.get(name)
        if spec is None:
            continue
        if str(spec.get("type", "")).lower() in {"box", "cube", "cuboid"} and bool(spec.get("dynamic", False)):
            quaternion = config.get(f"{name}_quaternion", spec.get("quaternion", [0.0, 0.0, 0.0, 1.0]))
            position = lift_box_position_to_floor(
                config.get(f"{name}_position", spec.get("position", [0.0, 0.0, 0.5])),
                spec.get("size", [1.0, 1.0, 1.0]),
                quaternion,
            )
            config[f"{name}_position"] = position
        object_ids[name] = create_body_from_spec(name, spec, config)

    # Dynamics
    for name, body_id in object_ids.items():
        if bool(specs.get(name, {}).get("dynamic", name.startswith(("ball_", "rigid_", "cylinder_")))):
            p.changeDynamics(
                body_id,
                -1,
                restitution=config["restitution"],
                lateralFriction=config["friction"],
                rollingFriction=0.01,
                spinningFriction=0.01,
            )
        else:
            p.changeDynamics(
                body_id,
                -1,
                restitution=config["restitution"],
                lateralFriction=config["friction"],
                rollingFriction=0.0,
                spinningFriction=0.0,
            )

    if config.get("settle_before_start", config.get("scenario") == "rigid_push") and "rigid_0" in object_ids:
        saved_ball_state = None
        if "ball_0" in object_ids:
            saved_ball_state = (
                p.getBasePositionAndOrientation(object_ids["ball_0"]),
                p.getBaseVelocity(object_ids["ball_0"]),
            )
        for name, body_id in object_ids.items():
            if bool(specs.get(name, {}).get("dynamic", name.startswith(("ball_", "rigid_", "cylinder_")))):
                p.resetBaseVelocity(body_id, linearVelocity=[0.0, 0.0, 0.0], angularVelocity=[0.0, 0.0, 0.0])
        for _ in range(int(config.get("settle_steps", 30))):
            p.stepSimulation()
        p.resetBaseVelocity(object_ids["rigid_0"], linearVelocity=[0.0, 0.0, 0.0], angularVelocity=[0.0, 0.0, 0.0])
        if saved_ball_state is not None:
            (ball_pos, ball_quat), (ball_vel, ball_ang) = saved_ball_state
            p.resetBasePositionAndOrientation(object_ids["ball_0"], ball_pos, ball_quat)
            p.resetBaseVelocity(object_ids["ball_0"], linearVelocity=ball_vel, angularVelocity=ball_ang)

    # Camera position adjustment
    if use_gui:
        p.resetDebugVisualizerCamera(
            cameraDistance=5,
            cameraYaw=0,
            cameraPitch=-35,
            cameraTargetPosition=[0.5, 0.0, 0.5],
            )

    frames = []
    first_contact_frame = None

    for frame_idx in range(num_frames):
        p.stepSimulation()

        frame_data = {"frame": frame_idx, "objects": {}, "contacts": []}

        for name, body_id in object_ids.items():
            pos, quat = p.getBasePositionAndOrientation(body_id)
            vel, ang = p.getBaseVelocity(body_id)

            frame_data["objects"][name] = {
                "position": list(pos),
                "quaternion": list(quat),  # PyBullet xyzw
                "linear_velocity": list(vel),
                "angular_velocity": list(ang),
            }

        # Contact logging
        contact_pairs = config.get("contact_pairs", CONTACT_PAIRS.get(config["scenario"], []))

        for a_name, b_name in contact_pairs:
            if a_name not in object_ids or b_name not in object_ids:
                continue

            contacts = p.getContactPoints(object_ids[a_name], object_ids[b_name])

            if contacts:
                frame_data["contacts"].append([a_name, b_name])

                if first_contact_frame is None:
                    first_contact_frame = frame_idx

        frames.append(frame_data)

        if use_gui:
            time.sleep(dt)

    object_properties = {
        "ball_radius": radius,
        "ball_mass": mass,
        "restitution": config["restitution"],
        "friction": config["friction"],
    }
    if "wall_half_extents" in config:
        object_properties["wall_half_extents"] = config["wall_half_extents"]
    if "occluder_half_extents" in config:
        object_properties["occluder_box_half_extents"] = config["occluder_half_extents"]
    for name, spec in object_specs_from_config(config).items():
        if "size" in spec:
            object_properties[f"{name}_size"] = spec.get("size")
        if "radius" in spec:
            object_properties[f"{name}_radius"] = spec.get("radius")
        if "height" in spec:
            object_properties[f"{name}_height"] = spec.get("height")
        if spec.get("dynamic"):
            object_properties[f"{name}_mass"] = spec.get("mass")

    dynamic_names = [name for name, spec in object_specs_from_config(config).items() if bool(spec.get("dynamic", name.startswith(("ball_", "rigid_", "cylinder_"))))]
    bounds_ok, bounds_failure = dynamic_bounds_ok(
        frames,
        dynamic_names,
        config.get("max_dynamic_abs_xy"),
        config.get("max_dynamic_z"),
    )
    if not bounds_ok:
        p.disconnect()
        raise RuntimeError(f"Dynamic object left training bounds: {bounds_failure}")

    metadata = {
        "scenario": config["scenario"],
        "fps": fps,
        "num_frames": num_frames,
        "active_objects": config["active_objects"],
        "render_objects": config["render_objects"],
        "physics_objects": config["physics_objects"],
        "objects": object_specs_from_config(config),
        "ball_radius": radius,
        "ball_radii": {name: radius for name in config["physics_objects"] if name.startswith("ball_")},
        "ball_mass": mass,
        "object_properties": object_properties,
        "first_contact_frame": first_contact_frame,
        "collision_frame": first_contact_frame,
        "training_bounds": {
            "max_dynamic_abs_xy": config.get("max_dynamic_abs_xy"),
            "max_dynamic_z": config.get("max_dynamic_z"),
            "ok": bounds_ok,
        },
        "frames": frames,
    }

    with open(out_dir / "physics_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved: {out_dir / 'physics_metadata.json'}")
    print(f"Scenario: {config['scenario']}")
    print(f"First contact frame: {first_contact_frame}")

    p.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=list(SCENARIO_DEFAULTS.keys()))
    parser.add_argument("--scenario-config", type=Path, help="JSON file whose fields override the selected scenario defaults.")
    parser.add_argument("--out", default=None)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--ball-radius", type=float)
    parser.add_argument("--ball-mass", type=float)
    parser.add_argument("--restitution", type=float)
    parser.add_argument("--friction", type=float)
    parser.add_argument("--ball-0-xy", type=float, nargs=2)
    parser.add_argument("--ball-1-xy", type=float, nargs=2)
    parser.add_argument("--ball-0-height", type=float)
    parser.add_argument("--ball-1-height", type=float)
    parser.add_argument("--ball-0-position", type=float, nargs=3)
    parser.add_argument("--ball-1-position", type=float, nargs=3)
    parser.add_argument("--ball-0-velocity", type=float, nargs=3)
    parser.add_argument("--ball-1-velocity", type=float, nargs=3)
    parser.add_argument("--drop-height", type=float)
    parser.add_argument("--wall-position", type=float, nargs=3)
    parser.add_argument("--wall-half-extents", type=float, nargs=3)
    parser.add_argument("--occluder-position", type=float, nargs=3)
    parser.add_argument("--occluder-half-extents", type=float, nargs=3)
    parser.add_argument("--rigid-size", type=float, nargs=3)
    parser.add_argument("--rigid-mass", type=float)
    parser.add_argument("--rigid-position", type=float, nargs=3)
    parser.add_argument("--rigid-quaternion", type=float, nargs=4)
    parser.add_argument("--rigid-velocity", type=float, nargs=3)
    parser.add_argument("--rigid-angular-velocity", type=float, nargs=3)
    parser.add_argument("--max-dynamic-abs-xy", type=float)
    parser.add_argument("--max-dynamic-z", type=float)
    args = parser.parse_args()

    random.seed(args.seed)

    config = deep_copy_dict(SCENARIO_DEFAULTS[args.scenario])
    config["scenario"] = args.scenario
    if args.scenario_config is not None:
        with args.scenario_config.expanduser().open("r") as f:
            override = json.load(f)
        config.update(override)
        config.setdefault("scenario", args.scenario)
    if args.fps is not None:
        config["fps"] = args.fps
    if args.num_frames is not None:
        config["num_frames"] = args.num_frames
    apply_overrides(config, args)
    if args.max_dynamic_abs_xy is not None:
        config["max_dynamic_abs_xy"] = args.max_dynamic_abs_xy
    if args.max_dynamic_z is not None:
        config["max_dynamic_z"] = args.max_dynamic_z

    out_dir = args.out or f"outputs/{args.scenario}_test"
    simulate(config, out_dir, use_gui=args.gui)


if __name__ == "__main__":
    main()