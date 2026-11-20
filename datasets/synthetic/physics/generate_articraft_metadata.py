#!/usr/bin/env python3
"""Convert one visual URDF to a fixed-base, joint-driven physics_metadata.json.

The resulting sequence uses the existing physics Blender renderer and preprocessor.
Motion is prescribed kinematics; no contact dynamics are claimed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def vec(value: str | None, default: tuple[float, ...]) -> np.ndarray:
    result = np.fromstring(value, sep=" ") if value else np.asarray(default, dtype=float)
    if result.shape != (len(default),) or not np.isfinite(result).all():
        raise ValueError(f"Invalid vector: {value!r}")
    return result


def origin(element: ET.Element | None) -> np.ndarray:
    transform = np.eye(4)
    if element is not None:
        transform[:3, :3] = Rotation.from_euler("xyz", vec(element.get("rpy"), (0, 0, 0))).as_matrix()
        transform[:3, 3] = vec(element.get("xyz"), (0, 0, 0))
    return transform


def geometry(node: ET.Element, urdf_dir: Path, named_colors: dict[str, np.ndarray]) -> trimesh.Trimesh:
    shape = node.find("geometry")
    if shape is None:
        raise ValueError("Visual has no geometry")
    mesh_node = shape.find("mesh")
    if mesh_node is not None:
        filename = mesh_node.get("filename") or mesh_node.get("url")
        if not filename or filename.startswith("package://"):
            raise ValueError(f"Unresolved mesh path: {filename}")
        path = (urdf_dir / filename).resolve()
        if not path.is_relative_to(urdf_dir.resolve()) or not path.is_file():
            raise ValueError(f"Missing or out-of-tree mesh: {filename}")
        loaded = trimesh.load(path, force="scene", process=False)
        pieces = [m for m in loaded.dump(concatenate=False) if isinstance(m, trimesh.Trimesh)]
        if not pieces:
            raise ValueError(f"Empty mesh: {filename}")
        result = trimesh.util.concatenate(pieces)
        result.apply_scale(vec(mesh_node.get("scale"), (1, 1, 1)))
    elif (box := shape.find("box")) is not None:
        result = trimesh.creation.box(extents=vec(box.get("size"), (1, 1, 1)))
    elif (cylinder := shape.find("cylinder")) is not None:
        result = trimesh.creation.cylinder(radius=float(cylinder.get("radius")), height=float(cylinder.get("length")))
    elif (sphere := shape.find("sphere")) is not None:
        result = trimesh.creation.icosphere(radius=float(sphere.get("radius")))
    else:
        raise ValueError("Unsupported visual geometry")
    result.apply_transform(origin(node.find("origin")))
    if len(result.faces) == 0 or not np.isfinite(result.vertices).all():
        raise ValueError("Empty or non-finite visual geometry")
    material = node.find("material")
    if material is not None:
        color = material.find("color")
        rgba = vec(color.get("rgba"), (1, 1, 1, 1)) if color is not None else named_colors.get(material.get("name"))
        if rgba is not None:
            if np.any((rgba < 0) | (rgba > 1)):
                raise ValueError(f"Invalid visual color: {rgba}")
            result.visual.vertex_colors = np.tile(np.rint(rgba * 255).astype(np.uint8), (len(result.vertices), 1))
    return result


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")


TRAJECTORY_TYPES = (
    "single_sweep", "coordinated", "sequential", "partial", "reversal", "static_prefix",
)


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def build(
    urdf: Path,
    output: Path,
    frames: int,
    joint_name: str | None,
    trajectory_type: str = "single_sweep",
    trajectory_seed: int = 0,
    max_active_joints: int = 4,
    joint_range_margin: float = 0.05,
) -> None:
    if frames < 2:
        raise ValueError("At least two frames are required")
    root = ET.parse(urdf).getroot()
    if root.tag != "robot":
        raise ValueError("Expected a URDF robot element")
    named_colors = {}
    for material in root.findall("material"):
        color = material.find("color")
        if material.get("name") and color is not None:
            named_colors[material.get("name")] = vec(color.get("rgba"), (1, 1, 1, 1))
    links = {node.get("name"): node for node in root.findall("link")}
    joints = {node.get("name"): node for node in root.findall("joint")}
    children = {node.find("child").get("link") for node in joints.values()}
    roots = set(links) - children
    if len(roots) != 1:
        raise ValueError(f"Expected one root link, found {sorted(roots)}")
    movable_names = [
        name for name, node in joints.items()
        if node.get("type") in {"revolute", "prismatic", "continuous"}
    ]
    driven = joint_name or (movable_names[0] if movable_names else None)
    if driven not in joints:
        raise ValueError("No movable joint found")
    if trajectory_type not in TRAJECTORY_TYPES:
        raise ValueError(f"Unknown trajectory type {trajectory_type!r}; choose from {TRAJECTORY_TYPES}")
    if max_active_joints < 1 or not 0.0 <= joint_range_margin < 0.5:
        raise ValueError("max_active_joints must be positive and joint_range_margin must be in [0, 0.5)")
    movable = {}
    for name in movable_names:
        node = joints[name]
        kind = node.get("type")
        limit = node.find("limit")
        if kind == "continuous":
            lower, upper = -math.pi / 2, math.pi / 2
        elif limit is None or limit.get("lower") is None or limit.get("upper") is None:
            raise ValueError(f"Joint {name} has no usable limits")
        else:
            lower, upper = float(limit.get("lower")), float(limit.get("upper"))
        if not math.isfinite(lower + upper) or lower >= upper:
            raise ValueError(f"Invalid limits for {name}")
        axis = vec(node.find("axis").get("xyz") if node.find("axis") is not None else None, (1, 0, 0))
        if np.linalg.norm(axis) < 1e-8:
            raise ValueError(f"Zero joint axis for {name}")
        axis /= np.linalg.norm(axis)
        span = upper - lower
        safe_lower = lower + joint_range_margin * span
        safe_upper = upper - joint_range_margin * span
        movable[name] = {
            "type": kind, "lower": lower, "upper": upper,
            "safe_lower": safe_lower, "safe_upper": safe_upper, "axis": axis,
        }
    edges = {}
    for name, node in joints.items():
        parent = node.find("parent").get("link")
        child = node.find("child").get("link")
        if parent not in links or child not in links:
            raise ValueError(f"Broken joint link reference: {name}")
        edges.setdefault(parent, []).append((name, child, node))
    order, incoming = [], {}
    def visit(link: str) -> None:
        if link in order:
            raise ValueError("Cyclic URDF joints")
        order.append(link)
        for name, child, node in edges.get(link, []):
            incoming[child] = (link, name, node)
            visit(child)
    visit(next(iter(roots)))
    if len(order) != len(links):
        raise ValueError("Disconnected URDF links")
    output.mkdir(parents=True, exist_ok=True)
    mesh_dir = output / "link_meshes"
    mesh_dir.mkdir(exist_ok=True)
    specs = {}
    names = {}
    fallback_colors = [
        [0.35, 0.42, 0.50, 1.0], [0.90, 0.43, 0.18, 1.0],
        [0.16, 0.59, 0.66, 1.0], [0.76, 0.62, 0.22, 1.0],
        [0.52, 0.44, 0.68, 1.0], [0.39, 0.65, 0.35, 1.0],
    ]
    for link in order:
        visual_nodes = links[link].findall("visual")
        visuals = [geometry(v, urdf.parent, named_colors) for v in visual_nodes]
        if not visuals:
            continue
        name = f"link_{safe_name(link)}"
        if name in specs:
            raise ValueError(f"Duplicate sanitized link name: {name}")
        mesh = trimesh.util.concatenate(visuals)
        path = mesh_dir / f"{name}.glb"
        mesh.export(path)
        names[link] = name
        specs[name] = {"type": "mesh", "dynamic": True, "mesh_path": str(path.resolve()),
                       "parent_object_id": urdf.parent.name, "urdf_link_name": link,
                       "blender_mesh_axis_correction_degrees": -90,
                       "parent_link_name": incoming[link][0] if link in incoming else None,
                       "joint_name": incoming[link][1] if link in incoming else None}
        has_urdf_color = any(v.find("material/color") is not None or
                             (v.find("material") is not None and v.find("material").get("name") in named_colors)
                             for v in visual_nodes)
        if has_urdf_color:
            specs[name]["use_vertex_colors"] = True
        else:
            specs[name]["color"] = fallback_colors[(len(specs) - 1) % len(fallback_colors)]
    if not specs:
        raise ValueError("URDF has no visual links")
    rows = []
    rng = np.random.default_rng(trajectory_seed)
    active_candidates = [driven] + [name for name in movable_names if name != driven]
    if trajectory_type in {"single_sweep", "reversal"}:
        active_names = active_candidates[:1]
    else:
        active_names = active_candidates[:max_active_joints]
    rest_values = {
        name: float(np.clip(0.0, spec["safe_lower"], spec["safe_upper"]))
        for name, spec in movable.items()
    }
    targets = {
        name: float(rng.uniform(spec["safe_lower"], spec["safe_upper"]))
        for name, spec in movable.items()
    }

    def joint_values(phase: float) -> dict[str, float]:
        values = dict(rest_values)
        motion_phase = phase
        if trajectory_type == "static_prefix":
            if phase <= 0.2:
                return values
            motion_phase = (phase - 0.2) / 0.8
        for active_index, name in enumerate(active_names):
            spec = movable[name]
            low, high = spec["safe_lower"], spec["safe_upper"]
            center, half = 0.5 * (low + high), 0.5 * (high - low)
            if trajectory_type in {"single_sweep", "static_prefix"}:
                wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * motion_phase)
                values[name] = low + (high - low) * wave
            elif trajectory_type == "coordinated":
                values[name] = center + 0.9 * half * math.sin(
                    2.0 * math.pi * motion_phase + active_index * math.pi / max(len(active_names), 1)
                )
            elif trajectory_type == "partial":
                values[name] = rest_values[name] + 0.25 * half * math.sin(
                    2.0 * math.pi * motion_phase + active_index * math.pi / 3.0
                )
            elif trajectory_type == "reversal":
                if motion_phase < 0.4:
                    alpha = _smoothstep(motion_phase / 0.4)
                    values[name] = rest_values[name] + alpha * (targets[name] - rest_values[name])
                elif motion_phase < 0.7:
                    alpha = _smoothstep((motion_phase - 0.4) / 0.3)
                    middle = 0.5 * (rest_values[name] + targets[name])
                    values[name] = targets[name] + alpha * (middle - targets[name])
                else:
                    alpha = _smoothstep((motion_phase - 0.7) / 0.3)
                    middle = 0.5 * (rest_values[name] + targets[name])
                    values[name] = middle + alpha * (targets[name] - middle)
            elif trajectory_type == "sequential":
                segment = min(int(motion_phase * len(active_names)), len(active_names) - 1)
                if active_index < segment:
                    values[name] = targets[name]
                elif active_index == segment:
                    local = motion_phase * len(active_names) - segment
                    alpha = _smoothstep(local)
                    values[name] = rest_values[name] + alpha * (targets[name] - rest_values[name])
            values[name] = float(np.clip(values[name], low, high))
        return values

    for i in range(frames):
        phase = i / (frames - 1)
        frame_joint_values = joint_values(phase)
        poses = {order[0]: np.eye(4)}
        for link in order[1:]:
            parent, name, node = incoming[link]
            motion = np.eye(4)
            if name in movable:
                spec = movable[name]
                q = frame_joint_values[name]
                if spec["type"] == "prismatic":
                    motion[:3, 3] = spec["axis"] * q
                else:
                    motion[:3, :3] = Rotation.from_rotvec(spec["axis"] * q).as_matrix()
            poses[link] = poses[parent] @ origin(node.find("origin")) @ motion
        objects = {}
        for link, name in names.items():
            pose = poses[link]
            objects[name] = {"position": pose[:3, 3].tolist(),
                             "quaternion": Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()}
        rows.append({"frame": i, "time": i / 24.0, "objects": objects,
                     "joint_positions": frame_joint_values})
    for i, row in enumerate(rows):
        previous = rows[max(0, i - 1)]["objects"]
        following = rows[min(frames - 1, i + 1)]["objects"]
        dt = (min(frames - 1, i + 1) - max(0, i - 1)) / 24.0
        for name, state in row["objects"].items():
            state["linear_velocity"] = ((np.asarray(following[name]["position"]) - np.asarray(previous[name]["position"])) / dt).tolist()
            q0 = Rotation.from_quat(previous[name]["quaternion"])
            q1 = Rotation.from_quat(following[name]["quaternion"])
            state["angular_velocity"] = ((q1 * q0.inv()).as_rotvec() / dt).tolist()
        previous_joints = rows[max(0, i - 1)]["joint_positions"]
        following_joints = rows[min(frames - 1, i + 1)]["joint_positions"]
        row["joint_velocities"] = {
            name: float((following_joints[name] - previous_joints[name]) / dt)
            for name in movable
        }
    joint_specs = {}
    for name, spec in movable.items():
        node = joints[name]
        joint_specs[name] = {
            "type": spec["type"],
            "parent_link": node.find("parent").get("link"),
            "child_link": node.find("child").get("link"),
            "axis": spec["axis"].tolist(),
            "limits": [spec["lower"], spec["upper"]],
            "safe_limits": [spec["safe_lower"], spec["safe_upper"]],
        }
    data = {"scenario": "articraft_joint_drive", "source_urdf": str(urdf.resolve()),
            "parent_object_id": urdf.parent.name, "driven_joint": driven,
            "joint_type": movable[driven]["type"],
            "joint_limits": [movable[driven]["lower"], movable[driven]["upper"]],
            "joints": joint_specs, "active_joints": active_names,
            "trajectory_type": trajectory_type, "trajectory_seed": trajectory_seed,
            "objects": specs, "render_objects": list(specs), "frames": rows, "fps": 24,
            "trajectory_source": "prescribed_kinematic", "num_frames": frames}
    (output / "physics_metadata.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--joint")
    parser.add_argument("--trajectory-type", choices=TRAJECTORY_TYPES, default="single_sweep")
    parser.add_argument("--trajectory-seed", type=int, default=0)
    parser.add_argument("--max-active-joints", type=int, default=4)
    parser.add_argument("--joint-range-margin", type=float, default=0.05)
    args = parser.parse_args()
    build(args.urdf.resolve(), args.output.resolve(), args.frames, args.joint,
          args.trajectory_type, args.trajectory_seed, args.max_active_joints,
          args.joint_range_margin)
