#!/usr/bin/env python3
"""Build physics object specs for GLB assets with simple collision proxies.

This helper is intentionally conservative: it renders the real mesh but emits a
box collision proxy by default. HUMOTO object YAML files often contain a
``weight`` field; values greater than 20 are treated as grams, otherwise kg.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="GLB/OBJ mesh asset to render.")
    parser.add_argument("--name", default="asset_0", help="Object name to use in physics metadata.")
    parser.add_argument("--yaml", type=Path, help="Optional HUMOTO YAML sidecar containing name/weight.")
    parser.add_argument("--dynamic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mesh-scale", type=float, default=1.0)
    parser.add_argument("--mass", type=float, help="Mass in kg. Overrides YAML weight if provided.")
    parser.add_argument(
        "--weight-unit",
        choices=("auto", "kg", "g"),
        default="auto",
        help="Unit for YAML weight. auto treats values >20 as grams, otherwise kg.",
    )
    parser.add_argument("--collision-type", choices=("box", "sphere", "cylinder"), default="box")
    parser.add_argument("--position", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--quaternion", type=float, nargs=4, default=[0.0, 0.0, 0.0, 1.0])
    parser.add_argument("--velocity", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--angular-velocity", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--output", type=Path, help="Write the spec JSON here instead of stdout.")
    return parser.parse_args()


def read_simple_yaml(path: Path | None) -> dict[str, object]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, object] = {}
    for line in path.read_text().splitlines():
        match = re.match(r"^\s*([A-Za-z0-9_\-]+)\s*:\s*(.*?)\s*$", line)
        if not match:
            continue
        key, value = match.groups()
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path.expanduser(), force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [mesh.copy() for mesh in loaded.dump(concatenate=False) if isinstance(mesh, trimesh.Trimesh)]
        return trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh()
    return loaded.copy()


def weight_to_kg(value: object | None, unit: str) -> tuple[float | None, str | None]:
    if value is None:
        return None, None
    weight = float(value)
    if unit == "kg":
        return weight, "kg"
    if unit == "g":
        return weight / 1000.0, "g"
    if weight > 20.0:
        return weight / 1000.0, "auto:g"
    return weight, "auto:kg"


def main() -> None:
    args = parse_args()
    mesh_path = args.mesh.expanduser().resolve()
    mesh = load_mesh(mesh_path)
    if len(mesh.vertices) == 0:
        raise ValueError(f"Mesh has no vertices: {mesh_path}")
    mesh.apply_scale(float(args.mesh_scale))
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    size = (bounds[1] - bounds[0]).astype(float)
    center = bounds.mean(axis=0).astype(float)
    yaml_data = read_simple_yaml(args.yaml.expanduser().resolve() if args.yaml else None)
    yaml_mass, weight_unit = weight_to_kg(yaml_data.get("weight"), args.weight_unit)
    mass = float(args.mass if args.mass is not None else (yaml_mass if yaml_mass is not None else 1.0))
    bbox_volume = float(np.prod(np.maximum(size, 1e-8)))
    mesh_volume = float(abs(mesh.volume)) if bool(getattr(mesh, "is_watertight", False)) else None
    volume = mesh_volume if mesh_volume and np.isfinite(mesh_volume) and mesh_volume > 0 else bbox_volume
    sx, sy, sz = (float(v) for v in size)
    inertia_diag = [
        mass * (sy * sy + sz * sz) / 12.0,
        mass * (sx * sx + sz * sz) / 12.0,
        mass * (sx * sx + sy * sy) / 12.0,
    ]
    spec = {
        args.name: {
            "type": "mesh",
            "dynamic": bool(args.dynamic),
            "mesh_path": str(mesh_path),
            "mesh_scale": float(args.mesh_scale),
            "mass": mass,
            "position": [float(v) for v in args.position],
            "quaternion": [float(v) for v in args.quaternion],
            "velocity": [float(v) for v in args.velocity],
            "angular_velocity": [float(v) for v in args.angular_velocity],
            "collision_type": args.collision_type,
            "collision_size": [float(v) for v in size],
            "size": [float(v) for v in size],
            "asset_metadata": {
                "source_yaml": str(args.yaml.expanduser().resolve()) if args.yaml else None,
                "yaml_weight_unit_assumption": weight_unit,
                "bbox_center_local": [float(v) for v in center],
                "bbox_volume": bbox_volume,
                "mesh_volume": mesh_volume,
                "density_kg_per_m3": mass / max(volume, 1e-8),
                "uniform_box_inertia_diagonal": inertia_diag,
            },
        }
    }
    payload = json.dumps(spec, indent=2)
    if args.output:
        args.output.expanduser().write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
