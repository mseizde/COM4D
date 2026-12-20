#!/usr/bin/env python3
"""Generate a Kubric-GSO asset curriculum through COM4D's physics pipeline.

Kubric is used only as a GSO asset source/downloader. COM4D's existing
PyBullet + Blender scripts generate trajectories, RGB frames, masks, and raw
``physics_metadata.json`` folders. This avoids requiring Docker/Apptainer and
avoids Kubric's Blender/OpenEXR postprocess path, which is brittle with the
local Blender 3.6 install.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any



PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
RUN_ONE = SCRIPT_DIR / "run_physics_pipeline.py"
DEFAULT_RAW_ROOT = Path(
    os.environ.get(
        "KUBRIC_GSO_RAW_ROOT",
        str(PROJECT_ROOT.parent / "datasets/processed/physics/raw_kubric_gso_300_v1"),
    )
)
DEFAULT_GSO_MANIFEST = "gs://kubric-public/assets/GSO/GSO.json"
DEFAULT_BLENDER = Path(os.environ.get("BLENDER_BIN", "blender"))
from fit_physics_camera import fit_camera

CURRICULUM = (
    ("free_fall", 100),
    ("occlusion", 100),
    ("table_edge", 50),
    ("support_contact", 50),
)

PREFERRED_CATEGORY_KEYWORDS = (
    "bottle", "can", "cup", "mug", "bowl", "box", "fruit", "pan", "tray",
)
EXCLUDED_CATEGORY_KEYWORDS = (
    "action figure", "android", "bag", "car seat", "figure", "hat",
    "headphones", "keyboard", "lego", "media cases", "mouse", "shoe",
    "stuffed", "toy",
)

REFERENCE_OCCLUSION_EXTENT = 0.54


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def cli_float(value: float) -> str:
    text = f"{float(value):.17f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


@dataclass(frozen=True)
class ScenarioSpec:
    label: str
    count: int
    start_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--gso-manifest", default=DEFAULT_GSO_MANIFEST)
    parser.add_argument("--asset-cache-dir", type=Path, help="Defaults to <output-root>/_kubric_asset_cache.")
    parser.add_argument("--num-frames", type=int, default=48)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--render-timeout",
        type=float,
        default=0.0,
        help="Maximum seconds to allow each Blender render subprocess to run. Use 0 to disable.",
    )
    parser.add_argument("--engine", choices=("CYCLES", "BLENDER_EEVEE"), default="BLENDER_EEVEE")
    parser.add_argument("--camera-distance", type=float, default=2.35, help="Closer default framing than COM4D cuboid scenes.")
    parser.add_argument("--occlusion-camera-distance-range", type=float, nargs=2, default=[2.25, 2.85], metavar=("MIN", "MAX"), help="Sample occlusion camera distance so the occluder does not dominate the view.")
    parser.add_argument("--occlusion-camera-height-range", type=float, nargs=2, default=[0.30, 0.85], metavar=("MIN", "MAX"))
    parser.add_argument("--occlusion-low-camera-height-range", type=float, nargs=2, default=[0.12, 0.38], metavar=("MIN", "MAX"), help="Low occlusion camera height band used for most samples.")
    parser.add_argument("--occlusion-low-camera-prob", type=float, default=0.70, help="Probability of sampling occlusion camera height from the low band.")
    parser.add_argument("--occlusion-camera-azimuth-range", type=float, nargs=2, default=[-25.0, 25.0], metavar=("MIN", "MAX"))
    parser.add_argument("--camera-focal-length", type=float, default=55.0)
    parser.add_argument("--restitution-range", type=float, nargs=2, default=[0.25, 0.50], metavar=("MIN", "MAX"), help="Sample per-sequence restitution uniformly from this range.")
    parser.add_argument("--lateral-friction", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, default=1, help="Reserved for future parallel generation; currently sequential.")
    parser.add_argument("--blender-bin", default=str(DEFAULT_BLENDER))
    parser.add_argument("--device", choices=("AUTO", "CPU", "GPU"), default="CPU")
    parser.add_argument("--export-canonical-meshes", action="store_true", help="Export per-object GLBs from Blender; disabled by default for textured GSO OBJ stability.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--focused-v2", action="store_true", help="Fit a fixed camera after simulation, use diverse static colors, and simplify the table support.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Generate only the first N planned samples; 0 means full curriculum.")
    parser.add_argument("--scenarios", nargs="+", choices=[label for label, _ in CURRICULUM], help="Optional subset of curriculum labels.")
    parser.add_argument("--max-assets", type=int, default=0)
    parser.add_argument("--auto-frame-margin", action="store_true", default=True, help="Rerender samples farther out when dynamic masks touch image borders.")
    parser.add_argument("--no-auto-frame-margin", dest="auto_frame_margin", action="store_false")
    parser.add_argument("--frame-margin-px", type=int, default=0)
    parser.add_argument("--max-frame-retries", type=int, default=3)
    parser.add_argument("--max-occlusion-resample-retries", type=int, default=4, help="Resample occlusion trajectories that do not show visible-to-occluded masks.")
    parser.add_argument("--max-focus-resample-retries", type=int, default=19, help="Resample focused scenes that remain too small or leave the frame.")
    parser.add_argument("--min-focused-asset-coverage", type=float, default=0.05, help="Minimum median amodal image fraction for each focused asset.")
    parser.add_argument(
        "--min-focused-first-frame-coverage",
        type=float,
        default=0.005,
        help="Early one-frame screening threshold; full-sequence median coverage still uses --min-focused-asset-coverage.",
    )
    parser.add_argument("--camera-distance-step", type=float, default=0.35)
    parser.add_argument("--max-camera-distance", type=float, default=5.0)
    parser.add_argument("--asset-id-file", type=Path, help="Optional newline-delimited allow-list of GSO asset IDs.")
    parser.add_argument("--asset-history-root", type=Path, action="append", default=[], help="Additional raw output root(s) to scan so earlier GSO assets are avoided across runs.")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)


def require_kubric():
    try:
        import kubric as kb
    except ImportError as exc:
        raise SystemExit(
            "Kubric is not importable. Set PYTHONPATH to your Kubric checkout "
            "after cloning google-research/kubric and installing its Python dependencies."
        ) from exc
    return kb


def curriculum_specs() -> list[ScenarioSpec]:
    specs, start = [], 0
    for label, count in CURRICULUM:
        specs.append(ScenarioSpec(label, count, start))
        start += count
    return specs


def read_asset_allow_list(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {line.strip() for line in path.expanduser().read_text().splitlines() if line.strip() and not line.startswith("#")}


def asset_row_text(row: Any) -> str:
    data = row.to_dict() if hasattr(row, "to_dict") else (row if isinstance(row, dict) else {})
    return " ".join(str(value).lower() for value in data.values())


def filtered_asset_ids(asset_source: Any, allow_list: set[str] | None, max_assets: int) -> list[str]:
    all_ids = list(getattr(asset_source, "all_asset_ids", [])) or list(getattr(asset_source, "_assets", {}).keys())
    if allow_list is not None:
        ids = [asset_id for asset_id in all_ids if asset_id in allow_list]
    else:
        db = getattr(asset_source, "db", None)
        ids = []
        for asset_id in all_ids:
            text = asset_id.lower()
            if db is not None:
                try:
                    text += " " + asset_row_text(db.loc[asset_id])
                except Exception:
                    pass
            if any(word in text for word in EXCLUDED_CATEGORY_KEYWORDS):
                continue
            if any(word in text for word in PREFERRED_CATEGORY_KEYWORDS):
                ids.append(asset_id)
        if not ids:
            ids = all_ids
    ids = sorted(set(ids))
    return ids[:max_assets] if max_assets > 0 else ids


def make_asset_source(kb: Any, manifest: str, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    return kb.AssetSource.from_manifest(manifest, scratch_dir=str(cache_dir))


def mesh_bounds(obj: Any) -> tuple[list[float], list[float]]:
    bounds = getattr(obj, "bounds", [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
    mins = [float(value) for value in bounds[0]]
    maxs = [float(value) for value in bounds[1]]
    return mins, maxs


def object_size(obj: Any, scale: float) -> list[float]:
    mins, maxs = mesh_bounds(obj)
    return [max((hi - lo) * scale, 0.025) for lo, hi in zip(mins, maxs)]


def choose_asset(
    asset_source: Any,
    asset_ids: list[str],
    rng: random.Random,
    target_extent=(0.28, 0.55),
    min_face_ratio: float = 0.0,
    usage_counts: dict[str, int] | None = None,
) -> tuple[str, str, float, list[float], float]:
    return choose_asset_with_usage(asset_source, asset_ids, rng, target_extent, min_face_ratio, usage_counts)


def asset_family(asset_id: str) -> str:
    """Coarse visual category used to avoid near-identical GSO variants."""
    text = asset_id.lower().replace("_", " ").replace("-", " ")
    rules = (
        ("ink_cartridge", ("cartridge", "toner")),
        ("footwear", ("shoe", "loafer", "boot", "oxford", "bahama", "sandal", "sneaker")),
        ("bowl", ("bowl",)),
        ("toy_blocks", ("wagon", "blocks", "block")),
        ("animal", ("rhino", "animal", "bird", "dog", "cat")),
        ("confectionery", ("candy", "chocolate", "butterfinger")),
        ("kitchen_tool", ("opener", "spatula", "ladle", "whisk")),
        ("drinkware", ("mug", "tumbler", "goblet", "glass")),
        ("container", ("bottle", "can", "jar", "tin")),
        ("box", ("box", "carton", "case")),
    )
    for family, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return family
    # Unknown names remain separate rather than being grouped speculatively.
    return text


def choose_asset_with_usage(
    asset_source: Any,
    asset_ids: list[str],
    rng: random.Random,
    target_extent=(0.28, 0.55),
    min_face_ratio: float = 0.0,
    usage_counts: dict[str, int] | None = None,
) -> tuple[str, str, float, list[float], float]:
    usage_counts = usage_counts if usage_counts is not None else {}
    attempted: set[str] = set()
    for _ in range(min(20, len(asset_ids))):
        options = [asset_id for asset_id in asset_ids if asset_id not in attempted]
        if not options:
            break
        if usage_counts:
            unused = [asset_id for asset_id in options if usage_counts.get(asset_id, 0) == 0]
            candidates = unused or options
            family_counts = Counter({
                asset_family(candidate): sum(
                    count for used_id, count in usage_counts.items()
                    if asset_family(used_id) == asset_family(candidate)
                )
                for candidate in candidates
            })
            min_family_use = min(family_counts.values())
            candidates = [candidate for candidate in candidates if family_counts[asset_family(candidate)] == min_family_use]
            min_asset_use = min(usage_counts.get(candidate, 0) for candidate in candidates)
            candidates = [candidate for candidate in candidates if usage_counts.get(candidate, 0) == min_asset_use]
            asset_id = rng.choice(candidates)
        else:
            asset_id = rng.choice(options)
        attempted.add(asset_id)
        obj = asset_source.create(asset_id=asset_id, name="asset_tmp")
        mins, maxs = mesh_bounds(obj)
        extents = sorted((hi - lo for lo, hi in zip(mins, maxs)), reverse=True)
        if extents[1] >= min_face_ratio * max(extents[0], 1e-6):
            break
    else:
        raise ValueError(f"Could not find an asset with second-largest extent >= {min_face_ratio} of largest")
    max_extent = max((hi - lo) for lo, hi in zip(mins, maxs))
    scale = rng.uniform(*target_extent) / max(max_extent, 1e-6)
    mesh_path = Path(str(getattr(obj, "render_filename", ""))).expanduser()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"GSO render mesh not found for {asset_id}: {mesh_path}")
    mass = rng.uniform(0.25, 1.6)
    usage_counts[asset_id] = usage_counts.get(asset_id, 0) + 1
    return asset_id, str(mesh_path.resolve()), float(scale), object_size(obj, scale), mass


def asset_usage_from_roots(roots: list[Path]) -> dict[str, int]:
    usage: dict[str, int] = {}
    seen_configs: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("scenario_config.json"):
            resolved = path.resolve()
            if resolved in seen_configs:
                continue
            seen_configs.add(resolved)
            try:
                config = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for spec in config.get("objects", {}).values():
                asset_id = spec.get("asset_metadata", {}).get("asset_id")
                if asset_id:
                    usage[asset_id] = usage.get(asset_id, 0) + 1
    return usage


def quat_from_euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> list[float]:
    rx, ry, rz = (math.radians(value) * 0.5 for value in (rx_deg, ry_deg, rz_deg))
    sx, cx = math.sin(rx), math.cos(rx)
    sy, cy = math.sin(ry), math.cos(ry)
    sz, cz = math.sin(rz), math.cos(rz)
    return [
        float(sx * cy * cz + cx * sy * sz),
        float(cx * sy * cz - sx * cy * sz),
        float(cx * cy * sz + sx * sy * cz),
        float(cx * cy * cz - sx * sy * sz),
    ]


def asset_spec(name: str, asset: tuple[str, str, float, list[float], float], dynamic: bool = True) -> dict[str, Any]:
    asset_id, mesh_path, scale, size, mass = asset
    return {
        "type": "mesh",
        "dynamic": dynamic,
        "mesh_path": mesh_path,
        "mesh_scale": scale,
        "mass": mass,
        "collision_type": "box",
        "collision_size": size,
        "size": size,
        "asset_metadata": {"source": "kubric_gso", "asset_id": asset_id},
    }


def scenario_config(label: str, asset_source: Any, asset_ids: list[str], rng: random.Random, focused_v2: bool = False, usage_counts: dict[str, int] | None = None) -> tuple[str, dict[str, Any]]:
    floor = {"type": "plane", "dynamic": False}
    if label == "free_fall":
        a0 = choose_asset(asset_source, asset_ids, rng, target_extent=(0.42, 0.66) if focused_v2 else (0.28, 0.55), usage_counts=usage_counts)
        start_x = rng.uniform(-0.25, 0.25)
        start_y = rng.uniform(-0.12, 0.12)
        original_height = rng.uniform(0.82, 1.18)
        return "cuboid_drop", {
            "active_objects": ["asset_0", "floor"],
            "render_objects": ["asset_0", "floor"],
            "physics_objects": ["asset_0", "floor"],
            "objects": {"asset_0": asset_spec("asset_0", a0), "floor": floor},
            "asset_0_position": [start_x, start_y, original_height * rng.uniform(0.65, 0.85) if focused_v2 else original_height],
            "asset_0_quaternion": quat_from_euler_xyz(rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(0, 360)),
            "asset_0_velocity": [rng.uniform(-0.25, 0.25), rng.uniform(-0.08, 0.08), 0.0],
            "asset_0_angular_velocity": [rng.uniform(-2.5, 2.5) for _ in range(3)],
        }
    if label == "occlusion":
        a0 = choose_asset(
            asset_source,
            asset_ids,
            rng,
            target_extent=(0.56, 0.78) if focused_v2 else (0.34, 0.58),
            min_face_ratio=0.35 if focused_v2 else 0.0,
            usage_counts=usage_counts,
        )
        object_extent = max(a0[3])
        object_scale = clamp(object_extent / REFERENCE_OCCLUSION_EXTENT, 0.65, 1.15)
        occluder_size = (
            clamp(0.41 * object_scale, 0.28, 0.52),
            clamp(0.12 * object_scale, 0.10, 0.15),
            clamp(0.48 * object_scale, 0.34, 0.56),
        )
        occluder_center = (0.0, -clamp(0.58 * math.sqrt(object_scale), 0.48, 0.66), 0.5 * occluder_size[2])
        occluder_half_width = 0.5 * occluder_size[0]
        occluder_half_height = 0.5 * occluder_size[2]
        object_half_width = 0.5 * max(a0[3][0], a0[3][1])
        object_half_height = 0.5 * a0[3][2]
        arc_base_z = object_half_height + rng.uniform(0.05 * object_extent, 0.18 * object_extent)
        vertical_arc_radius = max(
            occluder_half_width + object_half_width + rng.uniform(0.35 * object_extent, 0.90 * object_extent),
            occluder_half_height + object_half_height + rng.uniform(0.45 * object_extent, 1.00 * object_extent),
        )
        vertical_arc_angle = rng.uniform(math.radians(8.0), math.radians(172.0))
        spawn_x = vertical_arc_radius * math.cos(vertical_arc_angle)
        spawn_y = occluder_center[1] + rng.uniform(max(0.38, 0.90 * object_extent), max(0.72, 1.80 * object_extent))
        spawn_z = arc_base_z + vertical_arc_radius * math.sin(vertical_arc_angle)
        target_z_pad = min(0.08, 0.15 * object_extent)
        target_z_min = object_half_height + target_z_pad
        target_z_max = max(target_z_min + 0.04, occluder_center[2] + occluder_half_height - target_z_pad)
        hidden_target = (
            occluder_center[0] + rng.uniform(-0.80 * occluder_half_width, 0.80 * occluder_half_width),
            occluder_center[1] + rng.uniform(max(0.38, 0.90 * object_extent), max(0.62, 1.45 * object_extent)),
            rng.uniform(target_z_min, target_z_max),
        )
        direction = (hidden_target[0] - spawn_x, hidden_target[1] - spawn_y, hidden_target[2] - spawn_z)
        direction_norm = max(math.sqrt(sum(value * value for value in direction)), 1e-6)
        speed_scale = clamp(0.75 + 0.25 * object_scale, 0.85, 1.08)
        speed = rng.uniform(1.60, 2.45) * speed_scale
        velocity = tuple(value / direction_norm * speed for value in direction)
        return "cuboid_fall_occluded", {
            "active_objects": ["asset_0", "occluder_box", "floor"],
            "render_objects": ["asset_0", "occluder_box", "floor"],
            "physics_objects": ["asset_0", "occluder_box", "floor"],
            "objects": {
                "asset_0": asset_spec("asset_0", a0),
                "occluder_box": {"type": "box", "dynamic": False, "size": [float(value) for value in occluder_size], "position": [float(value) for value in occluder_center]},
                "floor": floor,
            },
            "asset_0_position": [float(spawn_x), float(spawn_y), float(spawn_z)],
            "asset_0_velocity": [float(velocity[0]), float(velocity[1]), float(velocity[2])],
            "asset_0_angular_velocity": [rng.uniform(-0.75, 0.75) for _ in range(3)],
            "occlusion_path": {
                "vertical_arc_radius": float(vertical_arc_radius),
                "vertical_arc_angle_degrees": float(math.degrees(vertical_arc_angle)),
                "arc_base_z": float(arc_base_z),
                "hidden_target": [float(value) for value in hidden_target],
                "speed": float(speed),
                "object_extent": float(object_extent),
                "object_scale": float(object_scale),
                "speed_scale": float(speed_scale),
            },
            "occlusion_size_scaling": {
                "reference_extent": float(REFERENCE_OCCLUSION_EXTENT),
                "object_extent": float(object_extent),
                "object_scale": float(object_scale),
                "camera_distance_scale": float(clamp(0.62 + 0.38 * object_scale, 0.84, 1.08)),
            },
        }
    if label == "table_edge":
        a0 = choose_asset(asset_source, asset_ids, rng, target_extent=(0.50, 0.72) if focused_v2 else (0.28, 0.46), usage_counts=usage_counts)
        size = a0[3]
        table_top_z = 0.68
        start_x = rng.uniform(0.15, 0.23) if focused_v2 else rng.uniform(0.50, 0.64)
        start_y = rng.uniform(-0.18, 0.18)
        return "table_edge_fall", {
            "active_objects": ["asset_0", "table", "floor"],
            "render_objects": ["asset_0", "table", "floor"],
            "physics_objects": ["asset_0", "table", "floor"],
            "objects": {
                "asset_0": asset_spec("asset_0", a0),
                "table": ({"type": "box", "dynamic": False, "size": [0.70, 0.60, 0.68], "position": [0.0, 0.0, 0.34]} if focused_v2 else {"type": "table", "dynamic": False, "size": [1.60, 0.92, 0.10], "position": [0.0, 0.0, 0.0], "top_height": 0.58, "top_thickness": 0.10, "leg_radius": 0.045, "leg_count": 4}),
                "floor": floor,
            },
            "asset_0_position": [start_x, start_y, table_top_z + 0.5 * size[2] + rng.uniform(0.00, 0.04 if focused_v2 else 0.08)],
            "asset_0_velocity": [rng.uniform(0.90, 1.50), rng.uniform(-0.24, 0.24), rng.uniform(-0.04, 0.10)],
            "asset_0_angular_velocity": [rng.uniform(-0.9, 0.9), rng.uniform(0.5, 2.2), rng.uniform(-1.0, 1.0)],
            "camera_target": [start_x + 0.28, 0.35 * start_y, 0.62],
        }
    if label == "support_contact":
        a0 = choose_asset(asset_source, asset_ids, rng, target_extent=(0.42, 0.60) if focused_v2 else (0.34, 0.54), usage_counts=usage_counts)
        a1 = choose_asset(asset_source, asset_ids, rng, target_extent=(0.46, 0.60) if focused_v2 else (0.26, 0.42), min_face_ratio=0.45 if focused_v2 else 0.0, usage_counts=usage_counts)
        base_x = rng.uniform(-0.04, 0.04)
        base_y = rng.uniform(-0.04, 0.04)
        top_x = base_x + rng.uniform(0.04, 0.18)
        top_y = base_y + rng.uniform(-0.10, 0.10)
        top_z = a0[3][2] + 0.5 * a1[3][2] + rng.uniform(0.04, 0.18)
        target_z = clamp(0.5 * (0.5 * a0[3][2] + top_z), 0.28, 0.72)
        return "stacked_cuboids", {
            "active_objects": ["asset_0", "asset_1", "floor"],
            "render_objects": ["asset_0", "asset_1", "floor"],
            "physics_objects": ["asset_0", "asset_1", "floor"],
            "objects": {"asset_0": asset_spec("asset_0", a0), "asset_1": asset_spec("asset_1", a1), "floor": floor},
            "asset_0_position": [base_x, base_y, 0.5 * a0[3][2] + rng.uniform(0.00, 0.03)],
            "asset_0_velocity": [rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(-0.02, 0.03)],
            "asset_0_angular_velocity": [rng.uniform(-0.25, 0.25) for _ in range(3)],
            "asset_1_position": [top_x, top_y, top_z],
            "asset_1_velocity": [rng.uniform(-0.18, 0.22), rng.uniform(-0.14, 0.14), rng.uniform(-0.28, 0.04)],
            "asset_1_angular_velocity": [rng.uniform(-1.1, 1.1) for _ in range(3)],
            "camera_target": [0.5 * (base_x + top_x), 0.5 * (base_y + top_y), target_z],
            "settle_before_start": True,
            "settle_steps": rng.randint(8, 24),
        }
    raise ValueError(label)


def raw_sample_complete(sample_dir: Path, num_frames: int) -> bool:
    final_frame = f"frame_{max(0, int(num_frames) - 1):04d}.png"
    if not (sample_dir / "physics_metadata.json").is_file():
        return False
    if not (sample_dir / "render_rgb" / final_frame).is_file():
        return False
    asset_mask_dirs = sorted(sample_dir.glob("masks/asset_*"))
    if not asset_mask_dirs:
        return False
    return all((mask_dir / final_frame).is_file() for mask_dir in asset_mask_dirs)


def sample_range(rng: random.Random, values: list[float]) -> float:
    lo, hi = sorted(float(value) for value in values)
    return rng.uniform(lo, hi)


def mask_bbox_and_count(mask_path: Path) -> tuple[tuple[int, int, int, int] | None, int, tuple[int, int]]:
    from PIL import Image
    image = Image.open(mask_path).convert("L").point(lambda value: 255 if value > 127 else 0)
    bbox = image.getbbox()
    count = 0 if bbox is None else sum(1 for value in image.getdata() if value)
    return bbox, count, image.size


def dynamic_masks_touch_border(sample_dir: Path, margin_px: int) -> bool:
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return False
    for mask_dir in sorted(sample_dir.glob("masks/asset_*")):
        mask_path = mask_dir / "frame_0000.png"
        if not mask_path.exists():
            return True
        bbox, _, size = mask_bbox_and_count(mask_path)
        if bbox is None:
            return True
        min_x, min_y, max_x_exclusive, max_y_exclusive = bbox
        width, height = size
        if min_x <= margin_px or min_y <= margin_px or max_x_exclusive >= width - margin_px or max_y_exclusive >= height - margin_px:
            return True
    return False


def focused_mask_quality(sample_dir: Path, cfg: dict, num_frames: int) -> tuple[bool, float]:
    """Check full-frame amodal coverage for finite objects; report smallest asset median."""
    import numpy as np
    from PIL import Image
    names = [name for name in cfg['render_objects'] if cfg['objects'][name].get('type') != 'plane']
    areas: dict[str, list[float]] = {name: [] for name in names}
    framed = True
    for name in names:
        for idx in range(num_frames):
            path = sample_dir / 'masks_amodal' / name / f'frame_{idx:04d}.png'
            if not path.is_file():
                return False, 0.0
            mask = np.asarray(Image.open(path).convert('L')) > 127
            area = float(mask.mean())
            areas[name].append(area)
            if area == 0 or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                framed = False
    asset_medians = [float(np.median(values)) for name, values in areas.items() if name.startswith('asset_')]
    return framed, min(asset_medians) if asset_medians else 0.0


def occlusion_masks_have_transition(sample_dir: Path) -> bool:
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return True
    visible_paths = sorted((sample_dir / "masks" / "asset_0").glob("frame_*.png"))
    amodal_paths = sorted((sample_dir / "masks_amodal" / "asset_0").glob("frame_*.png"))
    if not visible_paths or len(visible_paths) != len(amodal_paths):
        return False
    visible_counts = []
    visible_ratios = []
    for visible_path, amodal_path in zip(visible_paths, amodal_paths):
        _, visible_count, _ = mask_bbox_and_count(visible_path)
        _, amodal_count, _ = mask_bbox_and_count(amodal_path)
        visible_counts.append(visible_count)
        visible_ratios.append(visible_count / amodal_count if amodal_count > 0 else 0.0)
    first_window = max(1, len(visible_ratios) // 4)
    has_initial_visible = max(visible_counts[:first_window]) >= 80 and max(visible_ratios[:first_window]) >= 0.25
    later_ratios = visible_ratios[first_window:] or visible_ratios
    has_later_occlusion = min(later_ratios) <= 0.65
    return has_initial_visible and has_later_occlusion


def run_pipeline_once(args: argparse.Namespace, sample_dir: Path, scenario: str, cfg_path: Path, sample_idx: int, label: str, restitution: float, camera_distance: float, camera_height: float | None, camera_azimuth: float | None, camera_target: list[float] | None = None, frame_limit: int | None = None, skip_render: bool = False, skip_simulation: bool = False) -> None:
    cmd = [
        sys.executable, str(RUN_ONE),
        "--output-dir", str(sample_dir),
        "--blender-bin", args.blender_bin,
        "--scenario", scenario,
        "--scenario-config", str(cfg_path),
        "--num-frames", str(args.num_frames),
        "--fps", str(args.fps),
        "--seed", str(args.seed + sample_idx),
        "--resolution", str(args.resolution),
        "--samples", str(args.samples),
        "--render-timeout", cli_float(args.render_timeout),
        "--engine", args.engine,
        "--restitution", cli_float(restitution),
        "--lateral-friction", cli_float(args.lateral_friction),
        "--camera-distance", cli_float(camera_distance),
        "--camera-focal-length", cli_float(args.camera_focal_length),
        "--device", args.device,
        "--blender-threads", "1",
        "--write-amodal-masks",
        "--random-view",
        "--view-seed", str(args.seed + sample_idx),
        "--max-dynamic-abs-xy", "2.25",
        "--max-dynamic-z", "2.5",
    ]
    if camera_target is not None:
        cmd.append("--camera-target")
        cmd.extend(cli_float(value) for value in camera_target)
    if camera_height is not None:
        cmd.extend(["--camera-height", cli_float(camera_height)])
    if camera_azimuth is not None:
        cmd.extend(["--camera-azimuth", cli_float(camera_azimuth)])
    if frame_limit is not None:
        cmd.extend(["--frame-limit", str(frame_limit)])
    if args.focused_v2:
        cmd.append("--diverse-colors")
    if skip_render:
        cmd.append("--skip-render")
    if skip_simulation:
        cmd.append("--skip-simulation")
    if not args.export_canonical_meshes:
        cmd.append("--skip-canonical-meshes")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(var, "1")
    subprocess.run(cmd, check=True, env=env)


def run_sample(args: argparse.Namespace, asset_source: Any, asset_ids: list[str], label: str, sample_idx: int, usage_counts: dict[str, int]) -> None:
    sample_name = f"{label}_{sample_idx:06d}"
    sample_dir = args.output_root / sample_name
    if sample_dir.exists() and args.overwrite:
        shutil.rmtree(sample_dir)
    if args.skip_existing and raw_sample_complete(sample_dir, args.num_frames):
        if not args.focused_v2:
            return
        existing_cfg = json.loads((sample_dir / "scenario_config.json").read_text())
        framed, coverage = focused_mask_quality(sample_dir, existing_cfg, args.num_frames)
        if framed and coverage >= args.min_focused_asset_coverage and (label != "occlusion" or occlusion_masks_have_transition(sample_dir)):
            return
    sample_dir.mkdir(parents=True, exist_ok=True)
    resample_attempts = (max(1, int(args.max_focus_resample_retries) + 1) if args.focused_v2 else max(1, int(args.max_occlusion_resample_retries) + 1) if label == "occlusion" else 1)
    for resample_attempt in range(resample_attempts):
        if resample_attempt > 0:
            shutil.rmtree(sample_dir)
            sample_dir.mkdir(parents=True, exist_ok=True)
            print(f"Resampling {sample_name} occlusion trajectory after failed visibility/occlusion check", flush=True)
        rng = random.Random(args.seed + sample_idx + 1009 * resample_attempt)
        pending_usage = usage_counts.copy()
        scenario, cfg = scenario_config(label, asset_source, asset_ids, rng, args.focused_v2, pending_usage)
        restitution = sample_range(rng, args.restitution_range)
        cfg["restitution"] = restitution
        cfg["friction"] = float(args.lateral_friction)
        cfg_path = sample_dir / "scenario_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        camera_target = cfg.get("camera_target")
        if label == "occlusion":
            distance_scale = float(cfg.get("occlusion_size_scaling", {}).get("camera_distance_scale", 1.0))
            camera_distance = sample_range(rng, args.occlusion_camera_distance_range) * distance_scale
            height_range = args.occlusion_low_camera_height_range if rng.random() < float(args.occlusion_low_camera_prob) else args.occlusion_camera_height_range
            camera_height = sample_range(rng, height_range) * distance_scale
            camera_azimuth = sample_range(rng, args.occlusion_camera_azimuth_range)
        elif label == "table_edge":
            camera_distance = rng.uniform(2.90, 3.35)
            camera_height = rng.uniform(0.52, 0.88)
            camera_azimuth = rng.uniform(-45.0, 135.0)
        elif label == "support_contact":
            camera_distance = rng.uniform(2.15, 2.65)
            camera_height = rng.uniform(0.38, 0.75)
            camera_azimuth = rng.uniform(-28.0, 28.0)
        else:
            camera_distance = args.camera_distance
            camera_height = None
            camera_azimuth = None
        if args.focused_v2:
            run_pipeline_once(args, sample_dir, scenario, cfg_path, sample_idx, label, restitution,
                              camera_distance, camera_height, camera_azimuth, camera_target, skip_render=True)
            metadata = json.loads((sample_dir / "physics_metadata.json").read_text())
            if camera_azimuth is None:
                camera_azimuth = random.Random(args.seed + sample_idx).uniform(0.0, 360.0)
            camera_height = camera_height if camera_height is not None else (0.32 if label == "free_fall" else 0.45)
            if label == "occlusion":
                camera_height = min(camera_height, 0.40)
            camera_target, camera_distance = fit_camera(metadata, camera_azimuth, camera_height, args.camera_focal_length)
            print(f"Focused camera {sample_name}: target={camera_target}, distance={camera_distance:.3f}, height={camera_height:.3f}", flush=True)
            run_pipeline_once(args, sample_dir, scenario, cfg_path, sample_idx, label, restitution,
                              camera_distance, camera_height, camera_azimuth, camera_target, frame_limit=1, skip_simulation=True)
            early_framed, early_coverage = focused_mask_quality(sample_dir, cfg, 1)
            if not early_framed or early_coverage < args.min_focused_first_frame_coverage:
                print(f"Rejecting {sample_name} before full render: first-frame coverage {100*early_coverage:.2f}%, framed={early_framed}", flush=True)
                continue
            run_pipeline_once(args, sample_dir, scenario, cfg_path, sample_idx, label, restitution,
                              camera_distance, camera_height, camera_azimuth, camera_target, skip_simulation=True)
        elif args.auto_frame_margin:
            attempts = max(1, int(args.max_frame_retries) + 1)
            for attempt in range(attempts):
                run_pipeline_once(args, sample_dir, scenario, cfg_path, sample_idx, label, restitution, camera_distance, camera_height, camera_azimuth, camera_target, frame_limit=1)
                if not dynamic_masks_touch_border(sample_dir, int(args.frame_margin_px)):
                    break
                next_distance = min(float(args.max_camera_distance), camera_distance + float(args.camera_distance_step))
                if next_distance <= camera_distance + 1e-6:
                    break
                camera_distance = next_distance
                print(f"Re-rendering {sample_name} frame 0 with camera_distance={camera_distance:.3f} after border-touching first-frame mask", flush=True)
        if not args.focused_v2:
            run_pipeline_once(args, sample_dir, scenario, cfg_path, sample_idx, label, restitution, camera_distance, camera_height, camera_azimuth, camera_target)
        framed, coverage = focused_mask_quality(sample_dir, cfg, args.num_frames) if args.focused_v2 else (True, 0.0)
        if args.focused_v2:
            print(f"{sample_name}: minimum median asset coverage {100*coverage:.2f}%, all finite objects framed={framed}", flush=True)
        if framed and (not args.focused_v2 or coverage >= args.min_focused_asset_coverage) and (label != "occlusion" or occlusion_masks_have_transition(sample_dir)):
            usage_counts.clear()
            usage_counts.update(pending_usage)
            return
    if args.focused_v2:
        raise RuntimeError(f"{sample_name} failed full-sequence framing or occlusion checks after {resample_attempts} attempt(s)")
    print(f"Warning: {sample_name} did not satisfy occlusion transition check after {resample_attempts} attempt(s)", flush=True)


def main() -> None:
    args = parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    args.asset_cache_dir = (args.asset_cache_dir or (args.output_root / "_kubric_asset_cache")).expanduser().resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    kb = require_kubric()
    asset_source = make_asset_source(kb, args.gso_manifest, args.asset_cache_dir)
    asset_ids = filtered_asset_ids(asset_source, read_asset_allow_list(args.asset_id_file), args.max_assets)
    if not asset_ids:
        raise SystemExit("No GSO assets passed the configured filter.")
    usage_counts = asset_usage_from_roots([args.output_root, *[root.expanduser().resolve() for root in args.asset_history_root]])
    planned = [(spec.label, spec.start_index + i) for spec in curriculum_specs() for i in range(spec.count)]
    if args.scenarios:
        allowed = set(args.scenarios)
        planned = [(label, idx) for label, idx in planned if label in allowed]
    if args.limit > 0:
        planned = planned[:args.limit]
    print(f"Output root: {args.output_root}")
    print(f"Using {len(asset_ids)} filtered GSO assets")
    print(f"Avoiding {sum(1 for asset_id in usage_counts if asset_id in asset_ids)} previously used GSO assets when unused choices remain")
    print(f"Planned samples: {len(planned)}")
    if args.dry_run:
        for label, idx in planned[:20]:
            print(f"{label}_{idx:06d}")
        return
    for n, (label, idx) in enumerate(planned, start=1):
        print(f"[{n:03d}/{len(planned):03d}] {label}_{idx:06d}", flush=True)
        run_sample(args, asset_source, asset_ids, label, idx, usage_counts)


if __name__ == "__main__":
    main()
