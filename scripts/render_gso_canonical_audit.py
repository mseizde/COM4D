#!/usr/bin/env python3
"""Render local-frame contact sheets for GSO assets used by processed physics data.

The processed root is the source of truth: only assets referenced by its
``metadata/*/physics_metadata.json`` files are included. Source GSO meshes are
rotated with the same Z-up-to-Y-up basis used by
``migrate_physics_zup_to_yup.py`` before rendering, so the sheets show the
coordinates consumed by the migrated training manifests.

The output is restart-safe. Existing sheets are skipped unless ``--overwrite``
is passed, and existing human decisions are preserved when the inventory is
refreshed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.render_utils import render_single_view


ZUP_TO_YUP = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)
ALLOWED_STATUSES = (
    "unreviewed",
    "accepted",
    "ambiguous",
    "bad",
)
ALLOWED_SYMMETRIES = (
    "C1",
    "C2_y",
    "C4_y",
    "C6_y",
    "C_inf_y",
    "D2_xyz",
    "D_inf_y",
    "SO3",
)
STATUS_ALIASES = {"reviewed": "accepted", "rotate": "accepted", "rotationally_symmetric": "accepted"}
SYMMETRY_ALIASES = {
    "unknown": "C1",
    "none": "C1",
    "y-axis": "C_inf_y",
    "continuous_yaw": "C_inf_y",
    "180-about-y-axis": "C2_y",
    "yaw_2fold": "C2_y",
    "yaw_4fold": "C4_y",
    "60-degrees-about-y-axis": "C6_y",
    "cuboid": "D2_xyz",
    "180-about-any-axis": "D_inf_y",
    "full_so3": "SO3",
}
VIEWS = (
    ("FRONT  camera at +Z", 0.0, 10.0),
    ("BACK  camera at -Z", 180.0, 10.0),
    ("RIGHT  camera at +X", 90.0, 10.0),
    ("LEFT  camera at -X", -90.0, 10.0),
    ("TOP  camera at +Y", 0.0, 82.0),
    ("PERSPECTIVE", 35.0, 28.0),
)


@dataclass
class AssetRecord:
    asset_id: str
    mesh_path: Path
    sequences: set[str]
    mesh_paths: set[str]


def discover_used_assets(processed_root: Path) -> dict[str, AssetRecord]:
    """Return unique GSO assets referenced by processed sequence metadata."""
    records: dict[str, AssetRecord] = {}
    metadata_paths = sorted(processed_root.glob("metadata/*/physics_metadata.json"))
    if not metadata_paths:
        raise FileNotFoundError(
            f"No metadata/*/physics_metadata.json files found under {processed_root}"
        )
    for metadata_path in metadata_paths:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        sequence = metadata_path.parent.name
        objects = payload.get("objects", {})
        if not isinstance(objects, dict):
            continue
        for specification in objects.values():
            if not isinstance(specification, dict):
                continue
            asset_metadata = specification.get("asset_metadata", {}) or {}
            if asset_metadata.get("source") != "kubric_gso":
                continue
            asset_id = str(asset_metadata.get("asset_id", "")).strip()
            mesh_text = str(specification.get("mesh_path", "")).strip()
            if not asset_id or not mesh_text:
                continue
            mesh_path = Path(mesh_text).expanduser().resolve()
            record = records.get(asset_id)
            if record is None:
                record = AssetRecord(asset_id, mesh_path, set(), set())
                records[asset_id] = record
            record.sequences.add(sequence)
            record.mesh_paths.add(str(mesh_path))
    if not records:
        raise ValueError(f"No kubric_gso objects found below {processed_root}")
    return records


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "asset"


def _as_scene(value: trimesh.Trimesh | trimesh.Scene) -> trimesh.Scene:
    if isinstance(value, trimesh.Scene):
        return value.copy()
    if isinstance(value, trimesh.Trimesh):
        return trimesh.Scene(value.copy())
    raise TypeError(f"Unsupported mesh type: {type(value)!r}")


def load_training_basis_scene(
    mesh_path: Path, semantic_rotation_xyz_degrees: list[float] | None = None
) -> trimesh.Scene:
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    scene = _as_scene(trimesh.load(mesh_path, process=False, maintain_order=True))
    basis = np.eye(4, dtype=np.float64)
    basis[:3, :3] = ZUP_TO_YUP
    scene.apply_transform(basis)
    if semantic_rotation_xyz_degrees is not None:
        from scipy.spatial.transform import Rotation
        semantic = np.eye(4, dtype=np.float64)
        semantic[:3, :3] = Rotation.from_euler(
            "xyz", semantic_rotation_xyz_degrees, degrees=True
        ).as_matrix()
        scene.apply_transform(semantic)
    return scene


def _colored_geometry(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
    # Vertex colors are compatible with pyrender's smooth primitives; face
    # colors plus smooth normals raise "Cannot use face colors with a smooth mesh".
    mesh.visual.vertex_colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def _arrow(origin: np.ndarray, direction: np.ndarray, length: float, color: tuple[int, int, int, int]) -> list[trimesh.Trimesh]:
    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    shaft_length = length * 0.78
    radius = max(length * 0.018, 1e-5)
    shaft = trimesh.creation.cylinder(radius=radius, height=shaft_length, sections=16)
    shaft.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction))
    shaft.apply_translation(origin + direction * shaft_length * 0.5)
    tip = trimesh.creation.cone(radius=radius * 2.4, height=length - shaft_length, sections=16)
    tip.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction))
    tip.apply_translation(origin + direction * (shaft_length + (length - shaft_length) * 0.5))
    return [_colored_geometry(shaft, color), _colored_geometry(tip, color)]


def decorate_scene(scene: trimesh.Scene) -> tuple[trimesh.Scene, np.ndarray, float]:
    decorated = scene.copy()
    bounds = np.asarray(scene.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Mesh has invalid or empty bounds")
    center = bounds.mean(axis=0)
    extents = np.maximum(bounds[1] - bounds[0], 1e-6)
    extent = float(extents.max())

    ground_size = extent * 2.4
    ground_thickness = max(extent * 0.008, 1e-5)
    ground = trimesh.creation.box(extents=[ground_size, ground_thickness, ground_size])
    ground.apply_translation([center[0], bounds[0, 1] - ground_thickness * 0.65, center[2]])
    decorated.add_geometry(_colored_geometry(ground, (205, 205, 205, 255)), node_name="ground")

    # Keep the axis origin meaningful: this is the transformed asset-local origin.
    origin = np.zeros(3, dtype=np.float64)
    axis_length = extent * 0.62
    for label, direction, color in (
        ("axis_x", [1, 0, 0], (230, 45, 45, 255)),
        ("axis_y", [0, 1, 0], (45, 180, 75, 255)),
        ("axis_z", [0, 0, 1], (45, 90, 230, 255)),
    ):
        for index, geometry in enumerate(_arrow(origin, np.asarray(direction), axis_length, color)):
            decorated.add_geometry(geometry, node_name=f"{label}_{index}")
    return decorated, center, extent


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_contact_sheet(
    mesh_path: Path,
    asset_id: str,
    output_path: Path,
    tile_size: int,
    semantic_rotation_xyz_degrees: list[float] | None = None,
) -> None:
    scene, center, extent = decorate_scene(
        load_training_basis_scene(mesh_path, semantic_rotation_xyz_degrees)
    )
    radius = max(extent * 2.75, 1e-3)
    znear = max(radius - extent * 2.0, 1e-3)
    zfar = radius + extent * 4.0
    title_height = max(80, tile_size // 5)
    tile_title_height = max(34, tile_size // 11)
    canvas = Image.new("RGB", (tile_size * 3, title_height + (tile_size + tile_title_height) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 8), asset_id, fill="black", font=_font(max(18, tile_size // 15)))
    draw.text(
        (16, title_height // 2),
        "Training basis: +Y up | axes: +X red, +Y green, +Z blue | gray plane: lowest Y",
        fill=(35, 35, 35),
        font=_font(max(13, tile_size // 25)),
    )
    for index, (label, azimuth, elevation) in enumerate(VIEWS):
        image = render_single_view(
            scene,
            azimuth=azimuth,
            elevation=elevation,
            radius=radius,
            image_size=(tile_size, tile_size),
            fov=42.0,
            light_intensity=5.0,
            num_env_lights=3,
            env_light_intensity=2.0,
            znear=znear,
            zfar=zfar,
            return_type="pil",
            bg_color=(1.0, 1.0, 1.0, 1.0),
            target=center,
        ).convert("RGB")
        column, row = index % 3, index // 3
        x = column * tile_size
        y = title_height + row * (tile_size + tile_title_height)
        canvas.paste(image, (x, y))
        label_draw = ImageDraw.Draw(canvas)
        label_draw.text(
            (x + 10, y + tile_size + 5), label,
            fill="black", font=_font(max(13, tile_size // 24)),
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    canvas.save(temporary, format="PNG")
    temporary.replace(output_path)


def load_decisions(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Decision file must contain an object: {path}")
    assets = payload.get("assets", {})
    if not isinstance(assets, dict):
        raise ValueError(f"Decision file assets must be an object: {path}")
    return assets


def normalize_decisions(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assets = payload.get("assets", {})
    for decision in assets.values():
        decision["status"] = STATUS_ALIASES.get(decision.get("status"), decision.get("status"))
        decision["symmetry"] = SYMMETRY_ALIASES.get(
            decision.get("symmetry"), decision.get("symmetry")
        )
    payload["allowed_statuses"] = list(ALLOWED_STATUSES)
    payload["allowed_symmetries"] = list(ALLOWED_SYMMETRIES)
    payload["rotation_convention"] = (
        "active extrinsic xyz degrees; training-local to semantic-canonical"
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    validate_decisions(path)


def write_inventory(
    records: dict[str, AssetRecord], output_root: Path, decisions_path: Path
) -> None:
    previous = load_decisions(decisions_path)
    assets: dict[str, Any] = {}
    for asset_id, record in sorted(records.items()):
        prior = previous.get(asset_id, {}) if isinstance(previous.get(asset_id), dict) else {}
        assets[asset_id] = {
            "status": STATUS_ALIASES.get(prior.get("status"), prior.get("status", "unreviewed")),
            "rotation_euler_xyz_degrees": prior.get("rotation_euler_xyz_degrees", [0.0, 0.0, 0.0]),
            "symmetry": SYMMETRY_ALIASES.get(prior.get("symmetry"), prior.get("symmetry", "C1")),
            "notes": prior.get("notes", ""),
            "contact_sheet": str((output_root / "contact_sheets" / f"{safe_filename(asset_id)}.png").resolve()),
            "mesh_path": str(record.mesh_path),
            "sequence_count": len(record.sequences),
            "sequences": sorted(record.sequences),
            "source_mesh_paths": sorted(record.mesh_paths),
        }
    payload = {
        "schema_version": 1,
        "coordinate_convention": {
            "handedness": "right",
            "up": "+Y",
            "front": "+Z",
            "source_to_training_basis": ZUP_TO_YUP.tolist(),
        },
        "allowed_statuses": list(ALLOWED_STATUSES),
        "allowed_symmetries": list(ALLOWED_SYMMETRIES),
        "rotation_convention": "active extrinsic xyz degrees; training-local to semantic-canonical",
        "assets": assets,
    }
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = decisions_path.with_suffix(decisions_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(decisions_path)


def validate_decisions(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    for asset_id, decision in payload.get("assets", {}).items():
        status = decision.get("status")
        symmetry = decision.get("symmetry")
        rotation = decision.get("rotation_euler_xyz_degrees")
        if status not in ALLOWED_STATUSES:
            errors.append(f"{asset_id}: invalid status {status!r}")
        if symmetry not in ALLOWED_SYMMETRIES:
            errors.append(f"{asset_id}: invalid symmetry {symmetry!r}")
        if not isinstance(rotation, list) or len(rotation) != 3 or not all(
            isinstance(value, (int, float)) and math.isfinite(float(value)) for value in rotation
        ):
            errors.append(f"{asset_id}: rotation must contain three finite numbers")
    if errors:
        raise ValueError("Invalid decisions:\n  " + "\n  ".join(errors))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-root", type=Path,
        help="Processed GSO physics root containing metadata/*/physics_metadata.json.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--normalize-decisions", action="store_true")
    parser.add_argument(
        "--decisions", type=Path,
        help="Decision JSON to apply while rendering transformed previews.",
    )
    parser.add_argument(
        "--apply-decisions", action="store_true",
        help="Apply each decision's rotation before rendering; requires --decisions.",
    )
    parser.add_argument(
        "--asset-id", action="append", default=None,
        help="Render only this used asset ID; repeatable. The inventory still lists all used assets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    decisions_path = output_root / "gso_canonical_orientation_decisions.json"
    if args.normalize_decisions:
        target = args.decisions.expanduser().resolve() if args.decisions else decisions_path
        normalize_decisions(target)
        print(f"Normalized decisions: {target}")
        return
    if args.validate_only:
        target = args.decisions.expanduser().resolve() if args.decisions else decisions_path
        validate_decisions(target)
        print(f"Valid decisions: {target}")
        return
    if args.processed_root is None:
        raise ValueError("--processed-root is required unless validating or normalizing decisions")
    if args.apply_decisions and args.decisions is None:
        raise ValueError("--apply-decisions requires --decisions")
    records = discover_used_assets(args.processed_root.expanduser().resolve())
    write_inventory(records, output_root, decisions_path)
    print(f"Discovered {len(records)} unique used GSO assets")
    print(f"Decision file: {decisions_path}")
    if args.inventory_only:
        return
    applied_decisions = (
        load_decisions(args.decisions.expanduser().resolve()) if args.apply_decisions else {}
    )
    render_records = records
    if args.asset_id:
        missing = sorted(set(args.asset_id) - set(records))
        if missing:
            raise ValueError("Requested asset IDs are not used by this processed root: " + ", ".join(missing))
        render_records = {asset_id: records[asset_id] for asset_id in args.asset_id}
    sheets_root = output_root / "contact_sheets"
    rendered = skipped = failed = 0
    for index, (asset_id, record) in enumerate(sorted(render_records.items()), start=1):
        output_path = sheets_root / f"{safe_filename(asset_id)}.png"
        if output_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        try:
            rotation = None
            if args.apply_decisions:
                if asset_id not in applied_decisions:
                    raise KeyError(f"No decision for {asset_id}")
                rotation = applied_decisions[asset_id]["rotation_euler_xyz_degrees"]
            render_contact_sheet(record.mesh_path, asset_id, output_path, args.tile_size, rotation)
            rendered += 1
            print(f"[{index}/{len(render_records)}] rendered {asset_id}")
        except Exception as exc:
            failed += 1
            print(f"[{index}/{len(render_records)}] ERROR {asset_id}: {exc}", file=sys.stderr)
    print(f"Done: rendered={rendered}, skipped={skipped}, failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
