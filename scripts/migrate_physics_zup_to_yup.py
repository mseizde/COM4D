#!/usr/bin/env python3
"""Materialize COM4D physics manifests in a right-handed +Y-up basis.

The migration is intentionally non-destructive: point clouds are written below
``--output-root`` and a new manifest is written to ``--output-manifest``. RGB
images and masks remain referenced from the source dataset because a coordinate
basis change does not alter their pixels.

Both world and canonical point clouds are rotated with Rx(-90 degrees):

    (x, y, z)_zup -> (x, z, -y)_yup

Consequently object-to-world rotations are changed by conjugation,
``R_yup = B @ R_zup @ B.T``. Translations, linear/angular velocities, and any
camera/gravity fields embedded directly in frame records are changed
consistently. ``physics_metadata_path`` remains a provenance link to the
original Z-up simulator metadata and is not rewritten.

This script changes coordinates only. It does not semantically canonicalize
imported GSO assets or repair simulations made with incorrectly oriented
collision geometry.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ZUP_TO_YUP = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)

VECTOR_FIELDS = {
    "object_translation",
    "object_linear_velocity",
    "object_angular_velocity",
    "gravity",
    "camera_position",
    "camera_location",
    "camera_target",
}
QUATERNION_FIELDS = {"object_quaternion_xyzw"}
C2W_FIELDS = {"camera_to_world", "c2w", "world_from_camera", "transform_matrix"}
W2C_FIELDS = {"world_to_camera", "w2c", "camera_from_world"}


def _rotate_vectors(values: Any, *, scale: float = 1.0) -> Any:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1:] != (3,):
        raise ValueError(f"Expected vectors with final dimension 3, got {array.shape}")
    result = (array * float(scale)) @ ZUP_TO_YUP.T
    return result.tolist()


def _rotate_quaternions_xyzw(values: Any) -> Any:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1:] != (4,):
        raise ValueError(f"Expected XYZW quaternions with final dimension 4, got {array.shape}")
    flat = array.reshape(-1, 4)
    matrices = Rotation.from_quat(flat).as_matrix()
    converted = ZUP_TO_YUP @ matrices @ ZUP_TO_YUP.T
    quaternions = Rotation.from_matrix(converted).as_quat().reshape(array.shape)
    return quaternions.tolist()


def _transform_extrinsic(values: Any, *, camera_to_world: bool) -> Any:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 camera matrix, got {matrix.shape}")
    basis = np.eye(4, dtype=np.float64)
    basis[:3, :3] = ZUP_TO_YUP
    converted = basis @ matrix if camera_to_world else matrix @ basis.T
    return converted.tolist()


def transform_frame_metadata(frame: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(frame)
    for field in VECTOR_FIELDS:
        if result.get(field) is not None:
            result[field] = _rotate_vectors(result[field])
    for field in QUATERNION_FIELDS:
        if result.get(field) is not None:
            result[field] = _rotate_quaternions_xyzw(result[field])
    for field in C2W_FIELDS:
        if result.get(field) is not None:
            result[field] = _transform_extrinsic(result[field], camera_to_world=True)
    for field in W2C_FIELDS:
        if result.get(field) is not None:
            result[field] = _transform_extrinsic(result[field], camera_to_world=False)
    return result


def _transform_surface_tree(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key in {"surface_points", "surface_normals"}:
                array = np.asarray(child)
                if array.shape[-1:] != (3,):
                    raise ValueError(f"{key} must end in dimension 3, got {array.shape}")
                rotated = np.asarray(array, dtype=np.float64) @ ZUP_TO_YUP.T
                result[key] = rotated.astype(array.dtype, copy=False)
            else:
                result[key] = _transform_surface_tree(child)
        return result
    if isinstance(value, list):
        return [_transform_surface_tree(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_transform_surface_tree(child) for child in value)
    return value


def _output_surface_path(source: Path, output_root: Path) -> Path:
    digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:16]
    return output_root / "pointclouds" / digest / source.name


def migrate_surface(source: Path, destination: Path, *, overwrite: bool) -> None:
    if destination.exists() and not overwrite:
        return
    raw = np.load(source, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.shape == ():
        payload = raw.item()
    else:
        payload = raw
    transformed = _transform_surface_tree(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, transformed)

    # An exact inverse-basis check catches accidental transposes and omissions.
    round_trip = _transform_surface_tree_with_rotation(transformed, ZUP_TO_YUP.T)
    _assert_surface_tree_close(payload, round_trip, source)


def _transform_surface_tree_with_rotation(value: Any, rotation: np.ndarray) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                (np.asarray(child, dtype=np.float64) @ rotation.T).astype(np.asarray(child).dtype)
                if key in {"surface_points", "surface_normals"}
                else _transform_surface_tree_with_rotation(child, rotation)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_transform_surface_tree_with_rotation(child, rotation) for child in value]
    if isinstance(value, tuple):
        return tuple(_transform_surface_tree_with_rotation(child, rotation) for child in value)
    return value


def _assert_surface_tree_close(before: Any, after: Any, source: Path) -> None:
    if isinstance(before, dict):
        for key in before:
            if key in {"surface_points", "surface_normals"}:
                if not np.allclose(before[key], after[key], rtol=1e-6, atol=1e-6):
                    raise ValueError(f"Basis round-trip validation failed for {source}:{key}")
            else:
                _assert_surface_tree_close(before[key], after[key], source)
    elif isinstance(before, (list, tuple)):
        for left, right in zip(before, after):
            _assert_surface_tree_close(left, right, source)


def _coordinate_convention() -> dict[str, Any]:
    return {
        "enabled": False,
        "materialized": True,
        "handedness": "right",
        "up": "+Y",
        "front": "+Z",
        "source_up": "+Z",
        "source_to_materialized": {
            "rotation": ZUP_TO_YUP.tolist(),
            "translation": [0.0, 0.0, 0.0],
        },
        "quaternion_order": "xyzw",
        "quaternion_direction": "object_to_world",
        "canonical_basis_rotated": True,
    }


def migrate_manifest(
    manifest: dict[str, Any], output_root: Path, *, overwrite: bool
) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {"coordinate_convention": _coordinate_convention()}
    migrated_paths: dict[Path, Path] = {}

    def migrate_path(raw_path: str) -> str:
        source = Path(raw_path).expanduser().resolve()
        destination = migrated_paths.get(source)
        if destination is None:
            destination = _output_surface_path(source, output_root).resolve()
            migrate_surface(source, destination, overwrite=overwrite)
            migrated_paths[source] = destination
        return str(destination)

    for object_key, raw_frames in manifest.items():
        if object_key == "coordinate_convention":
            continue
        frames = raw_frames.get("frames") if isinstance(raw_frames, dict) else raw_frames
        if not isinstance(frames, list):
            raise ValueError(f"Manifest entry {object_key!r} must be a frame list or contain one")
        migrated_frames = []
        for raw_frame in frames:
            frame = transform_frame_metadata(raw_frame)
            for field in ("surface_path", "canonical_surface_path"):
                if frame.get(field):
                    frame[field] = migrate_path(frame[field])
            frame["coordinate_convention"] = _coordinate_convention()
            migrated_frames.append(frame)
        if isinstance(raw_frames, dict):
            entry = copy.deepcopy(raw_frames)
            entry["frames"] = migrated_frames
            entry["coordinate_convention"] = _coordinate_convention()
            result[object_key] = entry
        else:
            result[object_key] = migrated_frames
    return result, len(migrated_paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_manifest.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {args.output_manifest}; pass --overwrite")
    if args.input_manifest.resolve() == args.output_manifest.resolve():
        raise ValueError("Input and output manifests must be different")
    manifest = json.loads(args.input_manifest.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Physics frame-format manifest must have a JSON object root")
    migrated, count = migrate_manifest(manifest, args.output_root, overwrite=args.overwrite)
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(migrated, indent=2) + "\n")
    print(f"Migrated {len(migrated) - 1} sequences and {count} unique point files")
    print(f"Manifest: {args.output_manifest.resolve()}")
    print(f"Point clouds: {args.output_root.resolve() / 'pointclouds'}")


if __name__ == "__main__":
    main()
