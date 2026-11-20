#!/usr/bin/env python3
"""Apply reviewed per-asset semantic rotations to a migrated Y-up GSO manifest.

World-frame surfaces, RGB, masks, cameras, translations, and world velocities
are reused unchanged. For each GSO part, the canonical surface is transformed
by S and its object-to-world rotation is changed from R to R @ S^-1. This is a
local-frame gauge change and preserves the represented world geometry exactly.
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


def load_decisions(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assets = payload.get("assets", {})
    if not isinstance(assets, dict):
        raise ValueError("Decision JSON must contain an 'assets' object")
    result = {}
    for asset_id, decision in assets.items():
        if decision.get("status") != "accepted":
            raise ValueError(f"{asset_id}: status must be 'accepted', got {decision.get('status')!r}")
        values = decision.get("rotation_euler_xyz_degrees")
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"{asset_id}: rotation_euler_xyz_degrees must have length 3")
        result[asset_id] = decision
    return result


def sequence_asset_ids(frame: dict[str, Any]) -> dict[str, str]:
    metadata_path = Path(frame["physics_metadata_path"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    result = {}
    for object_name, specification in metadata.get("objects", {}).items():
        asset_metadata = specification.get("asset_metadata", {}) or {}
        if asset_metadata.get("source") == "kubric_gso":
            result[str(object_name)] = str(asset_metadata["asset_id"])
    return result


def semantic_matrices(
    object_names: list[str], asset_ids: dict[str, str], decisions: dict[str, dict[str, Any]]
) -> dict[int, np.ndarray]:
    matrices = {}
    for index, object_name in enumerate(object_names):
        asset_id = asset_ids.get(object_name)
        if asset_id is None:
            continue
        if asset_id not in decisions:
            raise KeyError(f"No canonical-orientation decision for used asset {asset_id}")
        matrices[index] = Rotation.from_euler(
            "xyz", decisions[asset_id]["rotation_euler_xyz_degrees"], degrees=True
        ).as_matrix()
    return matrices


def transform_canonical_payload(payload: dict[str, Any], matrices: dict[int, np.ndarray]) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    parts = result.get("parts")
    if not isinstance(parts, list):
        raise ValueError("Canonical surface payload has no parts list")
    for index, matrix in matrices.items():
        if index >= len(parts):
            raise IndexError(f"Canonical part index {index} is out of range for {len(parts)} parts")
        part = parts[index]
        for field in ("surface_points", "surface_normals"):
            if field in part:
                array = np.asarray(part[field])
                if array.shape[-1:] != (3,):
                    raise ValueError(f"{field} must end in dimension 3, got {array.shape}")
                part[field] = (array @ matrix.T).astype(array.dtype, copy=False)
    return result


def transform_pose_quaternions(
    quaternions: list[list[float]], matrices: dict[int, np.ndarray]
) -> list[list[float]]:
    result = copy.deepcopy(quaternions)
    for index, semantic in matrices.items():
        source = Rotation.from_quat(result[index]).as_matrix()
        result[index] = Rotation.from_matrix(source @ semantic.T).as_quat().tolist()
    return result


def validate_world_round_trip(
    before_payload: dict[str, Any], after_payload: dict[str, Any],
    before_quaternions: list[list[float]], after_quaternions: list[list[float]],
    matrices: dict[int, np.ndarray],
) -> None:
    for index in matrices:
        before = np.asarray(before_payload["parts"][index]["surface_points"], dtype=np.float64)
        after = np.asarray(after_payload["parts"][index]["surface_points"], dtype=np.float64)
        # A deterministic subset keeps validation cheap for 204,800-point targets.
        sample = np.linspace(0, len(before) - 1, min(1024, len(before)), dtype=np.int64)
        r_before = Rotation.from_quat(before_quaternions[index]).as_matrix()
        r_after = Rotation.from_quat(after_quaternions[index]).as_matrix()
        world_before = before[sample] @ r_before.T
        world_after = after[sample] @ r_after.T
        if not np.allclose(world_before, world_after, rtol=1e-5, atol=1e-6):
            error = float(np.max(np.abs(world_before - world_after)))
            raise ValueError(f"World-space round-trip failed for part {index}; max error={error}")


def output_canonical_path(source: Path, output_root: Path) -> Path:
    digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:16]
    return output_root / "canonical_surfaces" / digest / source.name


def apply_manifest(
    manifest: dict[str, Any], decisions: dict[str, dict[str, Any]], output_root: Path,
    overwrite: bool,
) -> tuple[dict[str, Any], int, set[str]]:
    result = copy.deepcopy(manifest)
    converted_files: dict[str, str] = {}
    used_assets: set[str] = set()
    sequence_count = 0
    for sequence_name, frames in result.items():
        if not isinstance(frames, list) or not frames:
            continue
        object_names = list(frames[0].get("object_names", []))
        assets = sequence_asset_ids(frames[0])
        matrices = semantic_matrices(object_names, assets, decisions)
        if not matrices:
            continue
        used_assets.update(assets.values())
        source_path = Path(frames[0]["canonical_surface_path"]).resolve()
        destination = output_canonical_path(source_path, output_root)
        before_payload = np.load(source_path, allow_pickle=True).item()
        after_payload = transform_canonical_payload(before_payload, matrices)
        before_quaternions = frames[0]["object_quaternion_xyzw"]
        after_quaternions = transform_pose_quaternions(before_quaternions, matrices)
        validate_world_round_trip(
            before_payload, after_payload, before_quaternions, after_quaternions, matrices
        )
        if overwrite or not destination.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, after_payload)
        converted_files[str(source_path)] = str(destination)
        for frame in frames:
            if Path(frame["canonical_surface_path"]).resolve() != source_path:
                raise ValueError(f"{sequence_name}: canonical surface changes within the sequence")
            frame["canonical_surface_path"] = str(destination)
            frame["object_quaternion_xyzw"] = transform_pose_quaternions(
                frame["object_quaternion_xyzw"], matrices
            )
            frame["semantic_canonicalization"] = {
                "applied": True,
                "decision_asset_ids": [assets.get(name) for name in object_names],
                "rotation_convention": "active extrinsic xyz; training-local to semantic-canonical",
            }
            frame["object_symmetry"] = [
                str(decisions[asset_id].get("symmetry", "C1"))
                if asset_id is not None else "C1"
                for asset_id in (assets.get(name) for name in object_names)
            ]
        sequence_count += 1
    missing = used_assets - set(decisions)
    if missing:
        raise KeyError("Missing decisions for used assets: " + ", ".join(sorted(missing)))
    result["semantic_canonicalization"] = {
        "applied": True,
        "coordinate_convention": "+Y-up right-handed",
        "num_sequences": sequence_count,
        "num_assets": len(used_assets),
        "world_frame_surfaces_reused": True,
    }
    return result, len(converted_files), used_assets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.input_manifest.expanduser().read_text(encoding="utf-8"))
    decisions = load_decisions(args.decisions.expanduser())
    converted, file_count, used_assets = apply_manifest(
        manifest, decisions, args.output_root.expanduser().resolve(), args.overwrite
    )
    output_manifest = args.output_manifest.expanduser().resolve()
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_manifest.with_suffix(output_manifest.suffix + ".tmp")
    temporary.write_text(json.dumps(converted, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_manifest)
    print(
        f"Wrote {output_manifest}: {file_count} canonical files, "
        f"{converted['semantic_canonicalization']['num_sequences']} sequences, "
        f"{len(used_assets)} assets"
    )


if __name__ == "__main__":
    main()
