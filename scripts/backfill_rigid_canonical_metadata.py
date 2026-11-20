#!/usr/bin/env python3
"""Backfill rigid motion labels and canonical surfaces into physics manifests.

This is intentionally non-destructive: it writes a new manifest and one
canonical point-cloud file per sequence.  Canonical points are recovered from
an existing processed frame using the stored SE(3) pose.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def quaternion_xyzw_matrix(value: list[float]) -> np.ndarray:
    x, y, z, w = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm([x, y, z, w])
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError(f"Invalid quaternion: {value}")
    x, y, z, w = np.asarray([x, y, z, w]) / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def classify_motion(frames: list[dict], part_index: int) -> str:
    p0 = np.asarray(frames[0]["object_translation"][part_index], dtype=np.float64)
    q0 = np.asarray(frames[0]["object_quaternion_xyzw"][part_index], dtype=np.float64)
    q0 /= np.linalg.norm(q0)
    for frame in frames[1:]:
        position = np.asarray(frame["object_translation"][part_index], dtype=np.float64)
        quaternion = np.asarray(frame["object_quaternion_xyzw"][part_index], dtype=np.float64)
        quaternion /= np.linalg.norm(quaternion)
        if np.linalg.norm(position - p0) > 1e-6:
            return "dynamic-rigid"
        if 1.0 - abs(float(np.dot(quaternion, q0))) > 1e-7:
            return "dynamic-rigid"
    return "static"


def canonical_from_frame(frame: dict) -> tuple[dict, list[str]]:
    names = list(frame["object_names"])
    translations = frame["object_translation"]
    quaternions = frame["object_quaternion_xyzw"]
    surface_path = Path(frame["surface_path"])
    surface = np.load(surface_path, allow_pickle=True).item()
    parts = surface.get("parts") if isinstance(surface, dict) else None
    if not isinstance(parts, list) or len(parts) != len(names):
        raise ValueError(
            f"{surface_path}: {len(names)} object names but "
            f"{len(parts) if isinstance(parts, list) else 'no'} explicit parts"
        )

    canonical_parts = []
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or "surface_points" not in part or "surface_normals" not in part:
            raise ValueError(f"{surface_path}: part {index} is not a point/normal surface dictionary")
        points = np.asarray(part["surface_points"], dtype=np.float64)
        normals = np.asarray(part["surface_normals"], dtype=np.float64)
        translation = np.asarray(translations[index], dtype=np.float64)
        rotation = quaternion_xyzw_matrix(quaternions[index])
        # Stored points use column-vector world = R @ local + t.  For row-major
        # arrays, the inverse is (world - t) @ R; normals omit translation.
        local_points = (points - translation[None, :]) @ rotation
        local_normals = normals @ rotation
        normal_norm = np.linalg.norm(local_normals, axis=1, keepdims=True)
        local_normals /= np.maximum(normal_norm, 1e-12)
        canonical_parts.append(
            {
                "surface_points": local_points.astype(np.float32),
                "surface_normals": local_normals.astype(np.float32),
            }
        )
    return {"parts": canonical_parts, "part_names": names}, names


def validate_sequence(sequence: str, frames: list[dict]) -> tuple[list[str], list[str]]:
    if not frames:
        raise ValueError(f"{sequence}: empty sequence")
    required = (
        "surface_path",
        "object_names",
        "object_translation",
        "object_quaternion_xyzw",
        "object_linear_velocity",
        "object_angular_velocity",
    )
    names = list(frames[0].get("object_names", []))
    if not names:
        raise ValueError(f"{sequence}: missing object_names")
    for frame_index, frame in enumerate(frames):
        missing = [key for key in required if key not in frame]
        if missing:
            raise ValueError(f"{sequence} frame {frame_index}: missing {missing}")
        if list(frame["object_names"]) != names:
            raise ValueError(f"{sequence} frame {frame_index}: object ordering changed")
        for key in (
            "object_translation",
            "object_quaternion_xyzw",
            "object_linear_velocity",
            "object_angular_velocity",
        ):
            if len(frame[key]) != len(names):
                raise ValueError(
                    f"{sequence} frame {frame_index}: {key} has {len(frame[key])} values, "
                    f"expected {len(names)}"
                )
    return names, [classify_motion(frames, index) for index in range(len(names))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite-canonical", action="store_true")
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a sequence mapping")

    counts = {"sequences": 0, "frames": 0, "dynamic-rigid": 0, "static": 0}
    for sequence, frames in manifest.items():
        names, motion_types = validate_sequence(sequence, frames)
        canonical, canonical_names = canonical_from_frame(frames[0])
        if canonical_names != names:
            raise AssertionError(f"{sequence}: canonical ordering mismatch")

        points_path = Path(frames[0]["surface_path"])
        # .../preprocessed/<sequence>_frame_NNNN/points.npy ->
        # .../preprocessed/<sequence>_canonical_parts.npy
        canonical_path = points_path.parent.parent / f"{sequence}_canonical_parts.npy"
        if args.overwrite_canonical or not canonical_path.exists():
            canonical_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = canonical_path.with_name(canonical_path.name + ".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, canonical)
            temporary.replace(canonical_path)
        else:
            existing = np.load(canonical_path, allow_pickle=True).item()
            if existing.get("part_names") != names or len(existing.get("parts", [])) != len(names):
                raise ValueError(f"{canonical_path}: existing canonical file is incompatible")

        for frame in frames:
            frame["motion_types"] = motion_types
            frame["canonical_surface_path"] = str(canonical_path.resolve())

        counts["sequences"] += 1
        counts["frames"] += len(frames)
        for motion_type in motion_types:
            counts[motion_type] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, separators=(",", ":"))
    temporary_output.replace(args.output)
    print(json.dumps({"input": str(args.input), "output": str(args.output), **counts}, indent=2))


if __name__ == "__main__":
    main()
