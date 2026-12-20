#!/usr/bin/env python3
"""Classify HUMOTO GLB parts as static/dynamic from their frame geometry.

The FBX exporter bakes each frame's pose into that frame's GLB, so this audit
measures world-space vertex motion rather than expecting animation transforms.
Actor meshes (including eyes) are grouped and always labeled dynamic.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh


FRAME_SUFFIX = re.compile(r"_frame_\d+$", re.IGNORECASE)
HUMAN_NAME = re.compile(r"^(mixamorig|body|character)|mesh_template|mesh_eyes", re.IGNORECASE)


def logical_name(name: str) -> str:
    return FRAME_SUFFIX.sub("", str(name))


def is_human(name: str) -> bool:
    return bool(HUMAN_NAME.search(logical_name(name)))


def load_parts(path: Path) -> dict[str, np.ndarray]:
    loaded = trimesh.load(str(path), process=False)
    instances: dict[str, list[np.ndarray]] = defaultdict(list)
    if isinstance(loaded, trimesh.Scene):
        for node in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph.get(node)
            geom = loaded.geometry[geom_name]
            if not isinstance(geom, trimesh.Trimesh) or len(geom.vertices) == 0:
                continue
            key = "human" if is_human(node) or is_human(geom_name) else logical_name(geom_name)
            vertices = np.asarray(geom.vertices, dtype=np.float64)
            world = vertices @ np.asarray(transform[:3, :3], dtype=np.float64).T
            world += np.asarray(transform[:3, 3], dtype=np.float64)
            instances[key].append(world)
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices):
        instances["unnamed_geometry"].append(np.asarray(loaded.vertices, dtype=np.float64))

    return {name: np.concatenate(arrays, axis=0) for name, arrays in instances.items()}


def sample_vertices(vertices: np.ndarray, max_vertices: int) -> np.ndarray:
    if len(vertices) <= max_vertices:
        return vertices
    indices = np.linspace(0, len(vertices) - 1, max_vertices, dtype=np.int64)
    return vertices[indices]


def audit_sample(sample_dir: Path, threshold: float, max_vertices: int) -> dict:
    glbs = sorted(sample_dir.glob("*.glb"), key=lambda p: p.name)
    frames: list[tuple[int, Path, dict[str, np.ndarray]]] = []
    for path in glbs:
        match = re.search(r"(\d+)$", path.stem)
        frame_id = int(match.group(1)) if match else len(frames)
        frames.append((frame_id, path, load_parts(path)))

    names = sorted({name for _, _, parts in frames for name in parts})
    part_results = []
    for name in names:
        observations = [(frame, parts[name]) for frame, _, parts in frames if name in parts]
        reference = observations[0][1]
        ref_centroid = reference.mean(axis=0)
        centroid_track = []
        vertex_displacements = []
        stable_topology = all(len(vertices) == len(reference) for _, vertices in observations)
        if stable_topology:
            ref_sample = sample_vertices(reference, max_vertices)

        for frame_id, vertices in observations:
            centroid = vertices.mean(axis=0)
            centroid_track.append((frame_id, centroid))
            if stable_topology:
                current_sample = sample_vertices(vertices, max_vertices)
                if len(current_sample) == len(ref_sample):
                    displacement = np.linalg.norm(current_sample - ref_sample, axis=1)
                    vertex_displacements.append((frame_id, float(displacement.mean()),
                                                 float(np.quantile(displacement, 0.95))))

        centroid_offsets = [float(np.linalg.norm(center - ref_centroid))
                            for _, center in centroid_track]
        path_length = sum(float(np.linalg.norm(b[1] - a[1]))
                          for a, b in zip(centroid_track, centroid_track[1:]))
        max_centroid = max(centroid_offsets, default=0.0)
        max_vertex_mean = max((row[1] for row in vertex_displacements), default=None)
        max_vertex_p95 = max((row[2] for row in vertex_displacements), default=None)
        human = name == "human" or is_human(name)
        if human:
            label, reason = "dynamic", "human is explicitly kept dynamic (eyes grouped with human)"
        elif max_centroid >= threshold or (max_vertex_mean is not None and max_vertex_mean >= threshold):
            label, reason = "dynamic", "measured geometry motion exceeds threshold"
        else:
            label, reason = "static", "measured motion stays below threshold"

        part_results.append({
            "part": name,
            "classification": label,
            "reason": reason,
            "frames_observed": len(observations),
            "first_frame": observations[0][0] if observations else None,
            "last_frame": observations[-1][0] if observations else None,
            "vertex_count_stable": stable_topology,
            "vertex_correspondence_used": stable_topology,
            "max_centroid_displacement_from_first_m": max_centroid,
            "centroid_path_length_m": path_length,
            "max_mean_corresponding_vertex_displacement_m": max_vertex_mean,
            "max_p95_corresponding_vertex_displacement_m": max_vertex_p95,
            "per_frame_motion": [
                {
                    "frame": frame_id,
                    "centroid_world_m": center.tolist(),
                    "translation_from_first_m": (center - ref_centroid).tolist(),
                    "centroid_displacement_from_first_m": offset,
                    "mean_corresponding_vertex_displacement_m": next(
                        (row[1] for row in vertex_displacements if row[0] == frame_id), None
                    ),
                }
                for (frame_id, center), offset in zip(centroid_track, centroid_offsets)
            ],
            "threshold_m": threshold,
        })

    return {
        "sample": sample_dir.name,
        "num_glb_frames": len(frames),
        "frame_ids": [frame for frame, _, _ in frames],
        "parts": part_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Root containing <sample>/frame_XXXX.glb")
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--motion-threshold-m", type=float, default=0.01,
                        help="Centroid or mean vertex displacement threshold; default 1 cm.")
    parser.add_argument("--max-vertices", type=int, default=4096,
                        help="Deterministic per-part vertex sample size for motion comparison.")
    parser.add_argument("--sample", action="append", default=[],
                        help="Restrict to this sample name; can be repeated.")
    args = parser.parse_args()
    if args.motion_threshold_m < 0 or args.max_vertices < 1:
        parser.error("threshold must be nonnegative and max-vertices must be positive")

    root = Path(args.input).resolve()
    if not root.is_dir():
        parser.error(f"Input directory does not exist: {root}")
    wanted = set(args.sample)
    sample_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (not wanted or p.name in wanted)]
    report = {
        "schema_version": 1,
        "method": "per-geometry world-space vertex displacement across baked-frame GLBs",
        "motion_threshold_m": args.motion_threshold_m,
        "max_vertices_per_part": args.max_vertices,
        "human_policy": "always dynamic; actor geometry including eyes is grouped into human",
        "classification_note": "Object labels are motion-threshold decisions, not HUMOTO-authored semantic labels.",
        "samples": [audit_sample(path, args.motion_threshold_m, args.max_vertices) for path in sample_dirs],
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    for sample in report["samples"]:
        labels = ", ".join(f"{part['part']}={part['classification']}" for part in sample["parts"])
        print(f"{sample['sample']}: {labels}")


if __name__ == "__main__":
    main()
