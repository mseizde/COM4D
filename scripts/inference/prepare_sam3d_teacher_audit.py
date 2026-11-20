#!/usr/bin/env python3
"""Prepare object-level SAM 3D audit inputs from a geometry-prior eval root.

The source root is produced by ``eval_3dfront_geometry_priors.py``.  This tool
splits instance masks, associates them with the baked room GLB geometry, and
attaches canonical 3D-FUTURE metadata.  Ambiguous repeated-model instances are
excluded by default because a plausible-but-wrong child transform invalidates
pose metrics.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


UUID_RE = re.compile(r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})_(\d+)(?:\.obj)?$", re.I)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--scene-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/datasets/raw/3D-FRONT/data/3D-FRONT-SCENE"))
    p.add_argument("--original-json-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/datasets/raw/3D-FRONT/original_subset/3D-FRONT"))
    p.add_argument("--future-model-root", type=Path, default=Path("/mnt/mocap_b/work/com4d/datasets/raw/3D-FRONT/original_subset/3D-FUTURE-model"))
    p.add_argument("--max-objects", type=int, default=50)
    p.add_argument("--min-mask-pixels", type=int, default=2048)
    p.add_argument("--include-lighting", action="store_true")
    p.add_argument("--allow-ambiguous-instance", action="store_true")
    return p.parse_args()


def find_camera(meta: dict, image_name: str) -> dict | None:
    for location in meta.get("locations", []):
        if any(frame.get("name") == image_name for frame in location.get("frames", [])):
            return location
    return None


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict] = []
    exclusions: list[dict] = []
    for mapping_path in sorted(args.eval_root.glob("*/frame_mapping.json")):
        case_dir = mapping_path.parent
        mapping = json.loads(mapping_path.read_text())
        frames = mapping if isinstance(mapping, list) else mapping.get("frames", [])
        if not frames:
            continue
        frame = frames[0]
        image_path = Path(frame["source_image"])
        semantic_path = Path(frame["semantic"])
        room_dir = image_path.parent
        room_id = room_dir.name
        house_id = room_dir.parent.name
        scene_path = args.scene_root / house_id / f"{room_id}.glb"
        original_path = args.original_json_root / f"{house_id}.json"
        pointmap_path = case_dir / "geometrycrafter" / "point_maps" / "000001.npy"
        if not pointmap_path.exists():
            exclusions.append({"case": case_dir.name, "reason": "missing_external_pointmap"})
            continue
        scene = trimesh.load(scene_path, force="scene")
        original = json.loads(original_path.read_text())
        room = next((r for r in original.get("scene", {}).get("room", []) if r.get("instanceid") == room_id), None)
        if room is None:
            exclusions.append({"case": case_dir.name, "reason": "room_missing_from_original_json"})
            continue
        furniture_by_ref = {f.get("uid"): f for f in original.get("furniture", [])}
        children_by_jid: dict[str, list[dict]] = {}
        for child in room.get("children", []):
            furniture = furniture_by_ref.get(child.get("ref"), {})
            jid = child.get("replace_jid") or furniture.get("jid")
            if jid:
                children_by_jid.setdefault(jid, []).append(child)
        camera_meta = json.loads((room_dir / "meta.json").read_text())
        camera = find_camera(camera_meta, image_path.name)
        semantic = np.asarray(Image.open(semantic_path))
        if semantic.ndim == 3:
            semantic = semantic[..., 0]
        geometry_by_id = {}
        for node in scene.graph.nodes_geometry:
            _, geometry_name = scene.graph[node]
            match = UUID_RE.search(str(geometry_name))
            if match:
                geometry_by_id[int(match.group(2))] = (node, geometry_name, match.group(1))
        for semantic_id in sorted(int(v) for v in np.unique(semantic) if int(v) > 0):
            if len(samples) >= args.max_objects:
                break
            match_data = geometry_by_id.get(semantic_id)
            if match_data is None:
                exclusions.append({"case": case_dir.name, "semantic_id": semantic_id, "reason": "no_matching_scene_geometry"})
                continue
            node, geometry_name, jid = match_data
            if not args.include_lighting and str(geometry_name).lower().startswith("lighting_"):
                continue
            mask = semantic == semantic_id
            if int(mask.sum()) < args.min_mask_pixels:
                continue
            candidates = children_by_jid.get(jid, [])
            if len(candidates) != 1 and not args.allow_ambiguous_instance:
                exclusions.append({"case": case_dir.name, "semantic_id": semantic_id, "jid": jid, "reason": f"ambiguous_original_children:{len(candidates)}"})
                continue
            child = candidates[0] if candidates else None
            canonical = args.future_model_root / jid / "normalized_model.obj"
            if not canonical.exists():
                exclusions.append({"case": case_dir.name, "semantic_id": semantic_id, "jid": jid, "reason": "missing_canonical_mesh"})
                continue
            sample_id = f"{case_dir.name}_f{image_path.stem.split('_')[-1]}_obj{semantic_id:03d}"
            sample_dir = args.output_dir / "samples" / sample_id
            sample_dir.mkdir(parents=True, exist_ok=True)
            mask_path = sample_dir / "mask.png"
            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
            transform, resolved_geometry = scene.graph[node]
            world_mesh = scene.geometry[resolved_geometry].copy()
            world_mesh.apply_transform(transform)
            world_mesh_path = sample_dir / "gt_world_mesh.glb"
            world_mesh.export(world_mesh_path)
            samples.append({
                "id": sample_id,
                "image": str(image_path.resolve()),
                "mask": str(mask_path.resolve()),
                "external_pointmap": str(pointmap_path.resolve()),
                "gt": {
                    "semantic_id": semantic_id,
                    "category": str(geometry_name).split("_")[0],
                    "model_jid": jid,
                    "canonical_mesh": str(canonical.resolve()),
                    "world_mesh": str(world_mesh_path.resolve()),
                    "object_to_world_xyzw": child,
                    "camera_to_world": camera.get("transform_matrix") if camera else None,
                    "camera_angle_x": camera_meta.get("camera_angle_x"),
                    "image_size": [int(semantic.shape[1]), int(semantic.shape[0])],
                },
            })
        if len(samples) >= args.max_objects:
            break
    manifest = {
        "schema_version": 1,
        "coordinate_notes": {
            "3dfront_world": "Original 3D-FRONT axes and units.",
            "object_rotation": "Original JSON quaternion is XYZW.",
            "sam_rotation": "SAM runner prediction quaternion is WXYZ.",
            "external_pointmap": "GeometryCrafter R3/OpenCV camera coordinates; runner converts to PyTorch3D.",
        },
        "samples": samples,
        "exclusions": exclusions,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(samples)} objects; excluded {len(exclusions)} records")
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
