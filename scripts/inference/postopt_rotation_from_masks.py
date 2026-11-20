#!/usr/bin/env python3
"""Fit a fixed canonical mesh's per-frame rotation to 2D object masks.

Input is a completed rigid MonST3R post-optimization run. Translation, scale,
geometry, and cameras are held fixed. Multiple orientation hypotheses are
tracked to avoid committing to an ambiguous single-frame silhouette.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from inspect_monst3r_masked_points import discover_object_masks, load_intrinsics, load_tum_c2w, resize_mask


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True, help="Existing rigid post-optimization output.")
    p.add_argument("--monst3r-dir", type=Path, help="MonST3R cameras and depth shapes for inference-space scoring.")
    p.add_argument("--camera-metadata", type=Path,
                   help="GT Blender camera metadata for an evaluation-only mask oracle.")
    p.add_argument("--alignment-metadata", type=Path,
                   help="Prediction-to-GT similarity from evaluate_reconstruction.py; required with --camera-metadata.")
    p.add_argument("--masks-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--object-id", default="000")
    p.add_argument("--beam-width", type=int, default=3)
    p.add_argument("--motion-model", choices=("pose", "angular_velocity"), default="pose",
                   help="Pose proposes holding the previous rotation; angular_velocity integrates the prior increment.")
    p.add_argument("--fps", type=float, default=30.0,
                   help="Frame rate used to export angular velocity in rad/s.")
    p.add_argument("--velocity-speed-weight", type=float, default=0.02,
                   help="Angular-velocity model penalty per squared radian of per-frame rotation.")
    p.add_argument("--velocity-accel-weight", type=float, default=0.4,
                   help="Angular-velocity model penalty per squared change in rotation increment.")
    p.add_argument("--step-degrees", type=float, nargs="+", default=[20, 10, 5, 2])
    p.add_argument("--motion-weight", type=float, default=0.4,
                   help="Penalty per squared radian of change between consecutive rotations.")
    p.add_argument("--accel-weight", type=float, default=0.15,
                   help="Penalty per squared radian of change in angular increment.")
    p.add_argument("--mask-threshold", type=int, default=127)
    p.add_argument("--max-frames", type=int, default=None, help="Limit frames for a quick smoke test.")
    p.add_argument("--mesh-scale", type=float, default=1.0,
                   help="Extra global scale around the canonical origin; 1 preserves input geometry.")
    p.add_argument("--auto-mask-scale", action="store_true",
                   help="Estimate a global scale from projected vs observed mask areas.")
    p.add_argument("--align-mask-centers", action="store_true",
                   help="Correct each translation in the camera image plane to the mask centroid; depth stays fixed.")
    p.add_argument("--convex-hull", action="store_true",
                   help="Use the mesh convex hull for scoring only; suitable for cuboids, not concave objects.")
    return p.parse_args()


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    parts = [m for m in loaded.dump(concatenate=False) if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    if not parts:
        raise ValueError(f"No mesh faces in {path}")
    return trimesh.util.concatenate(parts)


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(a @ b.T).as_rotvec()))


def render_mask(vertices: np.ndarray, faces: np.ndarray, rotation: np.ndarray,
                translation: np.ndarray, k: np.ndarray, c2w: np.ndarray,
                shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    world = vertices @ rotation.T + translation
    camera = (world - c2w[:3, 3]) @ c2w[:3, :3]
    z = camera[:, 2]
    valid = np.isfinite(camera).all(axis=1) & (z > 1e-4)
    uv = np.zeros((len(vertices), 2), dtype=np.float64)
    uv[valid, 0] = k[0, 0] * camera[valid, 0] / z[valid] + k[0, 2]
    uv[valid, 1] = k[1, 1] * camera[valid, 1] / z[valid] + k[1, 2]
    visible_faces = faces[np.all(valid[faces], axis=1)]
    if not len(visible_faces):
        return np.zeros(shape, dtype=bool)
    polygons = uv[visible_faces]
    in_view = ((polygons[:, :, 0].max(axis=1) >= 0) &
               (polygons[:, :, 0].min(axis=1) < w) &
               (polygons[:, :, 1].max(axis=1) >= 0) &
               (polygons[:, :, 1].min(axis=1) < h))
    polygons = polygons[in_view]
    output = np.zeros(shape, dtype=np.uint8)
    if len(polygons):
        polygons = np.rint(np.clip(polygons, -1e6, 1e6)).astype(np.int32)
        cv2.fillPoly(output, list(polygons), 1)
    return output != 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


@dataclass
class Hypothesis:
    rotation: np.ndarray
    previous_rotation: np.ndarray | None
    cost: float
    rotations: list[np.ndarray]
    scores: list[float]


def main() -> None:
    args = arguments()
    if args.beam_width < 1 or args.fps <= 0 or any(x <= 0 for x in args.step_degrees):
        raise ValueError("Beam width and rotation steps must be positive")
    if args.input_dir.resolve() == args.output_dir.resolve():
        raise ValueError("Use a separate output directory")
    source_rows = list(csv.DictReader((args.input_dir / "optimized_rigid_poses.csv").open()))
    rows = sorted((r for r in source_rows if r["object_id"] == args.object_id), key=lambda r: int(r["frame"]))
    if args.max_frames is not None:
        rows = rows[:args.max_frames]
    if not rows:
        raise ValueError(f"No poses for object {args.object_id}")
    if args.motion_model == "angular_velocity" and any(
            int(b["frame"]) - int(a["frame"]) != 1 for a, b in zip(rows, rows[1:])):
        raise ValueError("Angular-velocity mode requires consecutive input frames")
    source_mesh = args.input_dir / "object_memory" / f"object_{args.object_id}" / "canonical_mesh.glb"
    mesh = load_mesh(source_mesh)
    if args.mesh_scale <= 0:
        raise ValueError("--mesh-scale must be positive")
    mesh.apply_scale(args.mesh_scale)
    scoring_mesh = mesh.convex_hull if args.convex_hull else mesh
    faces = np.asarray(scoring_mesh.faces, dtype=np.int32)
    vertices = np.asarray(scoring_mesh.vertices, dtype=np.float64)
    if args.camera_metadata:
        if not args.alignment_metadata:
            raise ValueError("--camera-metadata requires --alignment-metadata")
        if args.auto_mask_scale:
            raise ValueError("Do not calibrate mesh scale when using GT alignment")
        camera_payload = json.loads(args.camera_metadata.read_text())
        camera = camera_payload.get("camera", camera_payload)
        k_static = np.asarray(camera["intrinsics"], dtype=np.float64)
        c_static = np.asarray(camera["camera_to_world"], dtype=np.float64)
        c_static[:3, :3] = c_static[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        count = max(int(row["frame"]) for row in rows) + 1
        ks = np.repeat(k_static[None], count, axis=0)
        c2ws = np.repeat(c_static[None], count, axis=0)
        alignment_payload = json.loads(args.alignment_metadata.read_text())
        transform = np.asarray(alignment_payload.get("summary", alignment_payload)["pred_to_gt_transform"], dtype=np.float64)
        if transform.shape != (4, 4):
            raise ValueError("Expected 4x4 prediction-to-GT alignment")
        align_matrix, align_offset = transform[:3, :3], transform[:3, 3]
        align_scale = float(np.cbrt(np.linalg.det(align_matrix)))
        if not np.isfinite(align_scale) or align_scale <= 0:
            raise ValueError("Invalid prediction-to-GT similarity scale")
        align_rotation = align_matrix / align_scale
        image_shape = (int(camera["resolution"][1]), int(camera["resolution"][0]))
    else:
        if args.monst3r_dir is None:
            raise ValueError("Provide --monst3r-dir or --camera-metadata")
        ks = load_intrinsics(args.monst3r_dir / "pred_intrinsics.txt")
        c2ws = load_tum_c2w(args.monst3r_dir / "pred_traj.txt")
        align_matrix, align_offset = np.eye(3), np.zeros(3)
        align_rotation, align_scale = np.eye(3), 1.0
        image_shape = None
    mask_paths = discover_object_masks(args.masks_dir).get(args.object_id, {})
    def pose_translation(row: dict, target: np.ndarray | None, k: np.ndarray,
                         c2w: np.ndarray) -> np.ndarray:
        translation = np.array([float(row[f"translation_{axis}"]) for axis in "xyz"])
        if target is None or not args.align_mask_centers:
            return translation
        camera = (align_matrix @ translation + align_offset - c2w[:3, 3]) @ c2w[:3, :3]
        if camera[2] <= 1e-4:
            return translation
        ys, xs = np.nonzero(target)
        camera[0] = (float(xs.mean()) - k[0, 2]) * camera[2] / k[0, 0]
        camera[1] = (float(ys.mean()) - k[1, 2]) * camera[2] / k[1, 1]
        world = camera @ c2w[:3, :3].T + c2w[:3, 3]
        return np.linalg.solve(align_matrix, world - align_offset)

    if args.auto_mask_scale:
        eligible = [r for r in rows if r.get("valid_observation") == "True"
                    and int(r["frame"]) in mask_paths]
        calibration_rows = eligible[::max(1, len(eligible) // 8)][:8]
        if not calibration_rows:
            raise ValueError("No observed frames available for mask-scale calibration")
        calibration = []
        for row in calibration_rows:
            frame = int(row["frame"])
            shape = image_shape or np.load(args.monst3r_dir / f"frame_{frame:04d}.npy", mmap_mode="r").shape
            target = resize_mask(mask_paths[frame], shape, args.mask_threshold)
            if not target.any():
                continue
            center = pose_translation(row, target, ks[frame], c2ws[frame])
            rotation = np.array([[float(row[f"rotation_{i}{j}"]) for j in range(3)] for i in range(3)])
            calibration.append((frame, shape, target, center, rotation))
        if not calibration:
            raise ValueError("No nonempty calibration masks")
        scales = np.geomspace(0.05, 1.0, 16)
        best_score, adjustment = -1.0, 1.0
        cube_rotations = [g.as_matrix() for g in Rotation.create_group("O")]
        for candidate in scales:
            scores = []
            for frame, shape, target, center, rotation in calibration:
                camera = (align_matrix @ center + align_offset - c2ws[frame, :3, 3]) @ c2ws[frame, :3, :3]
                if camera[2] <= np.max(np.linalg.norm(vertices * candidate, axis=1)) * 1.05:
                    scores.append(0.0)
                    continue
                scores.append(max(iou(render_mask(vertices * candidate * align_scale, faces, align_rotation @ g @ rotation,
                                                  align_matrix @ center + align_offset, ks[frame], c2ws[frame], shape), target)
                                  for g in cube_rotations))
            mean_score = float(np.mean(scores))
            if mean_score > best_score:
                best_score, adjustment = mean_score, float(candidate)
        mesh.apply_scale(adjustment)
        vertices = vertices * adjustment
        print(f"Estimated additional mask scale: {adjustment:.4f} "
              f"(calibration IoU {best_score:.3f}, {len(calibration)} frames)", flush=True)
    else:
        adjustment = 1.0
    project_vertices = vertices * align_scale
    initial_r = np.array([[float(rows[0][f"rotation_{i}{j}"]) for j in range(3)] for i in range(3)])
    # Signed axis permutations provide distinct cuboid-like starting views.
    seeds = [group.as_matrix() @ initial_r for group in Rotation.create_group("O")]
    hypotheses = [Hypothesis(initial_r, None, 0.0, [], [])]
    diagnostics = []
    translations_used = []
    initialized = False
    for ti, row in enumerate(rows):
        frame = int(row["frame"])
        if frame >= len(ks) or frame >= len(c2ws):
            raise ValueError(f"No MonST3R camera for frame {frame}")
        if image_shape is None:
            depth_path = args.monst3r_dir / f"frame_{frame:04d}.npy"
            if not depth_path.is_file():
                raise FileNotFoundError(depth_path)
            shape = np.load(depth_path, mmap_mode="r").shape
        else:
            shape = image_shape
        if len(shape) != 2:
            raise ValueError(f"Expected 2D depth at {depth_path}")
        target = resize_mask(mask_paths[frame], shape, args.mask_threshold) if frame in mask_paths else None
        if target is not None and not target.any():
            target = None
        translation = pose_translation(row, target, ks[frame], c2ws[frame])
        translations_used.append(translation)
        camera_center = (align_matrix @ translation + align_offset - c2ws[frame, :3, 3]) @ c2ws[frame, :3, :3]
        projectable = camera_center[2] > np.max(np.linalg.norm(project_vertices, axis=1)) * 1.05
        if not projectable:
            target = None
        cache: dict[bytes, float] = {}
        def mask_score(r: np.ndarray) -> float:
            key = np.round(r, 6).tobytes()
            if key not in cache:
                rendered = render_mask(project_vertices, faces, align_rotation @ r,
                                       align_matrix @ translation + align_offset,
                                       ks[frame], c2ws[frame], shape)
                cache[key] = iou(rendered, target) if target is not None else 0.0
            return cache[key]
        def candidate_cost(r: np.ndarray, h: Hypothesis) -> float:
            if target is None:
                return h.cost
            motion = angle(r, h.rotation) if ti else 0.0
            acceleration = 0.0
            if h.previous_rotation is not None:
                previous_step = Rotation.from_matrix(h.rotation @ h.previous_rotation.T).as_rotvec()
                current_step = Rotation.from_matrix(r @ h.rotation.T).as_rotvec()
                acceleration = float(np.sum((current_step - previous_step) ** 2))
            speed_weight = args.velocity_speed_weight if args.motion_model == "angular_velocity" else args.motion_weight
            accel_weight = args.velocity_accel_weight if args.motion_model == "angular_velocity" else args.accel_weight
            return h.cost + 1.0 - mask_score(r) + speed_weight * motion * motion + accel_weight * acceleration
        candidates: list[Hypothesis] = []
        first_fit = not initialized and target is not None
        if first_fit:
            proposals = [(seed, hypotheses[0]) for seed in seeds]
            initialized = True
        else:
            proposals = []
            for hypothesis in hypotheses:
                if args.motion_model == "angular_velocity" and hypothesis.previous_rotation is not None:
                    increment = Rotation.from_matrix(
                        hypothesis.rotation @ hypothesis.previous_rotation.T).as_rotvec()
                    predicted = Rotation.from_rotvec(increment).as_matrix() @ hypothesis.rotation
                    proposals.append((predicted, hypothesis))
                proposals.append((hypothesis.rotation, hypothesis))
        for start, parent in proposals:
            best = start.copy()
            best_cost = candidate_cost(best, parent)
            if target is not None:
                for degrees in args.step_degrees:
                    step = math.radians(degrees)
                    for _ in range(2):
                        improved = False
                        for axis in np.eye(3):
                            for sign in (-1, 1):
                                if args.motion_model == "angular_velocity" and not first_fit:
                                    increment = Rotation.from_matrix(best @ parent.rotation.T).as_rotvec()
                                    trial = Rotation.from_rotvec(increment + sign * step * axis).as_matrix() @ parent.rotation
                                else:
                                    trial = Rotation.from_rotvec(sign * step * axis).as_matrix() @ best
                                score = candidate_cost(trial, parent)
                                if score < best_cost - 1e-8:
                                    best, best_cost, improved = trial, score, True
                        if not improved:
                            break
            candidates.append(Hypothesis(best, parent.rotation, best_cost,
                                         parent.rotations + [best], parent.scores + [mask_score(best)]))
        candidates.sort(key=lambda h: h.cost)
        hypotheses = []
        for h in candidates:
            if all(angle(h.rotation, kept.rotation) > math.radians(8) for kept in hypotheses):
                hypotheses.append(h)
            if len(hypotheses) == args.beam_width:
                break
        diagnostics.append({"frame": frame, "mask_available": target is not None, "projectable": bool(projectable),
                            "best_iou": hypotheses[0].scores[-1], "candidate_count": len(hypotheses)})
        print(f"frame {frame:03d}: IoU={hypotheses[0].scores[-1]:.3f} candidates={len(hypotheses)}", flush=True)
    winner = min(hypotheses, key=lambda h: h.cost)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    object_dir = args.output_dir / "dynamic" / f"object_{args.object_id}"
    object_dir.mkdir(parents=True, exist_ok=True)
    output_rows = []
    for index, (row, rotation, mask_iou, translation) in enumerate(
            zip(rows, winner.rotations, winner.scores, translations_used)):
        frame = int(row["frame"])
        posed = mesh.copy()
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        posed.apply_transform(transform)
        posed.export(object_dir / f"frame_{frame:03d}.glb")
        scene = trimesh.Scene()
        scene.add_geometry(posed, geom_name=f"object_{args.object_id}")
        scene.export(args.output_dir / "dynamic" / f"dynamic_scene_frame_{frame:03d}.glb")
        angular_velocity = (Rotation.from_matrix(rotation @ winner.rotations[index - 1].T).as_rotvec() * args.fps
                            if index else np.zeros(3))
        output_rows.append({"frame": frame, "object_id": args.object_id, "mask_iou": mask_iou,
                            "angular_velocity_x": angular_velocity[0],
                            "angular_velocity_y": angular_velocity[1],
                            "angular_velocity_z": angular_velocity[2],
                            "translation_x": translation[0], "translation_y": translation[1],
                            "translation_z": translation[2],
                            **{f"rotation_{i}{j}": rotation[i, j] for i in range(3) for j in range(3)}})
    with (args.output_dir / "mask_rotation_poses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    summary = {"source_postopt": str(args.input_dir.resolve()), "object_id": args.object_id,
               "frames": len(rows), "motion_model": args.motion_model, "fps": args.fps,
               "fixed_translation": not args.align_mask_centers,
               "fixed_depth": True, "mesh_scale": args.mesh_scale * adjustment,
               "mask_source": str(args.masks_dir.resolve()),
               "camera_mode": "gt_aligned_oracle" if args.camera_metadata else "monst3r",
               "camera_metadata": str(args.camera_metadata.resolve()) if args.camera_metadata else None,
               "alignment_metadata": str(args.alignment_metadata.resolve()) if args.alignment_metadata else None,
               "scoring_geometry": "convex_hull" if args.convex_hull else "full_mesh",
               "mean_mask_iou": float(np.mean([x for x, d in zip(winner.scores, diagnostics) if d["mask_available"]]))
               if any(d["mask_available"] for d in diagnostics) else 0.0,
               "trajectory_cost": winner.cost,
               "per_frame": diagnostics}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.output_dir} (mean mask IoU {summary['mean_mask_iou']:.3f})")


if __name__ == "__main__":
    main()
