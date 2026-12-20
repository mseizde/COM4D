#!/usr/bin/env python3
"""Prepare synchronized BEHAVE video windows for COM4D evaluation.

The generated directory intentionally follows the evaluator's prepared-HUMOTO
interface.  Object fits are in Kinect-1/OpenCV coordinates in BEHAVE.  This
script first moves them to the selected Kinect and then applies diag(-1,-1,1),
yielding COM4D/PyTorch3D camera coordinates (x left, y up, z forward).

When ``--parts both`` is used, object_000 is the person and object_001 is the
rigid object.  The rigid object is still presented to COM4D as a generic
dynamic/deformable part; no rigid-canonical inference is implied.  The bundled
GT GLBs contain the fitted object only because reconstructing the human fit
requires the separately licensed SMPL-H model.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw


TEMPLATE_MESHES = {
    "backpack": "backpack_f1000.ply",
    "basketball": "basketball_f1000.ply",
    "boxlarge": "boxlarge_f1000.ply",
    "boxtiny": "boxtiny_f1000.ply",
    "boxlong": "boxlong_f1000.ply",
    "boxsmall": "boxsmall_f1000.ply",
    "boxmedium": "boxmedium_f1000.ply",
    "chairblack": "chairblack_f2500.ply",
    "chairwood": "chairwood_f2500.ply",
    "monitor": "monitor_closed_f1000.ply",
    "keyboard": "keyboard_f1000.ply",
    "plasticcontainer": "plasticcontainer_f1000.ply",
    "stool": "stool_f1000.ply",
    "tablesquare": "tablesquare_f2000.ply",
    "toolbox": "toolbox_f1000.ply",
    "suitcase": "suitcase_f1000.ply",
    "tablesmall": "tablesmall_f1000.ply",
    "yogamat": "yogamat_f1000.ply",
    "yogaball": "yogaball_f1000.ply",
    "trashbin": "trashbin_f1000.ply",
}

# OpenCV/Kinect camera: x right, y down, z forward.  COM4D/PyTorch3D camera:
# x left, y up, z forward.  This is BEHAVE data.utils.rotate_yaxis().
OPENCV_TO_COM4D = np.diag([-1.0, -1.0, 1.0])


@dataclass(frozen=True)
class Match:
    video_index: int
    video_time: float
    gt_index: int
    gt_time: float
    error: float
    time_name: str
    object_mask: Path
    person_mask: Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--behave-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--sequence", action="append", required=True,
                   help="BEHAVE sequence name; repeat for multiple sequences")
    p.add_argument("--camera", type=int, default=0, choices=range(4))
    p.add_argument("--window", default="window00")
    p.add_argument("--num-frames", type=int, default=32)
    p.add_argument("--stride", type=int, default=3,
                   help="Decoded-video-frame stride; 3 gives about 10 fps")
    p.add_argument("--start-time", type=float,
                   help="BEHAVE time in seconds; otherwise use --window-selection")
    p.add_argument("--window-selection", choices=("motion", "first"), default="motion")
    p.add_argument("--max-time-error", type=float, default=0.02)
    p.add_argument("--parts", choices=("object", "both"), default="both")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-overlays", action="store_true")
    return p.parse_args()


def time_to_float(value: Any) -> float:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("t"):
            value = value[1:]
    return float(value)


def load_video_times(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload["color"] if isinstance(payload, dict) else payload
    times = np.asarray(values, dtype=np.float64)
    # BEHAVE raw timestamps are integer microseconds.
    if times.size and np.nanmedian(np.abs(times)) > 1e3:
        times = times / 1e6
    return times


def object_category(sequence: str) -> str:
    tokens = sequence.split("_")
    if len(tokens) < 3:
        raise ValueError(f"Cannot infer object category from sequence: {sequence}")
    category = tokens[2]
    if category not in TEMPLATE_MESHES:
        raise ValueError(f"Unknown BEHAVE object category {category!r} in {sequence}")
    return category


def nearest_index(sorted_values: np.ndarray, value: float) -> int:
    pos = int(np.searchsorted(sorted_values, value))
    candidates = [max(0, min(len(sorted_values) - 1, pos - 1)),
                  max(0, min(len(sorted_values) - 1, pos))]
    return min(candidates, key=lambda idx: abs(float(sorted_values[idx]) - value))


def build_matches(
    video_times: np.ndarray,
    gt_names: list[str],
    masks_dir: Path,
    camera: int,
    max_error: float,
) -> list[Match]:
    gt_times = np.asarray([time_to_float(x) for x in gt_names], dtype=np.float64)
    matches: list[Match] = []
    for video_index, video_time in enumerate(video_times):
        gt_index = nearest_index(gt_times, float(video_time))
        error = abs(float(video_time) - float(gt_times[gt_index]))
        time_name = gt_names[gt_index]
        obj = masks_dir / f"{time_name}-k{camera}.obj_rend_mask.png"
        person = masks_dir / f"{time_name}-k{camera}.person_mask.png"
        if error <= max_error and obj.is_file():
            matches.append(Match(video_index, float(video_time), gt_index,
                                 float(gt_times[gt_index]), error, time_name, obj, person))
    return matches


def rotvec_matrix(rotvec: np.ndarray) -> np.ndarray:
    matrix, _ = cv2.Rodrigues(np.asarray(rotvec, dtype=np.float64).reshape(3, 1))
    return matrix


def select_window(
    matches: list[Match],
    angles: np.ndarray,
    trans: np.ndarray,
    num_frames: int,
    stride: int,
    start_time: float | None,
    mode: str,
) -> list[Match]:
    by_video = {item.video_index: item for item in matches}
    starts = []
    for item in matches:
        chosen = [by_video.get(item.video_index + k * stride) for k in range(num_frames)]
        if all(x is not None for x in chosen):
            starts.append(chosen)  # type: ignore[arg-type]
    if start_time is not None:
        starts = [window for window in starts if window[0].video_time >= start_time]
        if not starts:
            raise ValueError(f"No complete valid window starts at or after {start_time:.3f}s")
        return min(starts, key=lambda window: abs(window[0].video_time - start_time))
    if not starts:
        raise ValueError(
            f"No complete {num_frames}-frame window at decoded-frame stride {stride}; "
            "try fewer frames or a larger --max-time-error"
        )
    if mode == "first":
        return starts[0]

    def motion_score(window: list[Match]) -> float:
        ids = [x.gt_index for x in window]
        xyz = np.asarray(trans[ids], dtype=np.float64)
        translation = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
        rotation = 0.0
        mats = [rotvec_matrix(angles[idx]) for idx in ids]
        for before, after in zip(mats, mats[1:]):
            cosine = np.clip((np.trace(after @ before.T) - 1.0) / 2.0, -1.0, 1.0)
            rotation += math.acos(float(cosine))
        # One radian contributes roughly like 10 cm of translation.
        return translation + 0.1 * rotation

    return max(starts, key=motion_score)


def load_camera_transform(behave_root: Path, date: str, camera: int) -> tuple[np.ndarray, np.ndarray]:
    config_path = behave_root / "calibs" / date / "config" / str(camera) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    local_to_world = np.eye(4, dtype=np.float64)
    local_to_world[:3, :3] = np.asarray(config["rotation"], dtype=np.float64).reshape(3, 3)
    local_to_world[:3, 3] = np.asarray(config["translation"], dtype=np.float64)
    world_to_local = np.linalg.inv(local_to_world)
    return world_to_local[:3, :3], world_to_local[:3, 3]


def transform_points(points: np.ndarray, linear: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ linear.T + offset


def load_centered_full_mesh(behave_root: Path, category: str) -> tuple[trimesh.Trimesh, np.ndarray]:
    folder = behave_root / "objects" / category
    simplified = trimesh.load(folder / TEMPLATE_MESHES[category], force="mesh", process=False)
    full = trimesh.load(folder / f"{category}.obj", force="mesh", process=False)
    if not isinstance(simplified, trimesh.Trimesh) or not isinstance(full, trimesh.Trimesh):
        raise TypeError(f"Expected mesh templates for {category}")
    # Official BEHAVE parse_obj_pose.py centers both scans using the mean of
    # the simplified registration template, not the raw OBJ's own mean.
    center = np.asarray(simplified.vertices, dtype=np.float64).mean(axis=0)
    full = full.copy()
    full.vertices = np.asarray(full.vertices, dtype=np.float64) - center
    return full, center


def load_intrinsics(behave_root: Path, camera: int) -> dict[str, float]:
    path = behave_root / "calibs" / "intrinsics" / str(camera) / "calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))["color"]


def draw_overlay(image_path: Path, mesh_camera_opencv: trimesh.Trimesh,
                 intr: dict[str, float], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    vertices = np.asarray(mesh_camera_opencv.vertices, dtype=np.float64)
    valid = vertices[:, 2] > 1e-5
    vertices = vertices[valid]
    if not len(vertices):
        image.save(output_path)
        return
    xyz = vertices.reshape(-1, 1, 3)
    camera_matrix = np.array([[intr["fx"], 0.0, intr["cx"]],
                              [0.0, intr["fy"], intr["cy"]],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
    distortion = np.asarray([
        intr.get("k1", 0.0), intr.get("k2", 0.0), intr.get("p1", 0.0),
        intr.get("p2", 0.0), intr.get("k3", 0.0), intr.get("k4", 0.0),
        intr.get("k5", 0.0), intr.get("k6", 0.0),
    ], dtype=np.float64)
    pixels, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), camera_matrix, distortion)
    pixels = pixels.reshape(-1, 2)
    h, w = np.asarray(image).shape[:2]
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
    pixels = pixels[inside]
    # A deterministic subsample keeps the overlay readable for dense scans.
    if len(pixels) > 10000:
        pixels = pixels[:: max(1, len(pixels) // 10000)]
    draw = ImageDraw.Draw(image)
    for x, y in pixels:
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255, 32, 32))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def copy_mask(source: Path, destination: Path) -> None:
    mask = Image.open(source).convert("L")
    # Some masks are antialiased renderings. COM4D expects an unambiguous binary mask.
    mask = mask.point(lambda value: 255 if value > 0 else 0, mode="L")
    destination.parent.mkdir(parents=True, exist_ok=True)
    mask.save(destination)


def prepare_sequence(args: argparse.Namespace, sequence: str) -> str:
    root = args.behave_root.expanduser().resolve()
    date = sequence.split("_")[0]
    camera = int(args.camera)
    sample = f"{sequence}_k{camera}_{args.window}"
    input_dir = args.output_root.expanduser().resolve() / "humoto_input" / sample
    gt_dir = args.output_root.expanduser().resolve() / "humoto_gt" / sample
    if (input_dir.exists() or gt_dir.exists()) and not args.overwrite:
        raise FileExistsError(f"Output exists for {sample}; pass --overwrite to replace it")
    if input_dir.exists():
        shutil.rmtree(input_dir)
    if gt_dir.exists():
        shutil.rmtree(gt_dir)
    frames_dir = input_dir / "frames"
    masks_out = input_dir / "masks"
    (input_dir / "masks_static").mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    video = root / "raw_video" / date / f"{sequence}.{camera}.color.mp4"
    time_json = root / "raw_timestamps" / date / f"{sequence}.{camera}.time.json"
    masks_dir = root / "masks" / date / sequence
    params_path = root / sequence / "object_fit_all.npz"
    for required in (video, time_json, masks_dir, params_path):
        if not required.exists():
            raise FileNotFoundError(required)

    params = np.load(params_path, allow_pickle=False)
    angles = np.asarray(params["angles"], dtype=np.float64)
    translations = np.asarray(params["trans"], dtype=np.float64)
    gt_names = [str(x) for x in params["frame_times"].tolist()]
    video_times = load_video_times(time_json)
    matches = build_matches(video_times, gt_names, masks_dir, camera, args.max_time_error)
    window = select_window(matches, angles, translations, args.num_frames, args.stride,
                           args.start_time, args.window_selection)

    category = object_category(sequence)
    canonical_mesh, template_center = load_centered_full_mesh(root, category)
    world_to_camera_R, world_to_camera_t = load_camera_transform(root, date, camera)
    intrinsics = load_intrinsics(root, camera)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video}")

    frame_metadata = []
    try:
        for out_idx, item in enumerate(window):
            capture.set(cv2.CAP_PROP_POS_FRAMES, item.video_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not decode video frame {item.video_index} from {video}")
            frame_path = frames_dir / f"frame_{out_idx:04d}.png"
            if not cv2.imwrite(str(frame_path), frame):
                raise RuntimeError(f"Could not write {frame_path}")

            mask_index = 0
            if args.parts == "both":
                if not item.person_mask.is_file():
                    raise FileNotFoundError(item.person_mask)
                copy_mask(item.person_mask, masks_out / f"frame_{out_idx:04d}_object_000.png")
                mask_index = 1
            copy_mask(item.object_mask, masks_out / f"frame_{out_idx:04d}_object_{mask_index:03d}.png")

            rotation = rotvec_matrix(angles[item.gt_index])
            vertices_world = transform_points(canonical_mesh.vertices, rotation, translations[item.gt_index])
            vertices_cv = transform_points(vertices_world, world_to_camera_R, world_to_camera_t)
            vertices_com4d = vertices_cv @ OPENCV_TO_COM4D.T
            mesh_cv = canonical_mesh.copy()
            mesh_cv.vertices = vertices_cv
            mesh_com4d = canonical_mesh.copy()
            mesh_com4d.vertices = vertices_com4d
            mesh_com4d.export(gt_dir / f"frame_{out_idx:04d}.glb")
            if not args.no_overlays:
                draw_overlay(frame_path, mesh_cv, intrinsics,
                             input_dir / "overlays" / f"frame_{out_idx:04d}.png")

            frame_metadata.append({
                "output_index": out_idx,
                "decoded_video_index": item.video_index,
                "video_time_seconds": item.video_time,
                "gt_index": item.gt_index,
                "gt_frame_time": item.time_name,
                "gt_time_seconds": item.gt_time,
                "match_error_seconds": item.error,
                "object_axis_angle_world": angles[item.gt_index].tolist(),
                "object_translation_world": translations[item.gt_index].tolist(),
                "object_mask_source": str(item.object_mask),
                "person_mask_source": str(item.person_mask) if args.parts == "both" else None,
            })
    finally:
        capture.release()

    metadata = {
        "sample": sample,
        "dataset": "BEHAVE",
        "sequence": sequence,
        "date": date,
        "camera": camera,
        "category": category,
        "parts": ["person", "object"] if args.parts == "both" else ["object"],
        "mask_object_indices": {"person": 0, "object": 1} if args.parts == "both" else {"object": 0},
        "gt_glb_parts": ["object"],
        "gt_human_note": "SMPL-H is not bundled; frame GLBs contain only the registered rigid object.",
        "num_frames": len(window),
        "decoded_frame_stride": int(args.stride),
        "nominal_inference_fps": 30.0 / float(args.stride),
        "window_selection": "start_time" if args.start_time is not None else args.window_selection,
        "max_match_error_seconds": float(args.max_time_error),
        "source_video": str(video),
        "source_timestamp_json": str(time_json),
        "source_object_params": str(params_path),
        "canonical_full_mesh": str(root / "objects" / category / f"{category}.obj"),
        "canonical_registration_mesh": str(root / "objects" / category / TEMPLATE_MESHES[category]),
        "template_center_from_registration_mesh": template_center.tolist(),
        "world_definition": "BEHAVE Kinect-1 color-camera coordinates",
        "gt_coordinate_convention": "COM4D/PyTorch3D camera: x-left, y-up, z-forward",
        "opencv_to_com4d": OPENCV_TO_COM4D.tolist(),
        "world_to_selected_opencv_camera": {
            "rotation": world_to_camera_R.tolist(), "translation": world_to_camera_t.tolist()
        },
        "color_intrinsics": intrinsics,
        "frames": frame_metadata,
    }
    for directory in (input_dir, gt_dir):
        (directory / "behave_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Prepared {sample}: {len(window)} frames, {window[0].video_time:.3f}s to "
          f"{window[-1].video_time:.3f}s -> {input_dir}", flush=True)
    return sample


def main() -> None:
    args = parse_args()
    if args.num_frames <= 0 or args.stride <= 0:
        raise SystemExit("--num-frames and --stride must be positive")
    if not 0.0 < args.max_time_error <= 0.1:
        raise SystemExit("--max-time-error must be in (0, 0.1]")
    samples = [prepare_sequence(args, sequence) for sequence in args.sequence]
    print("Prepared samples:\n  " + "\n  ".join(samples), flush=True)


if __name__ == "__main__":
    main()
