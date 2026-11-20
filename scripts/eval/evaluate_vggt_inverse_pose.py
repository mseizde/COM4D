#!/usr/bin/env python3
"""Evaluate VGGT virtual-camera motion as inverse rigid-object motion.

For a static physical camera, an object transform O_t produces the same image
motion as a virtual world-to-camera transform E_t = O_t O_0^-1 when the object
is treated as static.  VGGT returns absolute world-to-camera extrinsics, so we
remove its arbitrary first-frame gauge with E_t @ inv(E_0) before comparison.

The evaluation uses a masked RGB sequence: object pixels are retained and all
other pixels are set to black.  Translation is reported after a one-scalar
least-squares fit because VGGT's reconstruction scale is not metric.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VGGT_ROOT = PROJECT_ROOT.parent / "vggt"
if str(VGGT_ROOT) not in sys.path:
    sys.path.insert(0, str(VGGT_ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--masks-dir", type=Path, required=True, help="Per-frame binary masks for the retained rigid object.")
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--object-id", default="asset_0")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=0, help="0 uses every available frame.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    return ap.parse_args()


def frame_index(path: Path) -> int:
    digits = "".join(char for char in path.stem if char.isdigit())
    if not digits:
        raise ValueError(f"Cannot extract frame index from {path}")
    return int(digits)


def quat_xyzw_matrix(quat: list[float]) -> np.ndarray:
    x, y, z, w = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm([x, y, z, w])
    if norm <= 0:
        raise ValueError("Zero-length quaternion")
    x, y, z, w = np.array([x, y, z, w]) / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def object_pose(entry: dict) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = quat_xyzw_matrix(entry["quaternion"])
    pose[:3, 3] = np.asarray(entry["position"], dtype=np.float64)
    return pose


def rotation_angle_degrees(matrix: np.ndarray) -> float:
    cosine = np.clip((np.trace(matrix[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def make_masked_frames(frame_paths: list[Path], masks_dir: Path, output_dir: Path) -> list[Path]:
    masked_dir = output_dir / "masked_input"
    masked_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for frame_path in frame_paths:
        index = frame_index(frame_path)
        mask_path = masks_dir / f"frame_{index:04d}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {frame_path.name}: {mask_path}")
        rgb = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 0
        if rgb.shape[:2] != mask.shape:
            raise ValueError(f"Mask/image shape mismatch: {mask_path} vs {frame_path}")
        masked = np.zeros_like(rgb)
        masked[mask] = rgb[mask]
        destination = masked_dir / frame_path.name
        Image.fromarray(masked).save(destination)
        result.append(destination)
    return result


def gt_relative_object_motion(metadata: dict, object_id: str, frame_indices: list[int]) -> np.ndarray:
    camera_to_world = np.asarray(metadata["camera"]["camera_to_world"], dtype=np.float64)
    # Blender camera (x-right, y-up, -z forward) -> OpenCV (x-right, y-down, z forward).
    blender_camera_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0])
    world_to_camera = blender_camera_to_opencv @ np.linalg.inv(camera_to_world)
    poses_world = [object_pose(metadata["frames"][index]["objects"][object_id]) for index in frame_indices]
    initial = poses_world[0]
    return np.stack([
        world_to_camera @ (pose @ np.linalg.inv(initial)) @ np.linalg.inv(world_to_camera)
        for pose in poses_world
    ])


def main() -> None:
    args = parse_args()
    frames_dir = args.frames_dir.expanduser().resolve()
    masks_dir = args.masks_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    metadata = json.loads(args.metadata.expanduser().read_text())
    frame_paths = sorted(frames_dir.glob("frame_*.png"), key=frame_index)
    if args.max_frames > 0:
        frame_paths = frame_paths[: args.max_frames]
    if len(frame_paths) < 2:
        raise SystemExit("At least two frames are required")
    indices = [frame_index(path) for path in frame_paths]
    if max(indices) >= len(metadata["frames"]):
        raise ValueError("Input frame indices exceed metadata frames")
    masked_paths = make_masked_frames(frame_paths, masks_dir, output_dir)

    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    print(f"Loading VGGT; frames={len(masked_paths)}, device={args.device}, dtype={args.dtype}", flush=True)
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(args.device).eval()
    # Camera poses are the sole output used here. Avoid the substantial DPT
    # point/depth heads so a 48-frame sequence fits comfortably on one GPU.
    model.point_head = None
    model.depth_head = None
    model.track_head = None
    images = load_and_preprocess_images([str(path) for path in masked_paths]).to(args.device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=dtype, enabled=args.device.startswith("cuda") and dtype != torch.float32):
        predictions = model(images)
    extrinsics, intrinsics = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    predicted_absolute = extrinsics[0].float().cpu().numpy()
    predicted = np.concatenate([predicted_absolute, np.broadcast_to(np.array([0, 0, 0, 1.0]), (len(indices), 1, 4))], axis=1)
    predicted_relative = np.stack([pose @ np.linalg.inv(predicted[0]) for pose in predicted])
    gt_relative = gt_relative_object_motion(metadata, args.object_id, indices)

    gt_translation = gt_relative[:, :3, 3]
    predicted_translation = predicted_relative[:, :3, 3]
    denominator = float(np.sum(predicted_translation * predicted_translation))
    translation_scale = float(np.sum(predicted_translation * gt_translation) / denominator) if denominator > 1e-12 else float("nan")
    scaled_translation = predicted_translation * translation_scale
    rows = []
    for local_index, source_index in enumerate(indices):
        rotation_error = rotation_angle_degrees(gt_relative[local_index] @ np.linalg.inv(predicted_relative[local_index]))
        translation_error = float(np.linalg.norm(scaled_translation[local_index] - gt_translation[local_index]))
        rows.append({
            "frame": source_index,
            "gt_displacement": float(np.linalg.norm(gt_translation[local_index])),
            "pred_displacement_unscaled": float(np.linalg.norm(predicted_translation[local_index])),
            "pred_displacement_scaled": float(np.linalg.norm(scaled_translation[local_index])),
            "translation_error_scaled": translation_error,
            "rotation_error_degrees": rotation_error,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_frame.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "sample": metadata.get("scenario"),
        "object_id": args.object_id,
        "num_frames": len(indices),
        "input": "object-visible-mask retained; all other RGB pixels black",
        "pose_convention": "VGGT world_to_camera, OpenCV; normalized as E_t @ inv(E_0)",
        "gt_convention": "object motion relative to frame 0, expressed in the physical OpenCV camera frame",
        "translation_scale_fit": translation_scale,
        "translation_error_scaled_mean": float(np.mean([row["translation_error_scaled"] for row in rows])),
        "translation_error_scaled_final": rows[-1]["translation_error_scaled"],
        "rotation_error_degrees_mean": float(np.mean([row["rotation_error_degrees"] for row in rows])),
        "rotation_error_degrees_final": rows[-1]["rotation_error_degrees"],
        "predicted_world_to_camera": predicted.tolist(),
        "predicted_relative_object_motion": predicted_relative.tolist(),
        "gt_relative_object_motion": gt_relative.tolist(),
        "predicted_intrinsics": intrinsics[0].float().cpu().numpy().tolist(),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key.endswith("mean") or key.endswith("final") or key == "translation_scale_fit"}, indent=2))
    print(f"Wrote {output_dir / 'report.json'} and {output_dir / 'per_frame.csv'}", flush=True)


if __name__ == "__main__":
    main()
