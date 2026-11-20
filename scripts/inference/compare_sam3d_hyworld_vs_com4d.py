#!/usr/bin/env python3
"""Benchmark SAM3D+HY-World pointmap conditioning against plain COM4D.

The script builds a shared single-frame COM4D-style export layout:

  benchmark/gt/<sample>/dynamic/object_000/frame_000.glb
  benchmark/predictions/sam3d_hyworld/<sample>/dynamic/object_000/frame_000.glb
  benchmark/predictions/com4d_plain/<sample>/dynamic/object_000/frame_000.glb

It then computes raw, translation-aligned, and similarity/ICP-aligned metrics and
writes rotating overlay GIFs for pose sanity checks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.utils.metric_utils import (  # noqa: E402
    bbox_iou_3d,
    bbox_overlap_volume,
    bounds_from_mesh_or_scene,
    compute_cd_and_f_score,
    compute_IoU,
    load_mesh_or_scene,
    scene_to_single_mesh,
)
from src.utils.render_utils import export_renderings, render_views_around_mesh  # noqa: E402

DEFAULT_SAMPLE = "0a25c251-7c80-4808-b609-3d6fbae9efad_MasterBedroom-2888_f0000_obj001"
FRONT_TO_RENDER_WORLD = np.array(
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
RENDER_TO_FRONT_WORLD = np.linalg.inv(FRONT_TO_RENDER_WORLD)



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=REPO_ROOT / "assets/sam3d_teacher_audit_3dfront/manifest_hyworld_pointmap.json")
    p.add_argument("--sam3d-predictions", type=Path, default=REPO_ROOT / "assets/sam3d_teacher_audit_3dfront/predictions_hyworld_pointmap")
    p.add_argument("--method-name", default="sam3d_hyworld", help="Name used for the SAM3D prediction row/export directory.")
    p.add_argument("--benchmark-output", type=Path, default=REPO_ROOT / "assets/sam3d_vs_com4d_benchmark")
    p.add_argument("--com4d-output", type=Path, default=REPO_ROOT / "assets/com4d_plain_sam3d_audit")
    p.add_argument("--sample", action="append", help="Sample id to include. Defaults to all samples in manifest.")
    p.add_argument("--variant", default="external_raw")
    p.add_argument("--seed", default="seed_42")
    p.add_argument("--skip-com4d", action="store_true", help="Do not launch COM4D; only reuse existing COM4D exports if present.")
    p.add_argument("--force-com4d", action="store_true", help="Rerun COM4D even if a dynamic object export exists.")
    p.add_argument("--com4d-python", default=sys.executable)
    p.add_argument("--com4d-transformer-dir", type=Path, default=REPO_ROOT / "pretrained_weights/COM4D/transformer_ema")
    p.add_argument("--com4d-extra-arg", action="append", default=[], help="Extra arg token for src/inference_com4d.py; repeat for multiple tokens.")
    p.add_argument("--scene-steps", type=int, default=50)
    p.add_argument("--dynamic-steps", type=int, default=50)
    p.add_argument("--image-size", type=int, default=518)
    p.add_argument("--num-samples", type=int, default=10000)
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--skip-voxel-iou", action="store_true")
    p.add_argument("--render-views", type=int, default=36)
    p.add_argument("--render-size", type=int, default=512)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--gt-world-basis", choices=("front_to_render", "raw"), default="raw", help="Convert GT 3D-FRONT meshes into the render-world basis before metrics/visuals.")
    p.add_argument("--sam3d-world-basis", choices=("render_to_front", "raw"), default="render_to_front", help="Convert SAM metric-world exports back into original 3D-FRONT world for comparison with GT/COM4D.")
    return p.parse_args()


def load_scene_mesh(path: Path) -> trimesh.Trimesh:
    return scene_to_single_mesh(load_mesh_or_scene(path)).copy()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def copy_mesh(src: Path, dst: Path) -> None:
    ensure_parent(dst)
    shutil.copyfile(src, dst)


def sample_record_map(manifest: dict[str, Any], wanted: set[str] | None) -> dict[str, dict[str, Any]]:
    out = {}
    for sample in manifest.get("samples", []):
        sid = str(sample["id"])
        if wanted is None or sid in wanted:
            out[sid] = sample
    missing = (wanted or set()) - set(out)
    if missing:
        raise KeyError(f"Unknown sample ids: {sorted(missing)}")
    return out


def safe_open_rgba(sample: dict[str, Any], fallback_dirs: list[Path]) -> Image.Image:
    # Prefer local audit copies because the original 3D-FRONT render stores RGB
    # in fully transparent pixels; feeding that directly to COM4D produces
    # colored noise in the background.
    for directory in fallback_dirs:
        candidate = directory / "gt_image_rgba.png"
        if candidate.exists():
            return Image.open(candidate).convert("RGBA")
    try:
        return Image.open(sample["image"]).convert("RGBA")
    except (FileNotFoundError, PermissionError):
        raise


def rgba_to_rgb_on_background(image: Image.Image, background=(0, 0, 0)) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
    alpha = rgba[..., 3:4] / 255.0
    bg = np.zeros_like(rgba[..., :3])
    bg[..., 0] = background[0]
    bg[..., 1] = background[1]
    bg[..., 2] = background[2]
    rgb = rgba[..., :3] * alpha + bg * (1.0 - alpha)
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), mode="RGB")


def prepare_com4d_input(sample: dict[str, Any], input_dir: Path, fallback_dirs: list[Path]) -> None:
    frames_dir = input_dir / "frames"
    masks_dir = input_dir / "masks"
    masks_static_dir = input_dir / "masks_static"
    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    masks_static_dir.mkdir(parents=True, exist_ok=True)
    image = rgba_to_rgb_on_background(safe_open_rgba(sample, fallback_dirs), background=(0, 0, 0))
    mask = Image.open(sample["mask"]).convert("L")
    static_mask = Image.fromarray(255 - np.asarray(mask, dtype=np.uint8))
    image.save(frames_dir / "frame_000.png")
    mask.save(masks_dir / "frame_000_object_001.png")
    static_mask.save(masks_static_dir / "frame_000_object_000.png")


def dynamic_object_frame(export_dir: Path) -> Path | None:
    object_frames = sorted((export_dir / "dynamic").glob("object_*/frame_*.glb"))
    if object_frames:
        return object_frames[0]
    scene_frames = sorted((export_dir / "dynamic").glob("dynamic_scene_frame_*.glb"))
    return scene_frames[0] if scene_frames else None



def compatible_transformer_dir(transformer_dir: Path, work_dir: Path) -> Path:
    config_path = transformer_dir / "config.json"
    if not config_path.exists():
        return transformer_dir
    data = json.loads(config_path.read_text())
    num_layers = int(data.get("num_layers", 0) or 0)
    spatial = [int(x) for x in data.get("spatial_global_attn_block_ids", [])]
    temporal = [int(x) for x in data.get("temporal_global_attn_block_ids", [])]
    has_invalid = any(x < 0 or (num_layers and x >= num_layers) for x in spatial + temporal)
    has_overlap = bool(set(spatial).intersection(temporal))
    if data.get("explicit_axial_roles") is not None and not has_invalid and not has_overlap:
        return transformer_dir
    if not (spatial or temporal or data.get("global_attn_block_ids")):
        return transformer_dir

    patched = work_dir / "com4d_transformer_compat"
    if patched.exists():
        shutil.rmtree(patched)
    shutil.copytree(transformer_dir, patched)
    data = json.loads((patched / "config.json").read_text())
    if num_layers <= 0:
        num_layers = int(data.get("num_layers", 21))
    # Current transformer requires exactly one axial role per listed layer.
    # Older COM4D checkpoints stored overlapping legacy fields; preserve the
    # intended even/odd split and drop out-of-range legacy ids.
    spatial = [x for x in data.get("spatial_global_attn_block_ids", data.get("global_attn_block_ids", [])) if 0 <= int(x) < num_layers]
    spatial_set = {int(x) for x in spatial}
    temporal = [int(x) for x in data.get("temporal_global_attn_block_ids", []) if 0 <= int(x) < num_layers and int(x) not in spatial_set]
    if not temporal:
        temporal = [x for x in range(num_layers) if x not in spatial_set]
    data["explicit_axial_roles"] = {"spatial": [int(x) for x in spatial], "temporal": [int(x) for x in temporal]}
    data["spatial_global_attn_block_ids"] = data["explicit_axial_roles"]["spatial"]
    data["temporal_global_attn_block_ids"] = data["explicit_axial_roles"]["temporal"]
    data.pop("global_attn_block_id_range", None)
    (patched / "config.json").write_text(json.dumps(data, indent=2) + "\n")
    return patched

def run_com4d(sample_id: str, sample: dict[str, Any], args: argparse.Namespace, fallback_dirs: list[Path]) -> Path | None:
    export_dir = args.com4d_output / sample_id
    existing = dynamic_object_frame(export_dir)
    if existing is not None and not args.force_com4d:
        return existing
    if args.skip_com4d:
        return existing

    input_dir = args.benchmark_output / "inputs" / sample_id
    prepare_com4d_input(sample, input_dir, fallback_dirs)
    transformer_dir = compatible_transformer_dir(args.com4d_transformer_dir, args.benchmark_output)
    command = [
        args.com4d_python,
        str(REPO_ROOT / "src/inference_com4d.py"),
        "--frames_dir", str(input_dir / "frames"),
        "--masks_dir", str(input_dir / "masks"),
        "--masks_static_dir", str(input_dir / "masks_static"),
        "--output_dir", str(args.com4d_output),
        "--transformer_dir", str(transformer_dir),
        "--tag", sample_id,
        "--no-timestamp-output",
        "--object_only_condition",
        "--scene_num_parts", "1",
        "--dynamic_num_parts", "1",
        "--first_frame_index", "0",
        "--frames_start_idx", "0",
        "--frames_end_idx", "1",
        "--scene_steps", str(args.scene_steps),
        "--dynamic_steps", str(args.dynamic_steps),
        "--image_size", str(args.image_size),
        "--animation",
        "--no-render_predicted_room",
    ]
    command.extend(args.com4d_extra_arg)
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return dynamic_object_frame(export_dir)


def run_sam3d_metric_export(args: argparse.Namespace, sample_id: str, output_dir: Path) -> Path:
    expected = output_dir / sample_id / args.variant / args.seed / "predicted_metric_world.glb"
    if expected.exists() and not args.overwrite:
        return expected
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/inference/evaluate_sam3d_teacher_audit.py"),
        "--manifest", str(args.manifest),
        "--predictions", str(args.sam3d_predictions),
        "--output-dir", str(output_dir),
        "--sample", sample_id,
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    if not expected.exists():
        raise FileNotFoundError(f"SAM3D metric/world mesh was not produced: {expected}")
    return expected


def export_layout(sample_id: str, method: str, mesh_path: Path, root: Path, transform: np.ndarray | None = None) -> Path:
    out_root = root / "predictions" / method / sample_id
    object_path = out_root / "dynamic/object_000/frame_000.glb"
    scene_path = out_root / "dynamic/dynamic_scene_frame_000.glb"
    if transform is None:
        copy_mesh(mesh_path, object_path)
        copy_mesh(mesh_path, scene_path)
    else:
        mesh = load_scene_mesh(mesh_path)
        mesh.apply_transform(transform)
        ensure_parent(object_path)
        mesh.export(object_path)
        mesh.export(scene_path)
    return out_root


def matrix4(linear: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = linear
    return out


def export_gt_layout(sample_id: str, sample: dict[str, Any], root: Path, basis: str) -> Path:
    out_root = root / "gt" / sample_id
    object_path = out_root / "dynamic/object_000/frame_000.glb"
    scene_path = out_root / "dynamic/dynamic_scene_frame_000.glb"
    gt_path = Path(sample["gt"]["world_mesh"])
    if basis == "raw":
        copy_mesh(gt_path, object_path)
        copy_mesh(gt_path, scene_path)
    else:
        mesh = load_scene_mesh(gt_path)
        mesh.apply_transform(matrix4(FRONT_TO_RENDER_WORLD))
        ensure_parent(object_path)
        mesh.export(object_path)
        mesh.export(scene_path)
    (out_root / "gt_world_basis.json").write_text(json.dumps({"basis": basis, "front_to_render_world": matrix4(FRONT_TO_RENDER_WORLD).tolist()}, indent=2) + "\n")
    return out_root


def translation_transform(pred_mesh: trimesh.Trimesh, gt_mesh: trimesh.Trimesh) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = gt_mesh.bounds.mean(axis=0) - pred_mesh.bounds.mean(axis=0)
    return t


def similarity_icp_transform(pred_mesh: trimesh.Trimesh, gt_mesh: trimesh.Trimesh, max_points: int = 2048) -> np.ndarray:
    pred = deterministic_points(pred_mesh, max_points)
    gt = deterministic_points(gt_mesh, max_points)
    if len(pred) == 0 or len(gt) == 0:
        return np.eye(4, dtype=np.float64)
    matrix, _transformed, _cost = trimesh.registration.icp(pred, gt, threshold=1e-6, max_iterations=50, scale=True)
    return np.asarray(matrix, dtype=np.float64)


def deterministic_points(mesh: trimesh.Trimesh, max_points: int) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) <= max_points:
        return vertices
    order = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
    return vertices[order[np.linspace(0, len(order) - 1, max_points, dtype=np.int64)]]


def transformed_mesh(mesh: trimesh.Trimesh, transform: np.ndarray) -> trimesh.Trimesh:
    out = mesh.copy()
    out.apply_transform(transform)
    return out


def voxel_iou(pred_mesh: trimesh.Trimesh, gt_mesh: trimesh.Trimesh, skip: bool) -> float:
    if skip:
        return float("nan")
    try:
        return float(compute_IoU(pred_mesh, gt_mesh, num_grids=64, scale=2.0))
    except Exception:
        return float("nan")


def metrics_for(pred_path: Path, gt_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    pred_raw = load_scene_mesh(pred_path)
    gt = load_scene_mesh(gt_path)
    transforms = {
        "raw": np.eye(4, dtype=np.float64),
        "translation": translation_transform(pred_raw, gt),
        "similarity": similarity_icp_transform(pred_raw, gt),
    }
    row: dict[str, Any] = {
        "pred_path": str(pred_path),
        "gt_path": str(gt_path),
        "raw_center_error": float(np.linalg.norm(pred_raw.bounds.mean(axis=0) - gt.bounds.mean(axis=0))),
    }
    for family, transform in transforms.items():
        pred = transformed_mesh(pred_raw, transform)
        cd, f_score = compute_cd_and_f_score(pred, gt, num_samples=args.num_samples, threshold=args.threshold, metric="l2")
        row[f"{family}_chamfer"] = float(cd)
        row[f"{family}_f_score"] = float(f_score)
        row[f"{family}_bbox_iou"] = float(bbox_iou_3d(bounds_from_mesh_or_scene(pred), bounds_from_mesh_or_scene(gt)))
        row[f"{family}_bbox_overlap_volume"] = float(bbox_overlap_volume(bounds_from_mesh_or_scene(pred), bounds_from_mesh_or_scene(gt)))
        row[f"{family}_voxel_iou"] = voxel_iou(pred, gt, args.skip_voxel_iou)
        row[f"{family}_center_error"] = float(np.linalg.norm(pred.bounds.mean(axis=0) - gt.bounds.mean(axis=0)))
    return row


def color_mesh(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
    out = mesh.copy()
    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=np.tile(np.asarray(rgba, dtype=np.uint8), (len(out.vertices), 1)))
    return out


def add_label_card(scene: trimesh.Scene, text: str, origin: np.ndarray) -> None:
    # Trimesh text geometry is not always available; keep labels in GIF panels instead.
    return None


def combined_scene(meshes: dict[str, trimesh.Trimesh], mode: str = "overlay") -> trimesh.Scene:
    colors = {
        "gt": (40, 200, 80, 180),
        "sam3d_hyworld": (230, 60, 50, 170),
        "sam3d_gt_visible": (230, 60, 50, 170),
        "com4d_plain": (50, 100, 240, 170),
    }
    scene = trimesh.Scene()
    if mode == "side_by_side":
        extents = [mesh.extents for mesh in meshes.values() if len(mesh.vertices)]
        spacing = float(np.max([e[0] for e in extents])) * 1.8 if extents else 1.0
        offsets = {key: spacing for key in meshes}
        offsets.update({"com4d_plain": -spacing, "gt": 0.0})
    else:
        offsets = {key: 0.0 for key in meshes}
    for key, mesh in meshes.items():
        colored = color_mesh(mesh, colors.get(key, (180, 180, 180, 180)))
        colored.apply_translation([offsets.get(key, 0.0), 0.0, 0.0])
        scene.add_geometry(colored, geom_name=key)
    return scene


def label_frames(frames: list[Image.Image], title: str) -> list[Image.Image]:
    out = []
    for frame in frames:
        image = frame.convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, image.width, 24], fill=(255, 255, 255))
        draw.text((8, 6), title, fill=(0, 0, 0))
        out.append(image)
    return out


def render_visuals(sample_id: str, mesh_paths: dict[str, Path], out_dir: Path, args: argparse.Namespace) -> dict[str, str]:
    meshes = {key: load_scene_mesh(path) for key, path in mesh_paths.items() if path is not None and path.exists()}
    if "gt" not in meshes or len(meshes) < 2:
        return {}
    visual_dir = out_dir / "visuals" / sample_id
    visual_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for mode, title in (("overlay", "Overlay: GT green, SAM3D red, COM4D blue"), ("side_by_side", "Side by side: COM4D, GT, SAM3D")):
        scene = combined_scene(meshes, mode=mode)
        glb_path = visual_dir / f"{mode}.glb"
        gif_path = visual_dir / f"{mode}_orbit.gif"
        scene.export(glb_path)
        frames = render_views_around_mesh(
            scene,
            num_views=args.render_views,
            image_size=(args.render_size, args.render_size),
            light_intensity=5.0,
            bg_color=(255, 255, 255, 255),
            return_type="pil",
        )
        export_renderings(label_frames(frames, title), str(gif_path), fps=12)
        outputs[f"{mode}_glb"] = str(glb_path)
        outputs[f"{mode}_gif"] = str(gif_path)
    return outputs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    finite = [v for v in values if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    wanted = set(args.sample) if args.sample else None
    samples = sample_record_map(manifest, wanted)
    args.benchmark_output.mkdir(parents=True, exist_ok=True)
    sam_metric_dir = args.benchmark_output / "sam3d_metric_world"

    rows: list[dict[str, Any]] = []
    visual_index: dict[str, Any] = {}
    for sample_id, sample in samples.items():
        sam_pred_dir = args.sam3d_predictions / sample_id / args.variant / args.seed
        fallback_dirs = [sam_pred_dir]
        gt_root = export_gt_layout(sample_id, sample, args.benchmark_output, args.gt_world_basis)
        gt_path = gt_root / "dynamic/object_000/frame_000.glb"

        sam_metric_mesh = run_sam3d_metric_export(args, sample_id, sam_metric_dir)
        sam_transform = matrix4(RENDER_TO_FRONT_WORLD) if args.sam3d_world_basis == "render_to_front" else None
        sam_root = export_layout(sample_id, args.method_name, sam_metric_mesh, args.benchmark_output, sam_transform)
        sam_path = sam_root / "dynamic/object_000/frame_000.glb"

        com4d_src = run_com4d(sample_id, sample, args, fallback_dirs)
        com4d_path = None
        if com4d_src is not None and Path(com4d_src).exists():
            com4d_root = export_layout(sample_id, "com4d_plain", Path(com4d_src), args.benchmark_output)
            com4d_path = com4d_root / "dynamic/object_000/frame_000.glb"

        for method, pred_path in ((args.method_name, sam_path), ("com4d_plain", com4d_path)):
            if pred_path is None or not Path(pred_path).exists():
                rows.append({"sample_id": sample_id, "method": method, "status": "missing"})
                continue
            row = metrics_for(Path(pred_path), gt_path, args)
            row.update({"sample_id": sample_id, "method": method, "status": "ok"})
            rows.append(row)

        visual_index[sample_id] = render_visuals(
            sample_id,
            {"gt": gt_path, args.method_name: sam_path, "com4d_plain": com4d_path} if com4d_path else {"gt": gt_path, args.method_name: sam_path},
            args.benchmark_output,
            args,
        )

    metrics_csv = args.benchmark_output / "metrics.csv"
    write_csv(metrics_csv, rows)
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    summary: dict[str, Any] = {"num_rows": len(rows), "num_ok_rows": len(ok_rows), "visuals": visual_index}
    for method in sorted({row.get("method") for row in ok_rows}):
        method_rows = [row for row in ok_rows if row.get("method") == method]
        for key in ("raw_chamfer", "raw_bbox_iou", "raw_center_error", "translation_chamfer", "similarity_chamfer", "similarity_f_score", "similarity_bbox_iou"):
            summary[f"{method}_{key}_mean"] = mean([float(row[key]) for row in method_rows if key in row])
    summary_path = args.benchmark_output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {metrics_csv}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
