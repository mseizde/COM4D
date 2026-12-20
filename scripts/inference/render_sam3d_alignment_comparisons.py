#!/usr/bin/env python3
"""Render RGB/GT-mask/SAM-mask alignment sheets for saved audit predictions."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


GLB_TO_SAM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
OPENCV_TO_SAM_CAMERA = np.diag([-1.0, -1.0, 1.0])


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def load_mesh(path):
    scene = trimesh.load(path, force="scene")
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy(); mesh.apply_transform(transform); meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def silhouette(mesh, prediction, angle_x, shape):
    vertices = posed_sam_vertices(mesh, prediction)
    return silhouette_from_vertices(vertices, mesh.faces, angle_x, shape)


def posed_sam_vertices(mesh, prediction):
    rotation = quaternion_matrix(prediction["rotation_wxyz"]).T
    scale = np.asarray(prediction["scale"], dtype=np.float64).reshape(3)
    translation = np.asarray(prediction["translation"], dtype=np.float64).reshape(3)
    return mesh.vertices @ (rotation @ np.diag(scale) @ GLB_TO_SAM).T + translation


def silhouette_from_vertices(vertices, faces, angle_x, shape):
    h, w = shape
    focal = 0.5 * w / math.tan(0.5 * angle_x)
    z = vertices[:, 2]
    uv = np.stack([w*.5-focal*vertices[:, 0]/z, h*.5-focal*vertices[:, 1]/z], axis=-1)
    valid = np.isfinite(uv).all(1) & (z > 1e-6)
    faces = faces[valid[faces].all(1)]
    polygons = np.rint(uv[faces]).astype(np.int32)
    intersects = ((polygons[...,0].max(1)>=0)&(polygons[...,0].min(1)<w)&
                  (polygons[...,1].max(1)>=0)&(polygons[...,1].min(1)<h))
    mask = np.zeros((h, w), np.uint8)
    if intersects.any(): cv2.fillPoly(mask, polygons[intersects], 1)
    return mask.astype(bool)


def load_hyworld_target_points(sample, mask):
    pointmap_path = sample.get("external_pointmap")
    if pointmap_path is None:
        raise KeyError(f"Sample {sample['id']} has no external_pointmap")
    pointmap = np.load(pointmap_path)
    if isinstance(pointmap, np.lib.npyio.NpzFile):
        for key in ("point_map", "pointmap", "points"):
            if key in pointmap:
                pointmap = pointmap[key]
                break
        else:
            raise KeyError(f"No point-map key in {pointmap_path}; found {pointmap.files}")
    pointmap = np.asarray(pointmap, dtype=np.float64)
    if pointmap.ndim == 4:
        if pointmap.shape[0] != 1:
            raise ValueError(f"Expected one point map in {pointmap_path}, got {pointmap.shape}")
        pointmap = pointmap[0]
    if pointmap.shape[:2] != mask.shape:
        pointmap = cv2.resize(pointmap, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    target = pointmap @ OPENCV_TO_SAM_CAMERA.T
    valid = mask & np.isfinite(target).all(axis=-1) & (target[..., 2] > 1.0e-6)
    return target[valid]


def project_sam_uv(points, angle_x, shape):
    h, w = shape
    focal = 0.5 * w / math.tan(0.5 * angle_x)
    z = points[:, 2]
    uv = np.stack([w*.5-focal*points[:, 0]/z, h*.5-focal*points[:, 1]/z], axis=-1)
    return uv, z


def sample_posed_surface(mesh, posed_vertices, sample_count, seed):
    areas = mesh.area_faces
    valid_faces = np.flatnonzero(np.isfinite(areas) & (areas > 0))
    if valid_faces.size == 0:
        raise ValueError("Mesh has no valid faces to sample")
    rng = np.random.default_rng(seed)
    probs = areas[valid_faces] / areas[valid_faces].sum()
    face_ids = rng.choice(valid_faces, size=sample_count, replace=True, p=probs)
    tri = posed_vertices[mesh.faces[face_ids]]
    uv = rng.random((sample_count, 2))
    swap = uv.sum(axis=1) > 1.0
    uv[swap] = 1.0 - uv[swap]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def estimate_similarity(src, dst, with_scale=True):
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src0 = src - src_mean
    dst0 = dst - dst_mean
    cov = (dst0.T @ src0) / max(len(src), 1)
    u, s, vt = np.linalg.svd(cov)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rot = u @ np.diag(sign) @ vt
    if with_scale:
        var = np.mean(np.sum(src0 * src0, axis=1))
        scale = float((s * sign).sum() / max(var, 1.0e-12))
    else:
        scale = 1.0
    trans = dst_mean - scale * (src_mean @ rot.T)
    return scale, rot, trans


def apply_similarity(points, scale, rot, trans):
    return scale * (points @ rot.T) + trans


def align_vertices_to_hyworld(
    mesh,
    posed_vertices,
    target_points,
    angle_x,
    shape,
    mask,
    sample_count=12000,
    iterations=30,
    trim_quantile=0.70,
    with_scale=True,
):
    source = sample_posed_surface(mesh, posed_vertices, sample_count, seed=0)
    uv, depth = project_sam_uv(source, angle_x, shape)
    xy = np.rint(uv).astype(np.int64)
    h, w = shape
    in_image = (
        np.isfinite(uv).all(axis=1)
        & (depth > 1.0e-6)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h)
    )
    in_mask = np.zeros(len(source), dtype=bool)
    in_mask[in_image] = mask[xy[in_image, 1], xy[in_image, 0]]
    source = source[in_mask]
    if len(source) < 16:
        source = sample_posed_surface(mesh, posed_vertices, sample_count, seed=1)
    if len(target_points) > sample_count:
        rng = np.random.default_rng(1)
        target_points = target_points[rng.choice(len(target_points), sample_count, replace=False)]
    tree = cKDTree(target_points)
    current = source.copy()
    total_scale = 1.0
    total_rot = np.eye(3)
    total_trans = np.zeros(3)
    history = []
    for _ in range(iterations):
        dist, idx = tree.query(current, k=1, workers=-1)
        keep = dist <= np.quantile(dist, trim_quantile)
        if keep.sum() < 16:
            keep = np.ones_like(dist, dtype=bool)
        step_scale, step_rot, step_trans = estimate_similarity(current[keep], target_points[idx[keep]], with_scale=with_scale)
        current = apply_similarity(current, step_scale, step_rot, step_trans)
        total_trans = step_scale * (total_trans @ step_rot.T) + step_trans
        total_rot = step_rot @ total_rot
        total_scale *= step_scale
        history.append(float(np.mean(dist[keep])))
        if len(history) > 2 and abs(history[-2] - history[-1]) < 1.0e-6:
            break
    aligned = apply_similarity(posed_vertices, total_scale, total_rot, total_trans)
    return aligned, {
        "target_points": int(len(target_points)),
        "source_points": int(len(source)),
        "iterations": len(history),
        "trim_quantile": float(trim_quantile),
        "similarity_scale": float(total_scale),
        "similarity_rotation": total_rot.tolist(),
        "similarity_translation": total_trans.tolist(),
        "mean_trimmed_nn_history": history,
    }


def export_rap_pair(out_dir, sample, mask, mesh, posed_vertices, angle_x, sample_count):
    rap_dir = out_dir / "rap_alignment"
    input_dir = rap_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    target_points = load_hyworld_target_points(sample, mask)
    if len(target_points) > sample_count:
        rng = np.random.default_rng(12)
        target_points = target_points[rng.choice(len(target_points), sample_count, replace=False)]

    sam_points = sample_posed_surface(mesh, posed_vertices, sample_count, seed=11)
    uv, depth = project_sam_uv(sam_points, angle_x, mask.shape)
    xy = np.rint(uv).astype(np.int64)
    h, w = mask.shape
    in_image = (
        np.isfinite(uv).all(axis=1)
        & (depth > 1.0e-6)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h)
    )
    in_mask = np.zeros(len(sam_points), dtype=bool)
    in_mask[in_image] = mask[xy[in_image, 1], xy[in_image, 0]]
    sam_points = sam_points[in_mask]
    if len(sam_points) == 0:
        raise ValueError("No visible SAM surface points available for RAP alignment")

    for name, pts, color in (
        ("00_hyworld", target_points, [0.0, 1.0, 0.0]),
        ("01_sam", sam_points, [1.0, 0.0, 0.0]),
    ):
        colors = np.tile(np.asarray(color, dtype=np.float64), (len(pts), 1))
        trimesh.PointCloud(pts, colors=colors).export(input_dir / f"{name}.ply")
    return input_dir, len(target_points), len(sam_points)


def run_rap_alignment(
    out_dir,
    sample,
    mask,
    mesh,
    posed_vertices,
    angle_x,
    rap_repo,
    rap_env,
    rap_model,
    rap_samples,
    rap_force,
):
    rap_repo = Path(rap_repo)
    input_dir, target_count, source_count = export_rap_pair(
        out_dir, sample, mask, mesh, posed_vertices, angle_x, rap_samples
    )
    rap_dir = out_dir / "rap_alignment"
    output_dir = rap_dir / "output"
    log_dir = rap_dir / "logs"
    results_dir = log_dir / "results" / "sam_hy_pair" / "demo_sample"
    hy_transform_path = results_dir / "sam_hy_pair_sample00000_generation00_00_hyworld_transform.txt"
    sam_transform_path = results_dir / "sam_hy_pair_sample00000_generation00_01_sam_transform.txt"
    if rap_force or not (hy_transform_path.exists() and sam_transform_path.exists()):
        command = [
            "micromamba",
            "run",
            "-n",
            rap_env,
            "python",
            "demo.py",
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
            "--log_dir",
            str(log_dir),
            "--dataset_name",
            "sam_hy_pair",
            "--model",
            rap_model,
            "--flow_model_checkpoint",
            str(rap_repo / "weights" / "rap_model_10.ckpt"),
            "--feature_extraction_checkpoint",
            str(rap_repo / "weights" / "mini_spinnet_t.pth"),
            "--adaptive_parameters",
            "--no_remove_outliers",
            "--no_cleanup",
            "--n_generations",
            "1",
            "--inference_sampling_steps",
            "10",
            "--log_level",
            "INFO",
        ]
        subprocess.run(command, cwd=rap_repo, check=True)
    t_hy = np.loadtxt(hy_transform_path)
    t_sam = np.loadtxt(sam_transform_path)
    t_rel = np.linalg.inv(t_hy) @ t_sam
    hom = np.concatenate([posed_vertices, np.ones((len(posed_vertices), 1))], axis=1)
    aligned_vertices = (hom @ t_rel.T)[:, :3]
    return aligned_vertices, {
        "rap_repo": str(rap_repo.resolve()),
        "env": rap_env,
        "model": rap_model,
        "input_dir": str(input_dir.resolve()),
        "results_dir": str(results_dir.resolve()),
        "target_points": int(target_count),
        "source_points": int(source_count),
        "hyworld_transform": t_hy.tolist(),
        "sam_transform": t_sam.tolist(),
        "relative_hyworld_to_sam_transform_applied_to_sam": t_rel.tolist(),
        "det_relative_linear": float(np.linalg.det(t_rel[:3, :3])),
    }


def tint(image, mask, color):
    out = image.copy(); out[mask] = (out[mask]*.55 + np.asarray(color)*.45).astype(np.uint8); return out


def composite_checkerboard(image: Image.Image, cell: int = 16) -> np.ndarray:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w))
    checker = ((xx // cell + yy // cell) % 2)[..., None]
    background = np.repeat(np.where(checker == 0, 224.0, 192.0), 3, axis=-1)
    alpha = rgba[..., 3:4] / 255.0
    return np.rint(rgba[..., :3] * alpha + background * (1.0 - alpha)).astype(np.uint8)


def labeled(array, label):
    image = Image.fromarray(array)
    tile = Image.new("RGB", (image.width, image.height + 30), "white")
    tile.paste(image, (0, 30))
    ImageDraw.Draw(tile).text((9, 8), label, fill="black")
    return tile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True); p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True); p.add_argument("--sample", action="append")
    p.add_argument("--hyworld-align", action="store_true", help="Also align the SAM mesh point cloud to the manifest external HY-World pointmap.")
    p.add_argument("--hyworld-align-no-scale", action="store_true", help="Use rigid ICP instead of Sim(3) ICP for HY-World alignment.")
    p.add_argument("--hyworld-align-samples", type=int, default=12000)
    p.add_argument("--hyworld-align-iters", type=int, default=30)
    p.add_argument("--hyworld-align-trim", type=float, default=0.70)
    p.add_argument("--rap-align", action="store_true", help="Run RAP on HY/SAM point clouds and render RAP-aligned SAM mask.")
    p.add_argument(
        "--rap-repo",
        type=Path,
        default=Path(os.environ.get(
            "RAP_REPO", str(Path(__file__).resolve().parents[2].parent / "RAP")
        )),
    )
    p.add_argument("--rap-env", default="py310-rap")
    p.add_argument("--rap-model", default="rap_10")
    p.add_argument("--rap-align-samples", type=int, default=60000)
    p.add_argument("--rap-force", action="store_true", help="Rerun RAP even if transform outputs already exist.")
    args = p.parse_args(); manifest = json.loads(args.manifest.read_text()); wanted=set(args.sample or [])
    samples={s["id"]:s for s in manifest["samples"] if not wanted or s["id"] in wanted}; count=0
    for path in sorted(args.predictions.glob("*/*/*/prediction.json")):
        pred=json.loads(path.read_text()); sample=samples.get(pred["sample_id"])
        if sample is None: continue
        out=args.output_dir/pred["sample_id"]/pred["variant"]/path.parent.name; out.mkdir(parents=True,exist_ok=True)
        try:
            source_image = Image.open(sample["image"]).convert("RGBA")
        except (FileNotFoundError, PermissionError):
            fallback_image = out / "gt_image_rgba.png"
            if not fallback_image.exists():
                raise
            source_image = Image.open(fallback_image).convert("RGBA")
        rgb = composite_checkerboard(source_image)
        gt=np.asarray(Image.open(sample["mask"]).convert("L"))>127
        mesh=load_mesh(Path(pred["mesh"]))
        angle_x=float(sample["gt"]["camera_angle_x"])
        posed_vertices=posed_sam_vertices(mesh,pred)
        inferred=silhouette_from_vertices(posed_vertices,mesh.faces,angle_x,gt.shape)
        overlap=np.full_like(rgb,245); overlap[gt&~inferred]=[0,190,0]; overlap[inferred&~gt]=[225,35,35]; overlap[gt&inferred]=[255,210,0]
        panels=[labeled(rgb,"GT RGB"),labeled(tint(rgb,gt,[0,255,0]),"GT semantic mask"),
                labeled(tint(rgb,inferred,[255,0,0]),"SAM projected mask"),labeled(overlap,"Yellow match; green GT-only; red SAM-only")]
        h,w=gt.shape; sheet=Image.new("RGB",(2*w,2*(h+30)),"white")
        for i,panel in enumerate(panels): sheet.paste(panel,((i%2)*w,(i//2)*(h+30)))
        sheet.save(out/"alignment_comparison.png"); source_image.save(out/"gt_image_rgba.png"); Image.fromarray((gt*255).astype(np.uint8)).save(out/"gt_mask.png"); Image.fromarray((inferred*255).astype(np.uint8)).save(out/"predicted_mask.png")
        union=np.logical_or(gt,inferred).sum()
        metrics={"iou":float(np.logical_and(gt,inferred).sum()/union) if union else 0.0}
        if args.hyworld_align:
            target_points=load_hyworld_target_points(sample,gt)
            aligned_vertices, align_info=align_vertices_to_hyworld(
                mesh, posed_vertices, target_points, angle_x, gt.shape, gt,
                sample_count=args.hyworld_align_samples,
                iterations=args.hyworld_align_iters,
                trim_quantile=args.hyworld_align_trim,
                with_scale=not args.hyworld_align_no_scale,
            )
            aligned=silhouette_from_vertices(aligned_vertices,mesh.faces,angle_x,gt.shape)
            aligned_overlap=np.full_like(rgb,245)
            aligned_overlap[gt&~aligned]=[0,190,0]
            aligned_overlap[aligned&~gt]=[225,35,35]
            aligned_overlap[gt&aligned]=[255,210,0]
            aligned_panels=[
                labeled(rgb,"GT RGB"),
                labeled(tint(rgb,gt,[0,255,0]),"GT semantic mask"),
                labeled(tint(rgb,aligned,[255,0,0]),"HY-aligned SAM mask"),
                labeled(aligned_overlap,"Yellow match; green GT-only; red SAM-only"),
            ]
            aligned_sheet=Image.new("RGB",(2*w,2*(h+30)),"white")
            for i,panel in enumerate(aligned_panels): aligned_sheet.paste(panel,((i%2)*w,(i//2)*(h+30)))
            aligned_sheet.save(out/"alignment_hyworld_pointmap_comparison.png")
            Image.fromarray((aligned*255).astype(np.uint8)).save(out/"predicted_mask_hyworld_aligned.png")
            aligned_union=np.logical_or(gt,aligned).sum()
            metrics["hyworld_aligned_iou"]=float(np.logical_and(gt,aligned).sum()/aligned_union) if aligned_union else 0.0
            metrics["hyworld_alignment"]=align_info
        if args.rap_align:
            rap_vertices, rap_info=run_rap_alignment(
                out, sample, gt, mesh, posed_vertices, angle_x,
                args.rap_repo, args.rap_env, args.rap_model, args.rap_align_samples, args.rap_force,
            )
            rap_mask=silhouette_from_vertices(rap_vertices,mesh.faces,angle_x,gt.shape)
            rap_overlap=np.full_like(rgb,245)
            rap_overlap[gt&~rap_mask]=[0,190,0]
            rap_overlap[rap_mask&~gt]=[225,35,35]
            rap_overlap[gt&rap_mask]=[255,210,0]
            rap_panels=[
                labeled(rgb,"GT RGB"),
                labeled(tint(rgb,gt,[0,255,0]),"GT semantic mask"),
                labeled(tint(rgb,rap_mask,[255,0,0]),"RAP-aligned SAM mask"),
                labeled(rap_overlap,"Yellow match; green GT-only; red SAM-only"),
            ]
            rap_sheet=Image.new("RGB",(2*w,2*(h+30)),"white")
            for i,panel in enumerate(rap_panels): rap_sheet.paste(panel,((i%2)*w,(i//2)*(h+30)))
            rap_sheet.save(out/"alignment_rap_pointmap_comparison.png")
            Image.fromarray((rap_mask*255).astype(np.uint8)).save(out/"predicted_mask_rap_aligned.png")
            rap_union=np.logical_or(gt,rap_mask).sum()
            metrics["rap_aligned_iou"]=float(np.logical_and(gt,rap_mask).sum()/rap_union) if rap_union else 0.0
            metrics["rap_alignment"]=rap_info
        (out/"alignment.json").write_text(json.dumps(metrics,indent=2)+"\n"); count+=1
    print(f"Rendered {count} alignment comparisons")


if __name__ == "__main__": main()
