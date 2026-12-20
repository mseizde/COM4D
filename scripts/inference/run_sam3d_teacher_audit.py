#!/usr/bin/env python3
"""Run the three SAM 3D teacher-audit variants from a prepared manifest.

This script must run in the ``sam3d-objects`` environment.  It intentionally
does not compute metrics: ground-truth loading and evaluation belong in the
COM4D environment.

Manifest format::

    {"samples": [{"id": "chair_0001", "image": "/abs/rgb.png",
                   "mask": "/abs/binary_mask.png",
                   "external_pointmap": "/abs/points.npy"}]}

GeometryCrafter point maps use R3/OpenCV camera coordinates (x right, y down,
z forward).  SAM's public point-map entry point expects PyTorch3D camera
coordinates, so conversion is enabled by default.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pytorch3d.transforms import Transform3d


VARIANTS = {
    "internal_raw": (False, False),
    "internal_layout": (False, True),
    "external_raw": (True, False),
    "external_layout": (True, True),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--sam3d-repo",
        type=Path,
        default=Path(os.environ.get(
            "SAM3D_REPO", str(Path(__file__).resolve().parents[2].parent / "sam-3d-objects")
        )),
    )
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43, 44])
    p.add_argument("--sample", action="append", help="Run only this sample id (repeatable).")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--variant", choices=tuple(VARIANTS), action="append")
    p.add_argument("--no-external-r3-to-pytorch3d", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-render-previews", action="store_true", help="Do not render a four-view PNG beside each GLB.")
    p.add_argument("--preview-size", type=int, default=512, help="Pixel size of each panel in the 2x2 preview sheet.")
    p.add_argument("--no-render-alignment", action="store_true", help="Do not render RGB/GT/SAM mask comparison sheets.")
    return p.parse_args()


def tensor_json(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def load_pointmap(path: Path, convert_r3: bool, device: torch.device) -> torch.Tensor:
    points = np.load(path)
    if isinstance(points, np.lib.npyio.NpzFile):
        for key in ("point_map", "pointmap", "points"):
            if key in points:
                points = points[key]
                break
        else:
            raise KeyError(f"No point-map key in {path}; found {points.files}")
    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 4:
        if points.shape[0] != 1:
            raise ValueError(f"Expected one point map in {path}, got {points.shape}")
        points = points[0]
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 point map in {path}, got {points.shape}")
    tensor = torch.from_numpy(points).to(device)
    if convert_r3:
        from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

        transform = Transform3d().rotate(camera_to_pytorch3d_camera(device=device).rotation).to(device)
        tensor = transform.transform_points(tensor)
    return tensor


def render_preview(mesh_path: Path, output_path: Path, size: int) -> None:
    script = Path(__file__).with_name("render_sam3d_prediction_views.py")
    subprocess.run(
        [sys.executable, str(script), "--mesh", str(mesh_path), "--output", str(output_path), "--size", str(size)],
        check=True,
    )


def main() -> None:
    args = parse_args()
    repo = args.sam3d_repo.resolve()
    sys.path[:0] = [str(repo), str(repo / "notebook")]
    from inference import Inference

    config = (args.config or repo / "checkpoints" / "hf" / "pipeline.yaml").resolve()
    manifest = json.loads(args.manifest.read_text())
    samples = manifest.get("samples", manifest)
    if not isinstance(samples, list):
        raise TypeError("Manifest must be a list or an object containing a 'samples' list")
    if args.sample:
        wanted = set(args.sample)
        samples = [sample for sample in samples if str(sample["id"]) in wanted]
        missing = wanted - {str(sample["id"]) for sample in samples}
        if missing:
            raise KeyError(f"Unknown sample ids: {sorted(missing)}")
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    variants = args.variant or list(VARIANTS)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = Inference(str(config), compile=args.compile)
    device = model._pipeline.device
    run_summary: list[dict[str, Any]] = []
    for sample in samples:
        sample_id = str(sample["id"])
        image = np.asarray(Image.open(sample["image"]).convert("RGB"))
        mask = np.asarray(Image.open(sample["mask"]).convert("L")) > 127
        if mask.shape != image.shape[:2]:
            raise ValueError(f"Mask/image mismatch for {sample_id}: {mask.shape} vs {image.shape[:2]}")
        rgba = model.merge_mask_to_rgba(image, mask)
        external = None
        if any(VARIANTS[v][0] for v in variants):
            external = load_pointmap(
                Path(sample["external_pointmap"]),
                not args.no_external_r3_to_pytorch3d,
                device,
            )

        for variant in variants:
            use_external, layout = VARIANTS[variant]
            for seed in args.seeds:
                out_dir = args.output_dir / sample_id / variant / f"seed_{seed}"
                metadata_path = out_dir / "prediction.json"
                if metadata_path.exists() and not args.force:
                    preview_path = out_dir / "preview_views.png"
                    if not args.no_render_previews and not preview_path.exists():
                        render_preview(out_dir / "mesh.glb", preview_path, args.preview_size)
                    run_summary.append({"id": sample_id, "variant": variant, "seed": seed, "status": "skipped"})
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                with torch.no_grad():
                    output = model._pipeline.run(
                        rgba,
                        None,
                        seed,
                        stage1_only=False,
                        with_mesh_postprocess=False,
                        with_texture_baking=False,
                        with_layout_postprocess=layout,
                        use_vertex_color=True,
                        pointmap=external if use_external else None,
                    )
                glb = output.get("glb")
                if glb is None:
                    raise RuntimeError(f"SAM 3D returned no GLB for {sample_id}/{variant}/{seed}")
                glb.export(out_dir / "mesh.glb")
                if not args.no_render_previews:
                    render_preview(out_dir / "mesh.glb", out_dir / "preview_views.png", args.preview_size)
                np.save(out_dir / "pointmap.npy", tensor_json(output["pointmap"]))
                record = {
                    "sample_id": sample_id,
                    "variant": variant,
                    "seed": seed,
                    "mesh": str((out_dir / "mesh.glb").resolve()),
                    "pointmap": str((out_dir / "pointmap.npy").resolve()),
                    "rotation_wxyz": tensor_json(output.get("rotation")),
                    "translation": tensor_json(output.get("translation")),
                    "scale": tensor_json(output.get("scale")),
                    "layout_iou": tensor_json(output.get("iou")),
                    "layout_iou_before": tensor_json(output.get("iou_before_optim")),
                    "layout_optim_accepted": tensor_json(output.get("optim_accepted")),
                    "external_pointmap_convention": "r3_converted_to_pytorch3d"
                    if use_external and not args.no_external_r3_to_pytorch3d
                    else "pytorch3d" if use_external else None,
                }
                metadata_path.write_text(json.dumps(record, indent=2) + "\n")
                run_summary.append({"id": sample_id, "variant": variant, "seed": seed, "status": "complete"})
                torch.cuda.empty_cache()
    (args.output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n")
    if not args.no_render_alignment:
        alignment_script = Path(__file__).with_name("render_sam3d_alignment_comparisons.py")
        subprocess.run(
            [sys.executable, str(alignment_script), "--manifest", str(args.manifest),
             "--predictions", str(args.output_dir), "--output-dir", str(args.output_dir)],
            check=True,
        )


if __name__ == "__main__":
    main()
