#!/usr/bin/env python3
"""Prepare paired captured/cutout/rendered BEHAVE clips without reselection.

The model must be the licensed MANO v1.2 SMPL-H model used by BEHAVE.
Use --images-only to prepare captured inputs while obtaining that asset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image
import trimesh

PROJECT = Path(__file__).resolve().parents[3]
SAMPLES = ("Date03_Sub03_chairblack_lift_k0_window00",
           "Date03_Sub03_suitcase_move_k0_window00")
VARIANTS = ("captured", "cutout", "rendered")
BACKGROUND = (255, 255, 255)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def foreground_image(rgb, masks, background=BACKGROUND):
    foreground = np.logical_or.reduce([np.asarray(m) > 127 for m in masks])
    return Image.fromarray(np.where(foreground[..., None], np.asarray(rgb),
                                   np.asarray(background, dtype=np.uint8)))


def exact_fit_indices(frame_times, selected_frames):
    lookup = {str(name): i for i, name in enumerate(frame_times)}
    if len(lookup) != len(frame_times):
        raise ValueError("Duplicate SMPL-H frame timestamps")
    return [lookup[f["gt_frame_time"]] for f in selected_frames]


def distortion_maps(intrinsics, width, height):
    k = np.array([[intrinsics['fx'], 0, intrinsics['cx']],
                  [0, intrinsics['fy'], intrinsics['cy']], [0, 0, 1]], dtype=float)
    coefficients = np.array([intrinsics.get(x, 0) for x in
                             ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')])
    yy, xx = np.indices((height, width), dtype=np.float32)
    pixels = np.stack((xx, yy), axis=-1).reshape(-1, 1, 2)
    # Destination is the original distorted Kinect image; sample the ideal render.
    ideal = cv2.undistortPoints(pixels, k, coefficients, P=k).reshape(height, width, 2)
    return ideal[..., 0], ideal[..., 1]


def transform_to_camera(vertices, metadata):
    transform = metadata['world_to_selected_opencv_camera']
    return np.asarray(vertices) @ np.array(transform['rotation']).T + transform['translation']


def decode_human(model_path, params, indices):
    import torch
    import smplx
    gender = str(params['gender'].item())
    # BEHAVE stores all 156 axis-angle parameters, including absolute hand poses.
    # Do not add the SMPL-H hand mean or re-center the pelvis.
    model = smplx.SMPLH(str(model_path), gender=gender, num_betas=10,
                        use_pca=False, flat_hand_mean=True, batch_size=len(indices))
    poses = torch.as_tensor(params['poses'][indices], dtype=torch.float32)
    with torch.no_grad():
        result = model(global_orient=poses[:, :3], body_pose=poses[:, 3:66],
                       left_hand_pose=poses[:, 66:111], right_hand_pose=poses[:, 111:156],
                       betas=torch.as_tensor(params['betas'][indices], dtype=torch.float32),
                       transl=torch.as_tensor(params['trans'][indices], dtype=torch.float32))
    return result.vertices.numpy(), model.faces


def prepare_images(source, output, sample):
    src = source / 'humoto_input' / sample
    metadata = json.loads((src / 'behave_metadata.json').read_text())
    records = []
    for variant in ('captured', 'cutout'):
        target = output / variant / 'humoto_input' / sample
        for name in ('frames', 'masks', 'masks_static'):
            (target / name).mkdir(parents=True, exist_ok=True)
        for frame in metadata['frames']:
            idx = frame['output_index']
            filename = f'frame_{idx:04d}.png'
            image_path = src / 'frames' / filename
            with Image.open(image_path) as image:
                rgb = image.convert('RGB')
            if rgb.size != (metadata['color_intrinsics']['width'], metadata['color_intrinsics']['height']):
                raise ValueError(f'Unexpected source framing: {image_path}: {rgb.size}')
            masks = []
            for part in range(2):
                name = f'frame_{idx:04d}_object_{part:03d}.png'
                path = src / 'masks' / name
                with Image.open(path) as image:
                    masks.append(image.convert('L'))
                shutil.copy2(path, target / 'masks' / name)
            if variant == 'captured':
                shutil.copy2(image_path, target / 'frames' / filename)
                records.append({'frame': idx, 'source_rgb_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
                                'gt_frame_time': frame['gt_frame_time'], 'decoded_video_index': frame['decoded_video_index']})
            else:
                foreground_image(rgb, masks).save(target / 'frames' / filename)
        meta = dict(metadata, appearance_variant=variant, source_prepared_sample=str(src),
                    background_rgb=list(BACKGROUND), full_human_gt_ready=False)
        write_json(target / 'behave_metadata.json', meta)
    write_json(output / 'provenance' / f'{sample}.json',
               {'source_metadata': metadata, 'frames': records, 'background_rgb': list(BACKGROUND)})
    return metadata


def prepare_geometry(source, output, sample, metadata, model_path, female_model_path=None):
    params_path = Path(metadata['source_object_params']).with_name('smpl_fit_all.npz')
    with np.load(params_path, allow_pickle=False) as params:
        gender = str(params['gender'].item()).lower()
    model_paths = {'male': Path(model_path)}
    if female_model_path is not None:
        model_paths['female'] = Path(female_model_path)
    elif model_path is not None:
        candidate = Path(model_path).with_name('SMPLH_FEMALE.pkl')
        if candidate.is_file():
            model_paths['female'] = candidate
    if gender not in model_paths or not model_paths[gender].is_file():
        raise FileNotFoundError(f'Missing licensed {gender} SMPL-H model for {sample}; provide --smplh-{gender}-model')
    model_path = model_paths[gender]
    # Validate against an independent sparse BEHAVE mesh when one is supplied.
    # Some later BEHAVE sequences contain only parameter fits, with no sparse mesh.
    anchor_root = params_path.parent.parent / 'sequences' / metadata['sequence']
    anchors = sorted(anchor_root.glob('t*/person/fit02/person_fit.pkl'))
    if anchors:
        anchor = anchors[0]
        with anchor.open('rb') as handle:
            fitted = pickle.load(handle, encoding='latin1')
        anchor_params = dict(gender=np.array(gender), poses=np.asarray(fitted['pose'])[None],
                             betas=np.asarray(fitted['betas'])[None], trans=np.asarray(fitted['trans'])[None])
        decoded, _ = decode_human(model_path, anchor_params, [0])
        reference = trimesh.load(anchor.with_suffix('.ply'), force='mesh', process=False)
        if decoded[0].shape != reference.vertices.shape:
            raise ValueError('SMPL-H vertex topology does not match the bundled BEHAVE mesh')
        errors = np.linalg.norm(decoded[0] - reference.vertices, axis=1)
        if float(errors.max()) > 0.001:
            raise ValueError(f'SMPL-H model/convention mismatch: maximum anchor error {errors.max():.6f} m')
        anchor_validation = dict(status='matched_sparse_behave_mesh', anchor=str(anchor),
                                 max_vertex_error_m=float(errors.max()),
                                 rms_vertex_error_m=float(np.sqrt(np.mean(errors**2))))
    else:
        anchor_validation = dict(status='no_sparse_mesh_available',
                                 note='SMPL-H parameters are supplied; no independent person_fit mesh exists for this sequence')
    anchor_validation['gender'] = gender
    anchor_validation['smplh_model'] = str(model_path)
    write_json(output / 'provenance' / f'{sample}_smplh_validation.json', anchor_validation)
    with np.load(params_path, allow_pickle=False) as params:
        indices = exact_fit_indices(params['frame_times'], metadata['frames'])
        vertices, faces = decode_human(model_path, params, indices)
    work = output / '_render_work' / sample
    work.mkdir(parents=True, exist_ok=True)
    gt = output / 'ground_truth' / sample
    for part in range(2):
        (gt / 'dynamic' / f'object_{part:03d}').mkdir(parents=True, exist_ok=True)
    for local_idx, frame in enumerate(metadata['frames']):
        idx = frame['output_index']
        cv_vertices = transform_to_camera(vertices[local_idx], metadata)
        human = trimesh.Trimesh(cv_vertices * [-1, -1, 1], faces, process=False)
        obj_path = source / 'humoto_gt' / sample / f'frame_{idx:04d}.glb'
        obj = trimesh.load(obj_path, force='mesh', process=False)
        for part, mesh in enumerate((human, obj)):
            mesh.export(gt / 'dynamic' / f'object_{part:03d}' / f'frame_{idx:04d}.glb')
        scene = trimesh.Scene()
        for part, mesh in enumerate((human, obj)):
            scene.add_geometry(mesh, geom_name=f'object_{part:03d}', node_name=f'object_{part:03d}')
        scene.export(gt / f'frame_{idx:04d}.glb')
        np.savez(work / f'frame_{idx:04d}.npz', human_vertices=cv_vertices, human_faces=faces,
                 object_vertices=obj.vertices * [-1, -1, 1], object_faces=obj.faces)
    meta = dict(metadata, gt_glb_parts=['person', 'object'], gt_human_note='SMPL-H fitted body; excludes clothing and hair',
                full_human_gt_ready=True, smplh_model=str(model_path), smplh_params=str(params_path),
                smplh_indices=indices)
    write_json(gt / 'behave_metadata.json', meta)
    for variant in VARIANTS:
        parent = output / variant / 'humoto_gt'
        parent.mkdir(parents=True, exist_ok=True)
        link = parent / sample
        if link.exists() and link.resolve() != gt.resolve():
            raise FileExistsError(link)
        if not link.exists():
            link.symlink_to(gt.resolve(), target_is_directory=True)
    return work, meta


def finish_render(output, sample, metadata):
    work = output / '_render_work' / sample
    target = output / 'rendered' / 'humoto_input' / sample
    gt_metadata = json.loads((output / 'ground_truth' / sample / 'behave_metadata.json').read_text())
    for name in ('frames', 'masks', 'masks_static'):
        (target / name).mkdir(parents=True, exist_ok=True)
    intr = metadata['color_intrinsics']
    mx, my = distortion_maps(intr, intr['width'], intr['height'])
    for frame in metadata['frames']:
        idx = frame['output_index']
        rgba = cv2.imread(str(work / f'rgb_{idx:04d}.png'), cv2.IMREAD_UNCHANGED)
        labels = cv2.imread(str(work / f'ids_{idx:04d}.png'), cv2.IMREAD_COLOR)
        if rgba is None or labels is None or rgba.shape[-1] != 4:
            raise ValueError(f'Missing render outputs for {sample}/{idx}')
        # Distort premultiplied RGB to avoid dark fringes at transparent boundaries.
        alpha = rgba[..., 3:4].astype(np.float32) / 255
        rgb = rgba[..., :3].astype(np.float32) * alpha + 255 * (1 - alpha)
        rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
        cv2.imwrite(str(target / 'frames' / f'frame_{idx:04d}.png'), np.clip(rgb, 0, 255).astype(np.uint8))
        labels = cv2.remap(labels, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        # OpenCV is BGR: red=human, green=interaction object, black=background.
        visible = [(labels[..., 2] > 127) & (labels[..., 2] > labels[..., 1]),
                   (labels[..., 1] > 127) & (labels[..., 1] > labels[..., 2])]
        if np.any(visible[0] & visible[1]):
            raise ValueError('Rendered visible masks overlap')
        for part, mask in enumerate(visible):
            cv2.imwrite(str(target / 'masks' / f'frame_{idx:04d}_object_{part:03d}.png'), mask.astype(np.uint8) * 255)
    for variant in VARIANTS:
        path = output / variant / 'humoto_input' / sample / 'behave_metadata.json'
        write_json(path, dict(metadata, appearance_variant=variant, background_rgb=list(BACKGROUND),
                              full_human_gt_ready=True, gt_glb_parts=gt_metadata['gt_glb_parts'],
                              gt_human_note=gt_metadata['gt_human_note'],
                              smplh_model=gt_metadata['smplh_model'],
                              smplh_params=gt_metadata['smplh_params'],
                              smplh_indices=gt_metadata['smplh_indices']))


def sequence_complete(source, output, sample, model_path, female_model_path, render_samples):
    """Recognize complete legacy outputs without relying on batch status.

    finish_render writes full-ready metadata only after exporting every frame.
    Also check the expected files, source selection, model, and render settings
    so interrupted or stale sequences are retried.
    """
    try:
        metadata = json.loads((source / 'humoto_input' / sample / 'behave_metadata.json').read_text())
        provenance = json.loads((output / 'provenance' / f'{sample}.json').read_text())
        if provenance['source_metadata'] != metadata or not metadata['frames']:
            return False
        anchor = json.loads((output / 'provenance' / f'{sample}_smplh_validation.json').read_text())
        model = Path(model_path)
        if anchor['gender'] == 'female':
            model = Path(female_model_path) if female_model_path else model.with_name('SMPLH_FEMALE.pkl')
        elif anchor['gender'] != 'male':
            return False
        if Path(anchor['smplh_model']).resolve() != model.resolve():
            return False
        work = output / '_render_work' / sample
        renderer = json.loads((work / 'renderer_validation.json').read_text())
        if renderer['samples'] != render_samples or not renderer['joint_visibility']:
            return False
        gt = output / 'ground_truth' / sample
        metas = [json.loads((gt / 'behave_metadata.json').read_text())]
        required = []
        for variant in VARIANTS:
            target = output / variant / 'humoto_input' / sample
            metas.append(json.loads((target / 'behave_metadata.json').read_text()))
            if (output / variant / 'humoto_gt' / sample).resolve() != gt.resolve():
                return False
            for frame in metadata['frames']:
                idx = frame['output_index']
                required.append(target / 'frames' / f'frame_{idx:04d}.png')
                required.extend(target / 'masks' / f'frame_{idx:04d}_object_{part:03d}.png'
                                for part in range(2))
        for meta in metas:
            if (meta.get('full_human_gt_ready') is not True
                    or meta['frames'] != metadata['frames']
                    or meta['gt_glb_parts'] != ['person', 'object']
                    or Path(meta['smplh_model']).resolve() != model.resolve()):
                return False
        for frame in metadata['frames']:
            idx = frame['output_index']
            required.append(gt / f'frame_{idx:04d}.glb')
            required.append(work / f'frame_{idx:04d}.npz')
            required.extend(gt / 'dynamic' / f'object_{part:03d}' / f'frame_{idx:04d}.glb'
                            for part in range(2))
        return all(path.is_file() and path.stat().st_size > 0 for path in required)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-root', type=Path, default=PROJECT / 'outputs/evaluation/behave_six_intervals')
    ap.add_argument('--output-root', type=Path, default=PROJECT / 'outputs/evaluation/behave_domain_gap')
    ap.add_argument('--smplh-model', type=Path, help='Licensed male SMPL-H MANO v1.2 .pkl file')
    ap.add_argument('--smplh-female-model', type=Path, help='Licensed female SMPL-H MANO v1.2 .pkl file; otherwise looked up beside --smplh-model')
    ap.add_argument('--sample', action='append', help='Prepared sample to add; may be repeated. Defaults to the original two clips.')
    ap.add_argument('--images-only', action='store_true')
    ap.add_argument('--blender', type=Path, default=PROJECT / 'tools/blender-3.6.5-linux-x64/blender')
    ap.add_argument('--render-samples', type=int, default=32)
    ap.add_argument('--force', action='store_true', help='Rebuild even fully prepared sequences (default: skip complete sequences).')
    args = ap.parse_args()
    previous_status = args.output_root / 'preparation_status.json'
    if args.images_only and previous_status.is_file() and json.loads(previous_status.read_text())['status'] == 'complete':
        ap.error('Full preparation already exists; refusing to downgrade it to images-only')
    if not args.images_only and (args.smplh_model is None or not args.smplh_model.is_file()):
        ap.error('Full preparation requires --smplh-model pointing to the licensed male MANO v1.2 model. Use --images-only to stage captured/cutout inputs.')
    if args.source_root.resolve() == args.output_root.resolve():
        ap.error('Use a separate output root to preserve the original evaluation')
    selected_samples = args.sample or list(SAMPLES)
    if len(selected_samples) != len(set(selected_samples)):
        ap.error('Do not repeat the same --sample value')
    for sample in selected_samples:
        if (not args.images_only and not args.force
                and sequence_complete(args.source_root, args.output_root, sample,
                                      args.smplh_model, args.smplh_female_model, args.render_samples)):
            print(f'Skipping complete sequence: {sample}', flush=True)
            continue
        metadata = prepare_images(args.source_root, args.output_root, sample)
        print(f'Prepared captured/cutout inputs: {sample}', flush=True)
        if args.images_only:
            continue
        work, metadata = prepare_geometry(args.source_root, args.output_root, sample, metadata,
                                          args.smplh_model, args.smplh_female_model)
        manifest = work / 'render_manifest.json'
        write_json(manifest, dict(intrinsics=metadata['color_intrinsics'],
                                 frames=[f['output_index'] for f in metadata['frames']],
                                 render_samples=args.render_samples))
        renderer = Path(__file__).with_name('render_behave_domain_gap_blender.py')
        with (work / 'blender.log').open('w') as log:
            subprocess.run([str(args.blender), '--background', '--factory-startup', '--threads', '8', '--python-exit-code', '1',
                            '--python', str(renderer), '--', str(manifest)], check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        finish_render(args.output_root, sample, metadata)
        print(f'Prepared rendered inputs and full GT: {sample}', flush=True)
    previous_samples = []
    if previous_status.is_file():
        previous_samples = json.loads(previous_status.read_text()).get('samples', [])
    all_samples = list(dict.fromkeys(previous_samples + selected_samples))
    write_json(args.output_root / 'preparation_status.json',
               {'samples': all_samples, 'variants': list(VARIANTS),
                'status': 'captured_and_cutout_only' if args.images_only else 'complete',
                'smplh_model': str(args.smplh_model) if args.smplh_model else None,
                'smplh_female_model': str(args.smplh_female_model) if args.smplh_female_model else None})


if __name__ == '__main__':
    main()
