#!/usr/bin/env python3
"""Run the matched three-appearance BEHAVE comparison after full preparation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from prepare_behave_domain_gap import PROJECT, SAMPLES, VARIANTS, write_json

SETTINGS = ('seed', 'num_tokens', 'image_size', 'scene_num_parts', 'dynamic_num_parts',
            'dynamic_ar_block_size', 'dynamic_max_memory_frames', 'scene_block_size',
            'scene_mix_cutoff', 'dynamic_mix_cutoff', 'scene_guidance', 'dynamic_guidance',
            'scene_steps', 'dynamic_steps', 'dtype', 'frame_stride', 'first_frame_index',
            'history_mode', 'history_renoise_sigma', 'history_soft_alpha',
            'object_only_condition', 'rigid_canonical_inference', 'unified_inference_schedule',
            'mesh_dense_depth', 'mesh_hierarchical_depth', 'scene_attn_ids', 'dynamic_attn_ids')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=PROJECT / 'outputs/evaluation/behave_domain_gap')
    ap.add_argument('--source-root', type=Path, default=PROJECT / 'outputs/evaluation/behave_six_intervals')
    ap.add_argument('--variant', action='append', choices=VARIANTS)
    ap.add_argument('--gpu-id', default='0', help='Index within CUDA_VISIBLE_DEVICES, as in the existing evaluator')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    status_path = args.root / 'preparation_status.json'
    if not status_path.is_file():
        raise FileNotFoundError(status_path)
    samples = json.loads(status_path.read_text()).get('samples', list(SAMPLES))
    references = {}
    for sample in samples:
        for model in ('baseline', 'hard_context_10k'):
            path = args.source_root / 'predictions' / sample / model / 'args.json'
            references[f'{sample}/{model}'] = json.loads(path.read_text())
    reference = next(iter(references.values()))
    settings = {key: reference[key] for key in SETTINGS}
    for name, item in references.items():
        differences = {key: (settings[key], item.get(key)) for key in SETTINGS if settings[key] != item.get(key)}
        if differences:
            raise ValueError(f'Source settings differ for {name}: {differences}')
    # These defaults are not exposed by the statistical evaluator. Fail if the
    # reference does not match its inference defaults instead of silently changing it.
    expected = dict(seed=0, scene_steps=50, dynamic_steps=50, dtype='float16', frame_stride=1,
                    first_frame_index=0, scene_block_size=1, scene_num_parts=0, dynamic_num_parts=2,
                    history_mode='fixed', history_renoise_sigma=0.0, history_soft_alpha=0.1,
                    object_only_condition=True, rigid_canonical_inference=False,
                    unified_inference_schedule=False, scene_attn_ids=None, dynamic_attn_ids=None)
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError('Saved configuration differs from supported paired evaluation defaults')
    models = {name: references[f'{samples[0]}/{name}']['transformer_dir']
              for name in ('baseline', 'hard_context_10k')}
    for checkpoint in models.values():
        if not Path(checkpoint).is_dir():
            raise FileNotFoundError(checkpoint)
    write_json(args.root / 'comparison_config.json', dict(models=models, inference_settings=settings,
               source_root=str(args.source_root), samples=list(samples), variants=list(VARIANTS)))
    if not args.dry_run:
        status = json.loads((args.root / 'preparation_status.json').read_text())
        if status['status'] != 'complete':
            raise RuntimeError('Full SMPL-H GT and rendered inputs are not ready; complete preparation first')
    for variant in args.variant or VARIANTS:
        root = args.root / variant
        cmd = [sys.executable, 'scripts/eval/run_physics_statistical_eval.py',
               '--dataset-kind', 'humoto', '--humoto-mask-mode', 'prepared',
               '--humoto-prepared-root', str(root), '--eval-root', str(root),
               '--no-discover-prediction-models', '--base-model-tag', 'baseline',
               '--skip-prepare-input', '--reuse-predictions', '--skip-existing-metrics',
               '--no-rigid-canonical-inference', '--parallel-workers', '1', '--gpu-ids', args.gpu_id,
               '--recon-alignment', 'similarity', '--recon-object-assignment', 'best',
               '--no-recon-skip-object-level',
               '--recon-iou-num-grids', '64', '--no-render-diagnostic-gifs']
        for sample in samples:
            cmd += ['--sample', sample]
        for model, checkpoint in models.items():
            cmd += ['--model', f'{model}={checkpoint}']
        for key in ('num_tokens', 'image_size', 'scene_num_parts', 'dynamic_num_parts',
                    'dynamic_ar_block_size', 'dynamic_max_memory_frames', 'scene_mix_cutoff',
                    'dynamic_mix_cutoff', 'scene_guidance', 'dynamic_guidance',
                    'mesh_dense_depth', 'mesh_hierarchical_depth'):
            cmd += ['--' + key.replace('_', '-'), str(settings[key])]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            env = dict(os.environ, PYTHONUNBUFFERED='1', TORCHINDUCTOR_COMPILE_THREADS='1')
            with (root / 'comparison.log').open('a') as log:
                subprocess.run(cmd, cwd=PROJECT / 'COM4D', env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
