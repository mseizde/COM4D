import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

PATH = Path(__file__).parents[1] / 'scripts/eval/prepare_behave_domain_gap.py'
SPEC = importlib.util.spec_from_file_location('prepare_domain_gap', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def prepared_sequence(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'output'
    model = tmp_path / 'SMPLH_male.pkl'
    model.write_bytes(b'model')
    sample = 'completed_clip'
    metadata = {'frames': [{'output_index': 0, 'gt_frame_time': 't1'}]}
    MODULE.write_json(source / 'humoto_input' / sample / 'behave_metadata.json', metadata)
    MODULE.write_json(output / 'provenance' / f'{sample}.json', {'source_metadata': metadata})
    MODULE.write_json(output / 'provenance' / f'{sample}_smplh_validation.json',
                      {'gender': 'male', 'smplh_model': str(model)})
    work = output / '_render_work' / sample
    MODULE.write_json(work / 'renderer_validation.json', {'samples': 32, 'joint_visibility': True})
    full = dict(metadata, full_human_gt_ready=True, gt_glb_parts=['person', 'object'], smplh_model=str(model))
    gt = output / 'ground_truth' / sample
    MODULE.write_json(gt / 'behave_metadata.json', full)
    files = [gt / 'frame_0000.glb', work / 'frame_0000.npz']
    files += [gt / 'dynamic' / f'object_{p:03d}' / 'frame_0000.glb' for p in range(2)]
    for variant in MODULE.VARIANTS:
        target = output / variant / 'humoto_input' / sample
        MODULE.write_json(target / 'behave_metadata.json', full)
        files.append(target / 'frames/frame_0000.png')
        files += [target / 'masks' / f'frame_0000_object_{p:03d}.png' for p in range(2)]
        link = output / variant / 'humoto_gt' / sample
        link.parent.mkdir(parents=True)
        link.symlink_to(gt, target_is_directory=True)
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'output')
    return source, output, sample, model


def test_resume_skips_legacy_complete_sequence_without_batch_status(prepared_sequence, monkeypatch, capsys):
    source, output, sample, model = prepared_sequence
    monkeypatch.setattr(sys, 'argv', ['prepare', '--source-root', str(source), '--output-root', str(output),
                                     '--smplh-model', str(model), '--sample', sample])
    def unexpected(*args, **kwargs):
        pytest.fail('A completed sequence must not prepare images, geometry, or launch Blender')
    monkeypatch.setattr(MODULE, 'prepare_images', unexpected)
    monkeypatch.setattr(MODULE, 'prepare_geometry', unexpected)
    monkeypatch.setattr(MODULE.subprocess, 'run', unexpected)
    MODULE.main()
    assert f'Skipping complete sequence: {sample}' in capsys.readouterr().out
    assert json.loads((output / 'preparation_status.json').read_text())['samples'] == [sample]


@pytest.mark.parametrize('damage', ['missing_mask', 'empty_gt', 'unfinished_metadata', 'bad_json',
                                   'changed_source', 'changed_model', 'changed_render_samples'])
def test_resume_retries_incomplete_or_changed_sequences(prepared_sequence, damage):
    source, output, sample, model = prepared_sequence
    render_samples = 32
    if damage == 'missing_mask':
        (output / 'rendered/humoto_input' / sample / 'masks/frame_0000_object_001.png').unlink()
    elif damage == 'empty_gt':
        (output / 'ground_truth' / sample / 'dynamic/object_001/frame_0000.glb').write_bytes(b'')
    elif damage in ('unfinished_metadata', 'bad_json'):
        path = output / 'captured/humoto_input' / sample / 'behave_metadata.json'
        if damage == 'bad_json':
            path.write_text('{')
        else:
            data = json.loads(path.read_text())
            data['full_human_gt_ready'] = False
            MODULE.write_json(path, data)
    elif damage == 'changed_source':
        MODULE.write_json(source / 'humoto_input' / sample / 'behave_metadata.json',
                          {'frames': [{'output_index': 0, 'gt_frame_time': 't2'}]})
    elif damage == 'changed_model':
        model = model.with_name('different.pkl')
    else:
        render_samples = 64
    assert not MODULE.sequence_complete(source, output, sample, model, None, render_samples)


def test_force_rebuilds_complete_sequence(prepared_sequence, monkeypatch):
    source, output, sample, model = prepared_sequence
    monkeypatch.setattr(sys, 'argv', ['prepare', '--source-root', str(source), '--output-root', str(output),
                                     '--smplh-model', str(model), '--sample', sample, '--force'])
    class RebuildStarted(Exception):
        pass
    def start(*args):
        raise RebuildStarted
    monkeypatch.setattr(MODULE, 'prepare_images', start)
    with pytest.raises(RebuildStarted):
        MODULE.main()


def test_cutout_preserves_foreground_and_replaces_only_background():
    rgb = Image.fromarray(np.full((2, 3, 3), 77, dtype=np.uint8))
    masks = [Image.fromarray(np.array([[255, 0, 0], [0, 0, 0]], dtype=np.uint8)),
             Image.fromarray(np.array([[0, 255, 0], [0, 0, 0]], dtype=np.uint8))]
    result = np.asarray(MODULE.foreground_image(rgb, masks))
    assert np.all(result[0, :2] == 77)
    assert np.all(result[0, 2] == 255)
    assert np.all(result[1] == 255)


def test_human_fit_matching_uses_timestamp_not_object_array_index():
    frames = [{'gt_frame_time': 't0004.000', 'gt_index': 100},
              {'gt_frame_time': 't0003.000', 'gt_index': 200}]
    assert MODULE.exact_fit_indices(['t0003.000', 't0004.000'], frames) == [1, 0]
    with pytest.raises(KeyError):
        MODULE.exact_fit_indices(['t0003.000'], frames)


def test_zero_distortion_preserves_pixel_coordinates():
    mx, my = MODULE.distortion_maps(dict(fx=100, fy=110, cx=3, cy=2), 8, 6)
    yy, xx = np.indices((6, 8))
    np.testing.assert_allclose(mx, xx, atol=1e-5)
    np.testing.assert_allclose(my, yy, atol=1e-5)


def test_human_and_object_share_camera_transform():
    metadata = {'world_to_selected_opencv_camera': {
        'rotation': [[0, -1, 0], [1, 0, 0], [0, 0, 1]], 'translation': [2, 3, 4]}}
    np.testing.assert_allclose(MODULE.transform_to_camera([[1, 2, 3]], metadata), [[0, 4, 7]])


@pytest.mark.parametrize('dataset, flags, expected', [
    ('humoto', [], True),
    ('humoto', ['--no-recon-skip-object-level'], False),
    ('physics', [], False),
    ('physics', ['--recon-skip-object-level'], True),
])
def test_object_metrics_can_be_enabled_for_full_humoto_gt(tmp_path, monkeypatch, dataset, flags, expected):
    spec = importlib.util.spec_from_file_location(
        'domain_gap_statistical_eval', PATH.with_name('run_physics_statistical_eval.py'))
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    monkeypatch.setattr(sys, 'argv', ['eval', '--dataset-kind', dataset,
                                     '--eval-root', str(tmp_path), *flags])
    args = evaluator.parse_args()
    monkeypatch.setattr(evaluator, 'parse_args', lambda: args)
    monkeypatch.setattr(evaluator, 'discover_humoto_samples', lambda *a: [])
    monkeypatch.setattr(evaluator, 'discover_samples', lambda *a: [])

    class SetupComplete(Exception):
        pass

    def stop_before_inference(*a):
        raise SetupComplete

    monkeypatch.setattr(evaluator, 'discover_prediction_model_tags', stop_before_inference)
    with pytest.raises(SetupComplete):
        evaluator.main()
    assert args.recon_skip_object_level is expected
