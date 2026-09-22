#!/usr/bin/env python3
"""Install staged partial-visibility RGB and sphere trajectories with a backup."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import shutil

PROJECT = Path(__file__).resolve().parents[3]
PHYSICS = Path('/mnt/mocap_b/work/com4d/datasets/processed/physics')
DEST = PHYSICS / 'processed_partial_visibility_100_seqnorm_static'
SPHERE = PHYSICS / 'processed_partial_visibility_sphere_gap_v2'
COLORS = PHYSICS / 'partial_visibility_diverse_colors'
SPHERE_MANIFEST = PROJECT / 'dataset_json/physics_partial_visibility_sphere_gap_v2_clean.json'
MANIFESTS = [PROJECT / 'dataset_json/physics_partial_visibility_100_seqnorm_static_clean.json',
             PROJECT / 'dataset_json/physics_partial_visibility_100_seqnorm_static.json']
SECTIONS = ('glb', 'masks_amodal', 'masks_visible', 'metadata', 'render')


def paths(root: Path, name: str) -> list[Path]:
    return [root / section / name for section in SECTIONS] + [
        root / 'preprocessed' / f'{name}_frame_{idx:04d}' for idx in range(48)
    ]


def remap(value, old: str, new: str):
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [remap(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: remap(item, old, new) for key, item in value.items()}
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--sphere-root', type=Path, default=SPHERE)
    parser.add_argument('--sphere-manifest', type=Path, default=SPHERE_MANIFEST)
    args = parser.parse_args()
    original = [json.loads(path.read_text()) for path in MANIFESTS]
    replacement = json.loads(args.sphere_manifest.read_text())
    sphere_names = sorted(name for name in original[0] if name.startswith('sphere_hits_cuboid_occluded_'))
    color_names = sorted(set(original[0]) - set(sphere_names))
    assert len(sphere_names) == 25 and len(color_names) == 75
    assert set(replacement) == set(sphere_names)
    assert all(set(data) == set(original[0]) for data in original)
    assert all(len(replacement[name]) >= 4 for name in sphere_names)
    for name in sphere_names:
        for path in paths(args.sphere_root, name) + paths(DEST, name):
            if not path.is_dir():
                raise FileNotFoundError(path)
        for frame in replacement[name]:
            files = [frame['surface_path'], frame['image_path'], frame['physics_metadata_path']]
            files += frame['visible_mask_paths'] + frame['amodal_mask_paths']
            for file in files:
                if not Path(file).is_file():
                    raise FileNotFoundError(file)
    for name in color_names:
        source = COLORS / name
        if (source / 'rgb_color_mode.txt').read_text().strip() != 'diverse_v2':
            raise ValueError(f'Incorrect color mode: {name}')
        if json.loads((source / 'physics_metadata.json').read_text()) != json.loads((DEST / 'metadata' / name / 'physics_metadata.json').read_text()):
            raise ValueError(f'Camera or physics metadata differs: {name}')
        for idx in range(48):
            if not (source / 'render_rgb' / f'frame_{idx:04d}.png').is_file():
                raise FileNotFoundError(source / 'render_rgb' / f'frame_{idx:04d}.png')
    print(f'Validated {len(sphere_names)} regenerated sphere sequences and {len(color_names)} color sequences')
    if not args.execute:
        print('Dry run complete; add --execute to install them')
        return
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stage = PHYSICS / f'.partial_visibility_v2_stage_{stamp}'
    backup = PHYSICS / f'processed_partial_visibility_100_seqnorm_static_before_v2_{stamp}'
    for name in sphere_names:
        for source, target in zip(paths(args.sphere_root, name), paths(stage, name)):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
        for idx in range(48):
            path = stage / 'preprocessed' / f'{name}_frame_{idx:04d}' / 'num_parts.json'
            info = json.loads(path.read_text())
            info = remap(info, str(args.sphere_root), str(DEST))
            path.write_text(json.dumps(info, separators=(',', ':')))
        print('Staged sphere', name, flush=True)
    for name in color_names:
        target = stage / 'render' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(COLORS / name / 'render_rgb', target)
        print('Staged colors', name, flush=True)
    updated = []
    for data in original:
        result = copy.deepcopy(data)
        for name in sphere_names:
            result[name] = remap(copy.deepcopy(replacement[name]), str(args.sphere_root), str(DEST))
        updated.append(result)
    backup.mkdir()
    for manifest in MANIFESTS:
        shutil.copy2(manifest, backup / manifest.name)
    (backup / 'replacement_plan.json').write_text(json.dumps({
        'sphere_names': sphere_names, 'color_names': color_names,
        'source_sphere': str(args.sphere_root), 'source_colors': str(COLORS),
        'destination': str(DEST), 'stage': str(stage), 'backup': str(backup),
    }, indent=2))
    for name in sphere_names:
        for source, target, saved in zip(paths(stage, name), paths(DEST, name), paths(backup, name)):
            saved.parent.mkdir(parents=True, exist_ok=True)
            target.rename(saved)
            source.rename(target)
        print('Installed sphere', name, flush=True)
    for name in color_names:
        target = DEST / 'render' / name
        saved = backup / 'render' / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        target.rename(saved)
        (stage / 'render' / name).rename(target)
        print('Installed colors', name, flush=True)
    for path, data in zip(MANIFESTS, updated):
        temp = path.with_suffix('.json.partial_visibility_v2_tmp')
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(path)
    print('Installed manifests; backup:', backup)


if __name__ == '__main__':
    main()
