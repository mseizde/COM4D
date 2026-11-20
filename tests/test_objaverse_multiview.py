import importlib.util
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_orbit_is_deterministic_closed_and_irregular():
    renderer = _load_module(
        "render_multiview_orbit",
        ROOT / "datasets/preprocess/render_multiview_orbit.py",
    )
    first = renderer.make_orbit("asset-a", 16, 42, 10, 20, 8, 15, 0.18)
    second = renderer.make_orbit("asset-a", 16, 42, 10, 20, 8, 15, 0.18)
    assert first == second
    azimuths = first[0]
    steps = [
        (azimuths[(index + 1) % 16] - azimuths[index]) % 360
        for index in range(16)
    ]
    assert abs(sum(steps) - 360.0) < 1e-6
    assert len({round(step, 4) for step in steps}) > 1


def test_canonical_multiview_manifest(tmp_path):
    manifest_module = _load_module(
        "objaverse_json",
        ROOT / "datasets/preprocess/objaverse_json.py",
    )
    point_root = tmp_path / "points"
    render_root = tmp_path / "renders"
    glb_root = tmp_path / "glbs"
    (point_root / "abc_mesh").mkdir(parents=True)
    (point_root / "abc_mesh" / "points.npy").touch()
    (render_root / "abc").mkdir(parents=True)
    for index in range(3):
        (render_root / "abc" / f"render_{index:03d}.png").touch()
    (render_root / "abc" / "cameras.json").write_text(json.dumps({
        "frames": [{"image_path": "render_000.png", "azimuth_degrees": 12.0}]
    }))
    (glb_root / "abc").mkdir(parents=True)
    (glb_root / "abc" / "mesh.glb").touch()
    manifest = manifest_module.build_manifest(
        point_root, render_root, glb_root,
        image_glob="render_*.png", canonical_multiview=True,
    )
    assert list(manifest) == ["abc"]
    assert len(manifest["abc"]) == 3
    assert manifest["abc"][0]["canonical_surface_path"].endswith("points.npy")
    assert manifest["abc"][0]["closed_orbit"] is True
    assert manifest["abc"][0]["canonical_only"] is True
    assert manifest["abc"][0]["orbit_sampling_modes"] == [
        "uniform", "stratified", "contiguous"
    ]
    assert manifest["abc"][0]["motion_types"] == ["dynamic-rigid"]


def test_canonical_asset_collapses_mesh_parts_to_one_object():
    from src.datasets.animated_frame import (
        _collapse_surface_to_object,
        _filter_frame_parts,
    )

    whole_object = {"surface_points": "whole", "surface_normals": "normals"}
    surface_data = {
        "object": whole_object,
        "parts": [{"surface_points": "a"}, {"surface_points": "b"}],
    }
    frame = {
        "object_names": ["asset-id"],
        "motion_types": ["dynamic-rigid"],
        "visibility": [1.0],
    }

    collapsed = _collapse_surface_to_object(surface_data)
    filtered_frame, filtered_surface = _filter_frame_parts(
        frame, collapsed, (), frozenset()
    )

    assert filtered_frame == frame
    assert filtered_surface["parts"] == [whole_object]


def test_orbit_sampler_is_unique_and_can_reverse():
    source = (ROOT / "src/datasets/animated_frame.py").read_text()
    start = source.index("def sample_ordered_orbit_indices(")
    end = source.index("\ndef _selected_part_indices", start)
    namespace = {"random": random, "math": __import__("math")}
    exec(source[start:end], namespace)
    sample = namespace["sample_ordered_orbit_indices"]
    forward = sample(16, 4, modes=["uniform"], reverse_probability=0.0,
                     index_jitter=0, rng=random.Random(7))
    reverse = sample(16, 4, modes=["uniform"], reverse_probability=1.0,
                     index_jitter=0, rng=random.Random(7))
    assert len(set(forward)) == 4
    assert reverse == [(2 * forward[0] - index) % 16 for index in forward]


def test_consecutive_eight_view_orbit_sampling():
    source = (ROOT / "src/datasets/animated_frame.py").read_text()
    start = source.index("def sample_ordered_orbit_indices(")
    end = source.index("\ndef _selected_part_indices", start)
    namespace = {"random": random, "math": __import__("math")}
    exec(source[start:end], namespace)
    indices = namespace["sample_ordered_orbit_indices"](
        16, 8, modes=["contiguous"], stride_choices=[1],
        reverse_probability=0.0, index_jitter=0, rng=random.Random(11),
    )
    assert all((right - left) % 16 == 1 for left, right in zip(indices, indices[1:]))
