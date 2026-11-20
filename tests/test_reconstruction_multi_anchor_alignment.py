import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "evaluate_reconstruction.py"
SPEC = importlib.util.spec_from_file_location("evaluate_reconstruction", MODULE_PATH)
evaluate_reconstruction = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(evaluate_reconstruction)


def rotation_z(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.asarray([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def test_select_anchor_frames_is_deterministic() -> None:
    frames = [9, 1, 5, 3, 7]
    assert evaluate_reconstruction.select_anchor_frames(frames, 3, "early") == [1, 3, 5]
    assert evaluate_reconstruction.select_anchor_frames(list(range(16)), 3, "early_uniform") == [0, 1, 3]
    assert evaluate_reconstruction.select_anchor_frames(frames, 3, "uniform") == [1, 5, 9]


def test_cube_rotation_initializations_are_proper_and_unique() -> None:
    rotations = evaluate_reconstruction.proper_axis_rotations()
    assert len(rotations) == 24
    assert all(np.isclose(np.linalg.det(rotation), 1.0) for rotation in rotations)
    flattened = {tuple(rotation.ravel()) for rotation in rotations}
    assert len(flattened) == 24


def test_multi_anchor_similarity_recovers_one_global_transform() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(256, 3)) * np.asarray([1.0, 0.65, 0.35])
    scale = 1.35
    rotation = rotation_z(0.18)
    translation = np.asarray([0.4, -0.25, 0.7])
    expected = np.eye(4)
    expected[:3, :3] = scale * rotation
    expected[:3, 3] = translation

    frame_pairs = []
    for frame, offset in enumerate((0.0, 0.3, 0.8)):
        pred = base + np.asarray([offset, 0.1 * offset, -0.05 * offset])
        gt = evaluate_reconstruction.transform_points(pred, expected)
        frame_pairs.append((frame, pred, gt))

    actual, diagnostics = evaluate_reconstruction.multi_anchor_similarity_transform(
        frame_pairs,
        trim_fraction=0.2,
        max_iterations=30,
        rotation_starts="cube24",
    )

    np.testing.assert_allclose(actual, expected, atol=2e-3)
    assert diagnostics["num_starts"] == 24
    assert diagnostics["num_correspondences"] > 0
    assert diagnostics["cost"] < 1e-3
