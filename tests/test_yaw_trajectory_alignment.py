import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.metric_utils import align_umeyama, similarity_transform_umeyama


def load_evaluator(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("known_scale", [False, True])
def test_recovers_translation_scale_and_yaw(axis, known_scale):
    points = np.random.default_rng(8).normal(size=(40, 3))
    rotation = Rotation.from_euler(axis, -1.2).as_matrix()
    scale = 1.0 if known_scale else 2.3
    translation = np.array([0.6, -2.0, 1.1])
    target = scale * points @ rotation.T + translation
    transform = similarity_transform_umeyama(
        points, target, known_scale=known_scale, yaw_only=True, up_axis=axis
    )
    np.testing.assert_allclose(transform[:3, :3], scale * rotation, atol=1e-12)
    np.testing.assert_allclose(transform[:3, 3], translation, atol=1e-12)


def test_tilt_is_not_fitted_and_scale_uses_constrained_rotation():
    # Full Sim(3) can fit this tilt exactly; Y-only rotation cannot.
    points = np.concatenate([np.eye(3), -np.eye(3)])
    tilted = points @ Rotation.from_euler("x", 60, degrees=True).as_matrix().T
    scale, rotation, translation = align_umeyama(tilted, points, yaw_only=True, up_axis="y")
    assert scale == pytest.approx(2 / 3)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(translation, 0, atol=1e-12)
    full = similarity_transform_umeyama(points, tilted)
    np.testing.assert_allclose(points @ full[:3, :3].T + full[:3, 3], tilted, atol=1e-12)
    assert np.linalg.norm(scale * points @ rotation.T - tilted) > 0.1


def test_noisy_fit_is_at_least_as_good_as_dense_yaw_search():
    rng = np.random.default_rng(19)
    points = rng.normal(size=(30, 3)) * [2, 1, 0.4]
    target = 1.6 * points @ Rotation.from_euler("xyz", [0.2, 0.7, -0.3]).as_matrix().T
    target += rng.normal(scale=0.05, size=target.shape) + [1, 2, 3]
    scale, rotation, translation = align_umeyama(target, points, yaw_only=True, up_axis="y")
    actual_cost = np.sum((scale * points @ rotation.T + translation - target) ** 2)
    p, q = points - points.mean(0), target - target.mean(0)
    rotations = Rotation.from_euler("y", np.linspace(-np.pi, np.pi, 2001)[:, None]).as_matrix()
    rotated = np.einsum("kij,nj->kni", rotations, p)
    scales = np.maximum(np.einsum("kni,ni->k", rotated, q) / np.sum(p**2), 0)
    costs = np.sum((scales[:, None, None] * rotated - q) ** 2, axis=(1, 2))
    assert actual_cost <= costs.min() + 1e-10


def test_vertical_and_stationary_tracks_choose_zero_unobservable_yaw():
    points = np.zeros((5, 3))
    points[:, 1] = np.arange(5)
    scale, rotation, translation = align_umeyama(2 * points + [1, 2, 3], points, yaw_only=True, up_axis="y")
    assert scale == pytest.approx(2)
    np.testing.assert_allclose(rotation, np.eye(3))
    np.testing.assert_allclose(translation, [1, 2, 3])
    scale, rotation, translation = align_umeyama(np.ones((3, 3)), np.zeros((3, 3)), yaw_only=True, up_axis="y")
    assert scale == 1
    np.testing.assert_allclose(rotation, np.eye(3))
    np.testing.assert_allclose(translation, 1)
    with pytest.raises(ValueError, match="positive scale"):
        align_umeyama(-points, points, yaw_only=True, up_axis="y")


def test_reconstruction_and_physics_entrypoints_share_yaw_convention(tmp_path, monkeypatch):
    recon = load_evaluator("evaluate_reconstruction")
    physics = load_evaluator("evaluate_physics")
    rotation = Rotation.from_euler("y", 0.7).as_matrix()
    scale, translation = 1.7, np.array([0.3, -0.2, 0.5])
    expected = np.eye(4)
    expected[:3, :3], expected[:3, 3] = scale * rotation, translation
    metadata = {"fps": 30, "objects": {f"ball_{i}": {"dynamic": True} for i in range(2)}, "frames": []}
    for frame in range(4):
        record = {"frame": frame, "objects": {}}
        for obj in range(2):
            center = np.array([obj + 0.2 * frame, 0.1 * frame**2, 0.3 * obj * frame])
            mesh = trimesh.creation.box(extents=[0.2, 0.3, 0.4])
            mesh.apply_translation(center)
            for side in ("pred", "gt"):
                path = tmp_path / side / "dynamic" / f"object_{obj:03d}" / f"frame_{frame:04d}.glb"
                path.parent.mkdir(parents=True, exist_ok=True)
                output = mesh.copy()
                if side == "gt":
                    output.apply_transform(expected)
                output.export(path)
            record["objects"][f"ball_{obj}"] = {"position": (scale * rotation @ center + translation).tolist()}
        metadata["frames"].append(record)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata))

    monkeypatch.setattr(sys, "argv", ["evaluate_reconstruction", "--pred-dir", str(tmp_path / "pred"),
        "--gt-dir", str(tmp_path / "gt"), "--output-dir", str(tmp_path / "recon"),
        "--alignment", "yaw_similarity", "--skip-voxel-iou", "--num-samples", "32"])
    recon.main()
    summary = json.loads((tmp_path / "recon" / "metrics.json").read_text())["summary"]
    assert summary["alignment"] == "yaw_similarity"
    assert summary["alignment_up_axis"] == "y"
    np.testing.assert_allclose(summary["pred_to_gt_transform"], expected, atol=1e-6)

    monkeypatch.setattr(sys, "argv", ["evaluate_physics", "--inference-dir", str(tmp_path / "pred"),
        "--metadata", str(metadata_path), "--metadata-up-axis", "y", "--output-dir", str(tmp_path / "physics"),
        "--trajectory-alignment", "yaw_similarity"])
    physics.main()
    summary = json.loads((tmp_path / "physics" / "metrics.json").read_text())["summary"]
    assert summary["trajectory_alignment"] == "global_yaw_sim3"
    assert summary["trajectory_alignment_up_axis"] == "y"
    assert summary["trajectory_ate_rmse_mean"] < 1e-6
    assert summary["trajectory_alignment_scale"] == pytest.approx(scale, abs=1e-6)
    np.testing.assert_allclose(summary["trajectory_alignment_rotation"], rotation, atol=1e-6)
