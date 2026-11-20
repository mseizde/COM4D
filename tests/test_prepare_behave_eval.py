import importlib.util
from pathlib import Path
import sys

import numpy as np
import trimesh


SCRIPT = Path(__file__).parents[1] / "scripts" / "eval" / "prepare_behave_eval.py"
SPEC = importlib.util.spec_from_file_location("prepare_behave_eval", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_timestamp_matching_rejects_large_errors(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    for name in ("t0003.000", "t0003.033"):
        (masks / f"{name}-k0.obj_rend_mask.png").touch()

    matches = MODULE.build_matches(
        np.array([3.001, 3.034, 3.080]),
        ["t0003.000", "t0003.033"],
        masks,
        camera=0,
        max_error=0.02,
    )

    assert [match.gt_index for match in matches] == [0, 1]
    assert np.allclose([match.error for match in matches], [0.001, 0.001])


def test_full_scan_uses_simplified_template_center(tmp_path):
    category = "chairblack"
    folder = tmp_path / "objects" / category
    folder.mkdir(parents=True)
    simplified = trimesh.Trimesh(
        vertices=np.array([[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [11.0, 3.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        process=False,
    )
    full = trimesh.Trimesh(
        vertices=np.array([[20.0, 0.0, 0.0], [22.0, 0.0, 0.0], [21.0, 3.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        process=False,
    )
    simplified.export(folder / "chairblack_f2500.ply")
    full.export(folder / "chairblack.obj")

    centered, center = MODULE.load_centered_full_mesh(tmp_path, category)

    assert np.allclose(center, [11.0, 1.0, 0.0])
    assert np.allclose(np.asarray(centered.vertices).mean(axis=0), [10.0, 0.0, 0.0])


def test_opencv_to_com4d_preserves_forward_and_flips_image_axes():
    point = np.array([[1.0, 2.0, 3.0]])
    converted = point @ MODULE.OPENCV_TO_COM4D.T
    assert np.allclose(converted, [[-1.0, -2.0, 3.0]])
