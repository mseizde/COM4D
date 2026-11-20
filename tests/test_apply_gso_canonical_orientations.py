import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


SCRIPT = Path(__file__).parents[1] / "scripts" / "apply_gso_canonical_orientations.py"
SPEC = importlib.util.spec_from_file_location("apply_gso_canonical_orientations", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_local_rotation_and_inverse_pose_preserve_world_geometry():
    points = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.5, -0.2]], dtype=np.float32)
    payload = {"parts": [{"surface_points": points, "surface_normals": points.copy()}]}
    semantic = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    transformed = MODULE.transform_canonical_payload(payload, {0: semantic})
    source_rotation = Rotation.from_euler("xyz", [10, 20, 30], degrees=True)
    source_quaternion = source_rotation.as_quat().tolist()
    target_quaternion = MODULE.transform_pose_quaternions([source_quaternion], {0: semantic})
    MODULE.validate_world_round_trip(
        payload, transformed, [source_quaternion], target_quaternion, {0: semantic}
    )
    expected = points @ semantic.T
    assert np.allclose(transformed["parts"][0]["surface_points"], expected)


def test_only_selected_parts_are_rotated():
    payload = {
        "parts": [
            {"surface_points": np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)},
            {"surface_points": np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32)},
        ]
    }
    semantic = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    transformed = MODULE.transform_canonical_payload(payload, {0: semantic})
    assert np.allclose(transformed["parts"][0]["surface_points"], [[0.0, 0.0, -1.0]])
    assert np.array_equal(
        transformed["parts"][1]["surface_points"], payload["parts"][1]["surface_points"]
    )
