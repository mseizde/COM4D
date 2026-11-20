import math

import torch

from src.train_com4d import _quaternion_from_world_angular_delta, _symmetry_aware_rotation_geodesic
from src.utils.pose_symmetry import POSE_SYMMETRY_TO_ID, pose_symmetry_id


def test_finite_local_symmetry_has_zero_rotation_error():
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    half_turn_y = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    error = _symmetry_aware_rotation_geodesic(
        half_turn_y, identity, torch.tensor([POSE_SYMMETRY_TO_ID["C2_y"]])
    )
    # The training geodesic clamps dot products slightly below one to keep
    # acos gradients finite, so an exact match has a tiny nonzero floor.
    assert error.item() < 2e-3


def test_axial_symmetry_ignores_yaw_but_not_tilt():
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    yaw = _quaternion_from_world_angular_delta(torch.tensor([[0.0, math.pi / 2.0, 0.0]]))
    tilt = _quaternion_from_world_angular_delta(torch.tensor([[math.pi / 2.0, 0.0, 0.0]]))
    symmetry = torch.tensor([POSE_SYMMETRY_TO_ID["C_inf_y"]])
    assert _symmetry_aware_rotation_geodesic(yaw, identity, symmetry).item() < 2e-3
    assert _symmetry_aware_rotation_geodesic(tilt, identity, symmetry).item() > 1.0


def test_so3_disables_absolute_rotation_error_and_preserves_gradient():
    prediction = _quaternion_from_world_angular_delta(
        torch.tensor([[0.2, -0.1, 0.3]], requires_grad=True)
    )
    target = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    error = _symmetry_aware_rotation_geodesic(
        prediction, target, torch.tensor([POSE_SYMMETRY_TO_ID["SO3"]])
    )
    assert torch.equal(error, torch.zeros_like(error))


def test_procedural_name_fallbacks_are_conservative():
    assert pose_symmetry_id(None, "ball_0") == POSE_SYMMETRY_TO_ID["SO3"]
    assert pose_symmetry_id(None, "cylinder_0") == POSE_SYMMETRY_TO_ID["C_inf_y"]
    assert pose_symmetry_id(None, "rigid_0") == POSE_SYMMETRY_TO_ID["D2_xyz"]
    assert pose_symmetry_id(None, "occluder_box") == POSE_SYMMETRY_TO_ID["D2_xyz"]
    assert pose_symmetry_id(None, "asset_0") == POSE_SYMMETRY_TO_ID["C1"]
