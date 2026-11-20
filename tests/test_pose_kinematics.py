import math

import torch

from src.train_com4d import (
    _quaternion_from_world_angular_delta,
    _world_rotation_increment_xyzw,
)


def test_world_rotation_increment_round_trip_and_shortest_branch():
    current = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    delta = torch.tensor([[0.2, -0.1, 0.3]])
    following = _quaternion_from_world_angular_delta(delta)

    recovered = _world_rotation_increment_xyzw(current, following)
    recovered_negated = _world_rotation_increment_xyzw(current, -following)

    assert torch.allclose(recovered, delta, atol=1e-6)
    assert torch.allclose(recovered_negated, delta, atol=1e-6)


def test_world_rotation_increment_is_finite_and_differentiable_near_identity():
    delta = torch.tensor([[1e-9, -2e-9, 3e-9]], requires_grad=True)
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    following = _quaternion_from_world_angular_delta(delta)
    recovered = _world_rotation_increment_xyzw(identity, following)
    recovered.square().sum().backward()

    assert torch.isfinite(recovered).all()
    assert delta.grad is not None
    assert torch.isfinite(delta.grad).all()


def test_world_rotation_increment_stays_on_short_log_branch_near_pi():
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    delta = torch.tensor([[0.0, 0.0, math.pi - 1e-4]])
    following = _quaternion_from_world_angular_delta(delta)
    recovered = _world_rotation_increment_xyzw(identity, following)

    assert torch.allclose(recovered, delta, atol=1e-5)
    assert recovered.norm(dim=-1).item() <= math.pi + 1e-6
