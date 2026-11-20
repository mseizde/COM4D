"""Shared symmetry labels for object-pose supervision.

The labels describe right-multiplication symmetries of an object's local
canonical frame.  They are intentionally small and stable because they travel
with every per-part pose target in a training batch.
"""

from __future__ import annotations


POSE_SYMMETRY_TO_ID = {
    "C1": 0,
    "C2_y": 1,
    "C4_y": 2,
    "C6_y": 3,
    "C_inf_y": 4,
    "D2_xyz": 5,
    "D_inf_y": 6,
    "SO3": 7,
}
POSE_SYMMETRY_C1 = POSE_SYMMETRY_TO_ID["C1"]


def pose_symmetry_id(value: object | None, object_name: object | None = None) -> int:
    """Return a conservative symmetry ID for one manifest part.

    Explicit reviewed metadata wins.  The name fallback is restricted to the
    procedural primitives used by the physics generators; unrecognised assets
    stay C1 rather than receiving an unjustified symmetry exemption.
    """
    if isinstance(value, str) and value in POSE_SYMMETRY_TO_ID:
        return POSE_SYMMETRY_TO_ID[value]
    name = str(object_name or "")
    if name.startswith("ball_"):
        return POSE_SYMMETRY_TO_ID["SO3"]
    if name.startswith("cylinder_"):
        return POSE_SYMMETRY_TO_ID["C_inf_y"]
    if name.startswith("rigid_") or name == "occluder_box":
        return POSE_SYMMETRY_TO_ID["D2_xyz"]
    return POSE_SYMMETRY_C1
