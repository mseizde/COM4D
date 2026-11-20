import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SCRIPT = Path(__file__).parents[1] / "scripts" / "migrate_physics_zup_to_yup.py"
SPEC = importlib.util.spec_from_file_location("migrate_physics_zup_to_yup", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_zup_vectors_become_yup():
    converted = MODULE._rotate_vectors([[1.0, 2.0, 3.0]])
    assert np.allclose(converted, [[1.0, 3.0, -2.0]])
    gravity = MODULE._rotate_vectors([[0.0, 0.0, -9.81]])
    assert np.allclose(gravity, [[0.0, -9.81, 0.0]])


def test_pose_conjugation_preserves_rotated_world_geometry():
    local = np.asarray([[0.2, -0.4, 0.7], [1.0, 0.0, -0.5]])
    source_rotation = Rotation.from_euler("xyz", [20.0, -15.0, 35.0], degrees=True).as_matrix()
    source_quaternion = Rotation.from_matrix(source_rotation).as_quat().tolist()
    source_translation = np.asarray([1.5, -0.25, 0.8])

    frame = MODULE.transform_frame_metadata(
        {
            "object_translation": [source_translation.tolist()],
            "object_quaternion_xyzw": [source_quaternion],
        }
    )
    converted_rotation = Rotation.from_quat(frame["object_quaternion_xyzw"][0]).as_matrix()
    converted_translation = np.asarray(frame["object_translation"][0])
    converted_local = local @ MODULE.ZUP_TO_YUP.T

    source_world = local @ source_rotation.T + source_translation
    converted_world = converted_local @ converted_rotation.T + converted_translation
    assert np.allclose(converted_world, source_world @ MODULE.ZUP_TO_YUP.T, atol=1e-7)


def test_surface_migration_rotates_nested_object_and_parts(tmp_path):
    source = tmp_path / "source.npy"
    destination = tmp_path / "out" / "points.npy"
    payload = {
        "object": {
            "surface_points": np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32),
            "surface_normals": np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
        },
        "parts": [
            {
                "surface_points": np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32),
                "surface_normals": np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32),
            }
        ],
    }
    np.save(source, payload)

    MODULE.migrate_surface(source, destination, overwrite=False)
    migrated = np.load(destination, allow_pickle=True).item()
    assert np.allclose(migrated["object"]["surface_points"], [[1.0, 3.0, -2.0]])
    assert np.allclose(migrated["object"]["surface_normals"], [[0.0, 1.0, 0.0]])
    assert np.allclose(migrated["parts"][0]["surface_points"], [[0.0, 0.0, -1.0]])


def test_camera_extrinsics_remain_inverse():
    c2w = np.eye(4)
    c2w[:3, :3] = Rotation.from_euler("xyz", [5.0, 10.0, -20.0], degrees=True).as_matrix()
    c2w[:3, 3] = [1.0, 2.0, 3.0]
    w2c = np.linalg.inv(c2w)
    frame = MODULE.transform_frame_metadata(
        {"camera_to_world": c2w.tolist(), "world_to_camera": w2c.tolist()}
    )
    assert np.allclose(
        np.asarray(frame["world_to_camera"]) @ np.asarray(frame["camera_to_world"]),
        np.eye(4),
        atol=1e-7,
    )


def test_manifest_migration_reuses_shared_canonical_file(tmp_path):
    frame_surface = tmp_path / "frame.npy"
    canonical_surface = tmp_path / "canonical.npy"
    payload = {
        "parts": [{
            "surface_points": np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
            "surface_normals": np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
        }]
    }
    np.save(frame_surface, payload)
    np.save(canonical_surface, payload)
    manifest = {
        "sequence": [
            {
                "surface_path": str(frame_surface),
                "canonical_surface_path": str(canonical_surface),
                "object_translation": [[0.0, 0.0, 1.0]],
                "object_quaternion_xyzw": [[0.0, 0.0, 0.0, 1.0]],
            },
            {
                "surface_path": str(frame_surface),
                "canonical_surface_path": str(canonical_surface),
                "object_translation": [[0.0, 0.0, 2.0]],
                "object_quaternion_xyzw": [[0.0, 0.0, 0.0, 1.0]],
            },
        ]
    }

    migrated, unique_files = MODULE.migrate_manifest(
        manifest, tmp_path / "migrated", overwrite=False
    )
    assert unique_files == 2
    assert migrated["coordinate_convention"]["materialized"] is True
    assert migrated["coordinate_convention"]["enabled"] is False
    frames = migrated["sequence"]
    assert frames[0]["surface_path"] == frames[1]["surface_path"]
    assert frames[0]["canonical_surface_path"] == frames[1]["canonical_surface_path"]
    assert np.allclose(frames[1]["object_translation"], [[0.0, 2.0, 0.0]])
