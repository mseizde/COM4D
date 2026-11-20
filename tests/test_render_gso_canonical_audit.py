import importlib.util
import json
from pathlib import Path
import sys


SCRIPT = Path(__file__).parents[1] / "scripts" / "render_gso_canonical_audit.py"
SPEC = importlib.util.spec_from_file_location("render_gso_canonical_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_discovery_only_includes_used_gso_assets(tmp_path):
    metadata = tmp_path / "metadata" / "sequence_000001"
    metadata.mkdir(parents=True)
    mesh = tmp_path / "used.obj"
    mesh.write_text("# fixture\n")
    payload = {
        "objects": {
            "asset_0": {
                "mesh_path": str(mesh),
                "asset_metadata": {"source": "kubric_gso", "asset_id": "Used_GSO"},
            },
            "floor": {"type": "plane"},
            "other": {
                "mesh_path": str(tmp_path / "other.obj"),
                "asset_metadata": {"source": "something_else", "asset_id": "Other"},
            },
        }
    }
    (metadata / "physics_metadata.json").write_text(json.dumps(payload))
    records = MODULE.discover_used_assets(tmp_path)
    assert list(records) == ["Used_GSO"]
    assert records["Used_GSO"].sequences == {"sequence_000001"}


def test_inventory_refresh_preserves_human_decisions(tmp_path):
    mesh = tmp_path / "used.obj"
    mesh.write_text("# fixture\n")
    records = {
        "Used_GSO": MODULE.AssetRecord("Used_GSO", mesh, {"seq"}, {str(mesh)})
    }
    decisions = tmp_path / "gso_canonical_orientation_decisions.json"
    decisions.write_text(json.dumps({
        "assets": {
            "Used_GSO": {
                "status": "rotate",
                "rotation_euler_xyz_degrees": [-90, 0, 180],
                "symmetry": "none",
                "notes": "reviewed",
            }
        }
    }))
    MODULE.write_inventory(records, tmp_path, decisions)
    result = json.loads(decisions.read_text())
    decision = result["assets"]["Used_GSO"]
    assert decision["status"] == "accepted"
    assert decision["rotation_euler_xyz_degrees"] == [-90, 0, 180]
    assert decision["symmetry"] == "C1"
    assert decision["notes"] == "reviewed"
    MODULE.validate_decisions(decisions)
