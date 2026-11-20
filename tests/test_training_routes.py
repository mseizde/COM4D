"""Check route validation and the trainer's actual sampling/logging branches."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from src.utils.training_routes import resolve_df_modes


@pytest.mark.parametrize("matrix,expected", [
    (False, {"3d", "4d", "physics", "single"}),
    (True, {"4d"}),
])
def test_defaults_preserve_legacy_df_and_allow_matrix_plus_4d(matrix, expected):
    config = OmegaConf.create({"df_enabled": True, "df_modes": None})
    assert resolve_df_modes(config, matrix_training_enabled=matrix) == expected


def test_explicit_nonphysics_modes_and_disabled_df():
    config = OmegaConf.create({"df_enabled": True, "df_modes": ["3d", "4d"]})
    assert resolve_df_modes(config, matrix_training_enabled=True) == {"3d", "4d"}
    config.df_enabled = False
    assert resolve_df_modes(config, matrix_training_enabled=True) == set()


@pytest.mark.parametrize("modes", ["4d", [], ["typo"], 4, [["4d"]]])
def test_invalid_df_routes_fail_early(modes):
    with pytest.raises(ValueError, match="train.df_modes"):
        resolve_df_modes({"df_enabled": True, "df_modes": modes}, matrix_training_enabled=True)


def test_explicit_physics_df_cannot_overlap_matrix():
    with pytest.raises(ValueError, match="owns physics"):
        resolve_df_modes({"df_enabled": True, "df_modes": ["physics", "4d"]},
                         matrix_training_enabled=True)


def trainer_main():
    source = Path(__file__).resolve().parents[1] / "src/train_com4d.py"
    main = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "main")
    return source, main


def execute(nodes, source, namespace):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)


def test_sampling_and_df_logging_follow_each_batch_route():
    # Execute production branches without importing the GPU trainer or datasets.
    source, main = trainer_main()
    nodes = list(ast.walk(main))
    routes = [next(node for node in nodes if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == name for t in node.targets))
              for name in ("matrix_training_active", "df_active")]
    sampling = next(node for node in nodes if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name) and node.test.id == "df_active")
    logging = next(node for node in nodes if isinstance(node, ast.If)
                   and isinstance(node.test, ast.BoolOp)
                   and ast.unparse(node.test).startswith("df_active and context_mask"))
    context_builder = next(node for node in main.body if isinstance(node, ast.FunctionDef)
                           and node.name == "build_df_context_mask")
    namespace = dict(
        torch=torch, accelerator=SimpleNamespace(device="cpu"),
        matrix_training_enabled=True, df_enabled=True, df_modes={"4d"},
        latents=torch.zeros(4, 2, 4), num_parts=torch.tensor([3, 1]), num_objects=2,
        configs={"train": dict(weighting_scheme="none", logit_mean=0., logit_std=1., mode_scale=1.)},
        noise_scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=100),
                                        timesteps=torch.arange(100)),
        compute_density_for_timestep_sampling=lambda batch_size, **kwargs:
            (torch.arange(batch_size) + 20.5) / 100,
        df_context_mode="prefix_k", df_context_k=1, df_context_p=0.5, _clean_timestep=0,
    )
    execute([context_builder], source, namespace)
    # Reuse the same locals, including old masks, to catch leakage between batches.
    for mode in ("4d", "physics", "3d", "single", "4d"):
        namespace.update(mode=mode, logs={})
        execute(routes + [sampling], source, namespace)
        assert namespace["matrix_training_active"] == (mode == "physics")
        if mode == "4d":
            assert namespace["context_mask"].tolist() == [True, False, False, False]
            assert namespace["timesteps"].tolist() == [0, 21, 22, 23]
        else:
            assert namespace["context_mask"] is None
            assert namespace["timesteps"].tolist() == [20, 20, 20, 21]
        if mode == "physics":
            # Matrix preparation later supplies its own target-only mask.
            namespace["context_mask"] = torch.tensor([True, True, False, False])
        execute([logging], source, namespace)
        assert ("df/target_ratio" in namespace["logs"]) == (mode == "4d")


@pytest.mark.parametrize("history_modes,raises", [({"physics"}, False), ({"4d"}, True)])
def test_df_history_state_overlap_is_checked_per_mode(history_modes, raises):
    source, main = trainer_main()
    guard = next(node for node in main.body if isinstance(node, ast.If)
                 and "df_modes.intersection" in ast.unparse(node.test))
    namespace = dict(history_state_enabled=True, history_state_modes=history_modes, df_modes={"4d"})
    if raises:
        with pytest.raises(ValueError, match="disjoint dataset modes"):
            execute([guard], source, namespace)
    else:
        execute([guard], source, namespace)
