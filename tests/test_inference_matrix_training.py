from unittest.mock import patch

import pytest
import torch

from src.models.transformers import PartFrameCrafterDiTModel
from src.schedulers import RectifiedFlowScheduler
from src.utils.inference_matrix_training import (
    block_context, prepare_matrix_training, matrix_training_forward,
)
from src.utils.training_routes import resolve_df_modes


@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("df_enabled", [False, True])
def test_matrix_startup_before_any_batch_is_selected(sequence_parallel, df_enabled):
    """Execute the real startup guard without constructing datasets or models.

    The per-batch sequence_parallel_active local deliberately does not exist:
    consulting it here used to crash matrix training before its first update.
    """
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from src.pipelines.pipeline_partcrafter import resolve_mix_cutoff_steps

    source = Path(__file__).resolve().parents[1] / "src/train_com4d.py"
    main = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "main")
    policy = next(node for node in main.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_sequence_parallel_active_for_mode")
    guard = next(node for node in main.body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == "matrix_training_enabled")
    df_route = next(node for node in main.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "df_modes" for t in node.targets))
    namespace = dict(
        enable_sequence_parallel_attention=sequence_parallel,
        matrix_training_enabled=True, df_enabled=df_enabled, history_state_enabled=False,
        resolve_df_modes=resolve_df_modes,
        enable_object_memory=False,
        configs={"model": {"transformer": {}}, "train": {
            "df_enabled": df_enabled, "df_modes": ["4d"],
            "training_objective": "-v", "dual_spatial_full_conditioning": True,
        }},
        noise_scheduler=RectifiedFlowScheduler(), RectifiedFlowScheduler=RectifiedFlowScheduler,
        matrix_training_cfg={"num_inference_steps": 50, "dynamic_mix_cutoff": 10},
        accelerator=SimpleNamespace(device=torch.device("cpu")),
        logger=SimpleNamespace(info=lambda *args: None),
        resolve_mix_cutoff_steps=resolve_mix_cutoff_steps,
    )
    startup = compile(ast.Module(body=[policy, df_route, guard], type_ignores=[]), str(source), "exec")
    if sequence_parallel:
        with pytest.raises(ValueError, match="ordinary data parallelism"):
            exec(startup, namespace)
    else:
        exec(startup, namespace)
        assert len(namespace["matrix_scheduler"].timesteps) == 50
        assert namespace["matrix_active_mix_steps"] == 11
        assert namespace["df_modes"] == ({"4d"} if df_enabled else set())


def small_model():
    return PartFrameCrafterDiTModel(
        num_attention_heads=2, width=8, in_channels=4, num_layers=5,
        cross_attention_dim=6, max_num_parts=4, max_num_frames=8,
        mixing_mode="inference_matrix", enable_static_embedding=True,
        enable_dynamic_embedding=True,
        explicit_axial_roles={"spatial": [0, 2, 4], "temporal": [1, 3]},
    )


def prepared(block=1, step=0, source="teacher", frames=6):
    clean = torch.randn(frames * 3, 2, 4)
    roles = torch.tensor([1, 0, 2]).repeat(frames)  # deliberately not static-first
    scheduler = RectifiedFlowScheduler(num_train_timesteps=1000)
    scheduler.set_timesteps(3)
    config = dict(block_size=2, max_memory_frames=3, initial_history=True,
                  num_inference_steps=3, history_source=source, guidance_scale=2.0)
    with patch("torch.randint", side_effect=[torch.tensor(block), torch.tensor(step)]):
        result = prepare_matrix_training(clean, [frames], [3], roles, scheduler, config, 1)
    return clean, result


@pytest.mark.parametrize("start,expected,h", [
    (0, [0, 0, 1], 1), (2, [1, 2, 3], 1), (4, [3, 4, 5], 1),
])
def test_context_matches_initial_anchor_and_memory_trimming(start, expected, h):
    assert block_context(6, start, 2, 3) == (expected, h)


def test_context_short_final_block_and_oversized_block():
    assert block_context(5, 4, 2, 3) == ([2, 3, 4], 2)
    assert block_context(8, 0, 8, 6) == (list(range(8)), 0)


@pytest.mark.parametrize("frames,start,selected,history", [
    (8, 0, [0, 0, 1, 2, 3, 4, 5], 1),
    (8, 6, list(range(8)), 6),
    (4, 0, [0, 0, 1, 2, 3], 1),
    (12, 6, list(range(4, 12)), 2),
])
def test_six_frame_blocks_fit_eight_position_context(frames, start, selected, history):
    assert block_context(frames, start, 6, 8) == (selected, history)


def test_full_training_cutoff_keeps_mixing_on_last_scheduler_step():
    from src.pipelines.pipeline_partcrafter import resolve_mix_cutoff_steps

    scheduler = RectifiedFlowScheduler()
    scheduler.set_timesteps(50)
    active = resolve_mix_cutoff_steps(50, 50, legacy_inclusive=True)
    assert active == 50
    with patch("torch.randint", side_effect=[torch.tensor(1), torch.tensor(49)]):
        *_, metadata = prepare_matrix_training(
            torch.randn(24, 2, 4), [8], [3], torch.tensor([0, 1, 1]).repeat(8),
            scheduler, {"block_size": 6, "max_memory_frames": 8}, active,
        )
    assert metadata["plans"][0]["cutoff"] is False
    assert metadata["plans"][0]["history_count"] == 6


@pytest.mark.parametrize("block,targets", [(0, 12), (1, 4)])
def test_six_frame_block_backward_with_24_dataset_banks(block, targets):
    model = small_model().train()
    scheduler = RectifiedFlowScheduler()
    scheduler.set_timesteps(50)
    with patch("torch.randint", side_effect=[torch.tensor(block), torch.tensor(49)]):
        x, _, time, _, context, metadata = prepare_matrix_training(
            torch.randn(24, 2, 4), [8], [3], torch.tensor([0, 1, 1]).repeat(8),
            scheduler, {"block_size": 6, "max_memory_frames": 8}, 50,
        )
    assert int((~context).sum()) == targets
    output = matrix_training_forward(
        model, x, time, torch.randn(24, 3, 6), torch.randn(24, 3, 6), metadata,
    )
    output[~context].square().mean().backward()
    assert torch.isfinite(model.blocks[0].attn1.to_q.weight.grad).all()


def test_preparation_noise_static_context_timestep_and_target_mask():
    clean, (x, noise, time, sigma, context, metadata) = prepared()
    grid, noisy = clean.reshape(6, 3, 2, 4), x.reshape(6, 3, 2, 4)
    torch.testing.assert_close(noisy[:, 1], grid[0, 1].expand_as(noisy[:, 1]))
    torch.testing.assert_close(noise[:3], noise[3:6])
    assert torch.unique(time).numel() == 1
    assert (~context).reshape(6, 3).tolist() == [
        [False]*3, [False]*3, [True, False, True], [True, False, True], [False]*3, [False]*3,
    ]
    assert metadata["plans"][0]["order"].tolist() == [1, 0, 2]
    assert metadata["plans"][0]["cutoff"] is False


@pytest.mark.parametrize("step", [0, 2])
def test_wrapper_matches_inference_matrix_and_masks_future(step):
    torch.manual_seed(20)
    model = small_model().eval()
    clean, (x, noise, time, sigma, context, metadata) = prepared(step=step)
    local, full = torch.randn(18, 3, 6), torch.randn(18, 3, 6)
    processors = dict(model.attn_processors)
    with torch.no_grad():
        actual = model(x, time, encoder_hidden_states_temporal=local,
                       encoder_hidden_states_spatial=full,
                       attention_kwargs={"inference_matrix": metadata}).sample
        assert all(model.attn_processors[k] is v for k, v in processors.items())
        plan = metadata["plans"][0]
        order, selected = plan["order"], plan["selected"]
        def matrix(value):
            return value.reshape(6, 3, *value.shape[1:])[:, order].transpose(0, 1)[:, selected]
        states = matrix(x).clone()
        states[:, 0] = matrix(clean)[:, 0]
        states[0] = clean.reshape(6, 3, 2, 4)[0, 1]
        temporal = matrix(local).clone()
        temporal[0] = matrix(full)[0]
        spatial = temporal if step >= 1 else matrix(full)
        expected = model.forward_matrix(states, time[:1], temporal, spatial,
                                        static_count=1, cutoff=step >= 1).sample
        expected = expected[torch.argsort(order), 1:].transpose(0, 1).flatten(0, 1)
        torch.testing.assert_close(actual[6:12], expected)
        # Alter inaccessible future inputs and their conditions.
        x[12:] += 100
        local[12:] += 100
        full[12:] += 100
        again = matrix_training_forward(model, x, time, local, full, metadata)
        torch.testing.assert_close(actual, again)


def test_checkpointed_backward_matches_non_checkpointed_and_restores_processors():
    torch.manual_seed(9)
    plain, checkpointed = small_model().train(), small_model().train()
    checkpointed.load_state_dict(plain.state_dict())
    checkpointed.gradient_checkpointing = True
    clean, (x, noise, time, sigma, context, metadata) = prepared(step=0)
    local, full = torch.randn(18, 3, 6), torch.randn(18, 3, 6)
    outputs = []
    for model in (plain, checkpointed):
        processors = dict(model.attn_processors)
        output = model(x, time, encoder_hidden_states_temporal=local,
                       encoder_hidden_states_spatial=full,
                       attention_kwargs={"inference_matrix": metadata}).sample
        output[~context].square().mean().backward()
        assert all(model.attn_processors[k] is v for k, v in processors.items())
        outputs.append(output)
    torch.testing.assert_close(*outputs)
    for (name, a), (_, b) in zip(plain.named_parameters(), checkpointed.named_parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            assert torch.isfinite(a.grad).all(), name
            torch.testing.assert_close(a.grad, b.grad)


def test_generated_history_is_detached_and_uses_cfg_scheduler_writeback():
    clean, (x, noise, time, sigma, context, metadata) = prepared(source="generated")
    local, full = torch.ones(18, 3, 6), torch.ones(18, 3, 6)
    metadata.update(rollout_local=local, rollout_full=full)

    class Recorder:
        attn_processors = {}
        enable_frame_embedding = False
        def __init__(self):
            self.calls = []
            self.parameter = torch.tensor(1.0, requires_grad=True)
        def set_attn_processor(self, processors):
            pass
        def forward_matrix(self, states, timestep, temporal, spatial, **kwargs):
            self.calls.append((states.detach().clone(), torch.is_grad_enabled(), kwargs["cutoff"], temporal.clone()))
            # CFG: conditional velocity 1, unconditional 0 -> guided velocity 2.
            return (torch.ones_like(states) * temporal.mean() * self.parameter,)

    model = Recorder()
    output = matrix_training_forward(model, x, time, local, full, metadata)
    assert len(model.calls) == 7  # 3 * (conditional + unconditional), then training
    assert all(not call[1] for call in model.calls[:-1])
    assert model.calls[-1][1]
    # The scheduler integrates +2 over sigma 1 -> 0; retained frame 1 is generated.
    plan = metadata["plans"][0]
    torch.testing.assert_close(model.calls[-1][0][1:, 0], plan["noise"][plan["order"]][1:] + 2)
    output[~context].sum().backward()
    assert model.parameter.grad is not None


def test_batched_grids_and_single_object_are_supported():
    clean = torch.randn(10, 2, 4)
    scheduler = RectifiedFlowScheduler()
    scheduler.set_timesteps(2)
    result = prepare_matrix_training(clean, [2, 4], [3, 1], torch.ones(10, dtype=torch.long),
                                     scheduler, {"block_size": 2}, 1)
    x, _, t, _, mask, metadata = result
    model = small_model()
    output = matrix_training_forward(model, x, t, torch.randn(10, 3, 6), torch.randn(10, 3, 6), metadata)
    assert output.shape == clean.shape
    output[~mask].square().mean().backward()


def test_invalid_or_changing_motion_labels_fail_clearly():
    scheduler = RectifiedFlowScheduler()
    scheduler.set_timesteps(2)
    with pytest.raises(ValueError, match="stable object motion types"):
        prepare_matrix_training(torch.randn(2, 2, 4), [2], [1], torch.tensor([0, 1]), scheduler, {}, 1)


def test_generated_prefix_with_real_checkpointed_model_and_autocast():
    model = small_model().train()
    model.gradient_checkpointing = True
    _, (x, _, t, _, mask, metadata) = prepared(source="generated")
    local, full = torch.randn(18, 3, 6), torch.randn(18, 3, 6)
    metadata.update(rollout_local=local, rollout_full=full)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(x, t, encoder_hidden_states_temporal=local,
                       encoder_hidden_states_spatial=full,
                       attention_kwargs={"inference_matrix": metadata}).sample
        loss = output[~mask].square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.proj_in.weight.grad).all()


def test_frame_embedding_capacity_fails_with_actionable_message():
    model = small_model()
    model.frame_embedding = torch.nn.Embedding(2, model.inner_dim)
    _, (x, _, t, _, _, metadata) = prepared()
    with pytest.raises(ValueError, match="history \\+ current"):
        matrix_training_forward(model, x, t, torch.randn(18, 3, 6), torch.randn(18, 3, 6), metadata)


def test_new_mode_serializes_and_factorized_forward_stays_compatible(tmp_path):
    model = small_model().eval()
    model.save_pretrained(tmp_path)
    restored = PartFrameCrafterDiTModel.from_pretrained(tmp_path)
    assert restored.mixing_mode == "inference_matrix"
    x, time, condition = torch.randn(2, 2, 4), torch.ones(2), torch.randn(2, 3, 6)
    kwargs = dict(num_frames=torch.tensor([2]), num_parts=torch.tensor([1]))
    with torch.no_grad():
        expected = model(x, time, condition, attention_kwargs={**kwargs, "mixing_mode": "inference_emulation"}).sample
        actual = restored(x, time, condition, attention_kwargs=kwargs).sample
    torch.testing.assert_close(expected, actual)
