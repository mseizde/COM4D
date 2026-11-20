import json

import pytest
import torch

from src.models.transformers import PartFrameCrafterDiTModel


def _mixing_model(mode: str) -> PartFrameCrafterDiTModel:
    model = PartFrameCrafterDiTModel(
        num_attention_heads=4,
        width=16,
        in_channels=8,
        num_layers=2,
        cross_attention_dim=12,
        max_num_parts=4,
        max_num_frames=4,
        mixing_mode=mode,
        spatial_global_attn_block_ids=[0],
        temporal_global_attn_block_ids=[1],
    )
    model.set_global_attn_block_ids([0, 1])
    return model


def test_inference_emulation_assigns_exactly_one_axis_per_layer():
    model = _mixing_model("inference_emulation")
    assert [model._mixing_phase_for_layer(i, "inference_emulation") for i in range(2)] == [
        "spatial",
        "temporal",
    ]


@pytest.mark.parametrize("mode", ["spatial_temporal", "temporal_spatial"])
def test_removed_mixing_aliases_are_rejected(mode):
    with pytest.raises(ValueError, match="has been removed"):
        _mixing_model(mode)


def test_overlapping_role_lists_are_rejected():
    with pytest.raises(ValueError, match="exactly one explicit axial role"):
        PartFrameCrafterDiTModel(
            num_attention_heads=4,
            width=16,
            in_channels=8,
            num_layers=2,
            cross_attention_dim=12,
            max_num_parts=4,
            max_num_frames=4,
            spatial_global_attn_block_ids=[0],
            temporal_global_attn_block_ids=[0, 1],
        )


def test_explicit_roles_override_deprecated_aliases_and_serialize():
    model = PartFrameCrafterDiTModel(
        num_attention_heads=4,
        width=16,
        in_channels=8,
        num_layers=2,
        cross_attention_dim=12,
        explicit_axial_roles={"spatial": [0], "temporal": [1]},
    )
    assert model.explicit_axial_roles == {"spatial": [0], "temporal": [1]}
    assert dict(model.config.explicit_axial_roles) == model.explicit_axial_roles


def test_joint_relation_bias_is_registered_and_receives_gradients():
    model = PartFrameCrafterDiTModel(
        num_attention_heads=4,
        width=16,
        in_channels=8,
        num_layers=2,
        cross_attention_dim=12,
        max_num_parts=4,
        max_num_frames=4,
        mixing_mode="joint",
        enable_joint_relation_bias=True,
        explicit_axial_roles={"spatial": [0], "temporal": [1]},
    )
    model.set_global_attn_block_ids([0, 1])
    output = model(
        hidden_states=torch.randn(4, 6, 8),
        timestep=torch.ones(4),
        encoder_hidden_states=torch.randn(4, 5, 12),
        attention_kwargs={"num_frames": 2, "num_parts": 2, "mixing_mode": "joint"},
    )
    output.sample.sum().backward()
    assert "joint_relation_bias" in dict(model.named_parameters())
    assert model.joint_relation_bias.grad is not None


def test_training_inference_state_emulation_overrides_configured_mode():
    model = PartFrameCrafterDiTModel(
        num_attention_heads=4,
        width=16,
        in_channels=8,
        num_layers=2,
        cross_attention_dim=12,
        max_num_parts=4,
        max_num_frames=4,
        mixing_mode="joint",
        enable_training_inference_state_emulation=True,
        explicit_axial_roles={"spatial": [0], "temporal": [1]},
    )
    model.set_global_attn_block_ids([0, 1])
    model.train()
    output = model(
        hidden_states=torch.randn(4, 6, 8, requires_grad=True),
        timestep=torch.ones(4),
        encoder_hidden_states=torch.randn(4, 5, 12),
        attention_kwargs={"num_frames": 2, "num_parts": 2},
    )
    output.sample.square().mean().backward()
    assert output.sample.shape == (4, 6, 8)


def test_inference_emulation_runs_cross_attention_once_per_token_group():
    mode = "inference_emulation"
    model = _mixing_model(mode)
    cross_attention_calls = 0

    def count_cross_attention(_module, _inputs, _output):
        nonlocal cross_attention_calls
        cross_attention_calls += 1

    handles = [block.attn2.register_forward_hook(count_cross_attention) for block in model.blocks]
    output = model(
        hidden_states=torch.randn(4, 6, 8),
        timestep=torch.ones(4),
        encoder_hidden_states=torch.randn(4, 5, 12),
        attention_kwargs={"num_frames": 2, "num_parts": 2, "mixing_mode": mode},
    )
    for handle in handles:
        handle.remove()

    assert output.sample.shape == (4, 6, 8)
    # Two axial groups per layer, across two layers. No group runs a full block twice.
    assert cross_attention_calls == 4


def test_joint_mode_flattens_tensor_frame_part_grids_without_relation_bias():
    model = _mixing_model("joint")
    output = model(
        hidden_states=torch.randn(7, 6, 8),
        timestep=torch.ones(7),
        encoder_hidden_states=torch.randn(7, 5, 12),
        attention_kwargs={
            "num_frames": torch.tensor([2, 3]),
            "num_parts": torch.tensor([2, 1]),
            "mixing_mode": "joint",
        },
    )
    assert output.sample.shape == (7, 6, 8)


def test_joint_mode_remains_distinct_and_runs_flattened_groups():
    model = _mixing_model("joint")
    output = model(
        hidden_states=torch.randn(4, 6, 8),
        timestep=torch.ones(4),
        encoder_hidden_states=torch.randn(4, 5, 12),
        attention_kwargs={"num_frames": 2, "num_parts": 2, "mixing_mode": "joint"},
    )
    assert output.sample.shape == (4, 6, 8)


def test_from_pretrained_role_overrides_replace_legacy_checkpoint_metadata(tmp_path):
    model = PartFrameCrafterDiTModel(
        num_attention_heads=4,
        width=16,
        in_channels=8,
        num_layers=2,
        cross_attention_dim=12,
        max_num_parts=4,
        max_num_frames=4,
        explicit_axial_roles={"spatial": [0], "temporal": [1]},
    )
    model.save_pretrained(tmp_path)

    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config.update({
        "explicit_axial_roles": None,
        "spatial_global_attn_block_ids": [0],
        "temporal_global_attn_block_ids": [0, 1],
    })
    config_path.write_text(json.dumps(config))

    loaded = PartFrameCrafterDiTModel.from_pretrained(
        tmp_path,
        low_cpu_mem_usage=False,
        spatial_global_attn_block_ids=[0],
        temporal_global_attn_block_ids=[1],
        explicit_axial_roles={"spatial": [0], "temporal": [1]},
    )
