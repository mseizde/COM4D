import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from src.utils.gradient_interference import probe_loss_gradients


@pytest.mark.parametrize("loss_scale", [1.0, 128.0])
def test_weighted_components_and_sum_match_analytic_gradients(loss_scale):
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    # base=[1,0], direct=[.002,0], relational=[-.01,.02]
    result = probe_loss_gradients(
        p[0], {"direct": .002 * p[0], "relational": .01 * (-p[0] + 2*p[1])},
        [p], loss_scale=loss_scale,
    )
    assert result["direct/cosine"] == pytest.approx(1)
    assert result["direct/norm_ratio"] == pytest.approx(.002)
    assert result["relational/cosine"] == pytest.approx(-1 / math.sqrt(5))
    assert result["direct_vs_relational/cosine"] == pytest.approx(-1 / math.sqrt(5))
    assert result["representation/norm_ratio"] == pytest.approx(math.hypot(-.008, .02))
    assert result["representation/cosine"] == pytest.approx(-.008 / math.hypot(-.008, .02))
    assert p.grad is None


def test_probe_preserves_accumulated_gradients_and_checkpointed_update():
    def update(with_probe):
        torch.manual_seed(123)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 2))
        projector = torch.nn.Linear(2, 2)
        parameters = list(model.parameters())
        optimizer = torch.optim.AdamW([*parameters, *projector.parameters()], lr=.01)
        # Simulate previously accumulated gradients.
        model(torch.ones(2, 3)).sum().backward()
        before = [p.grad.clone() for p in parameters]
        features = checkpoint(model, torch.ones(2, 3), use_reentrant=False)
        base = features.square().mean()
        direct = .002 * projector(features).square().mean()
        relational = .01 * (features[0] - features[1]).square().mean()
        if with_probe:
            rng = torch.random.get_rng_state().clone()
            probe_loss_gradients(base, {"direct": direct, "relational": relational}, parameters)
            assert torch.equal(rng, torch.random.get_rng_state())
            for p, expected in zip(parameters, before):
                torch.testing.assert_close(p.grad, expected, rtol=0, atol=0)
            assert all(p.grad is None for p in projector.parameters())
        ((base + direct + relational) / 4).backward()
        optimizer.step()
        return [p.detach().clone() for p in [*parameters, *projector.parameters()]]

    for actual, expected in zip(update(True), update(False)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_zero_unused_nonfinite_and_cancelling_gradients_are_undefined():
    p = torch.nn.Parameter(torch.ones(2))
    unrelated = torch.nn.Parameter(torch.ones(2))
    result = probe_loss_gradients(p.sum(), {
        "zero": p.sum() * 0,
        "unused": unrelated.sum(),
        "constant": torch.tensor(0.),
        "nonfinite": p.sum() * float("nan"),
        "direct": p.sum(),
        "relational": -p.sum(),
    }, [p])
    for name in ("zero", "unused", "constant", "nonfinite", "representation"):
        assert result[f"{name}/cosine_valid"] == 0
        assert math.isnan(result[f"{name}/cosine"])
    assert result["unused/shared_scalars"] == 0
    assert result["representation/norm_ratio"] == 0


def test_canonical_and_direct_only_probes():
    p = torch.nn.Parameter(torch.ones(2))
    result = probe_loss_gradients(p.sum(), {"canonical": -2*p.sum()}, [p])
    assert result["canonical/cosine"] == pytest.approx(-1)
    assert result["canonical/norm_ratio"] == 2
    assert "representation/cosine" not in result
    result = probe_loss_gradients(p.sum(), {"direct": .002*p.sum()}, [p])
    assert result["representation/norm_ratio"] == pytest.approx(.002)
    assert "direct_vs_relational/cosine" not in result


def test_no_probe_parameters_rejected():
    with pytest.raises(ValueError, match="at least one"):
        probe_loss_gradients(torch.tensor(0.), {}, [])


def test_real_transformer_alignment_components_and_backward():
    from src.models.transformers import PartFrameCrafterDiTModel
    from src.train_com4d import RepresentationAlignmentProjector, _compute_representation_alignment_loss

    torch.manual_seed(12)
    model = PartFrameCrafterDiTModel(
        num_attention_heads=2, width=8, in_channels=4, num_layers=3,
        cross_attention_dim=6, max_num_parts=4, max_num_frames=4,
        mixing_mode="inference_emulation",
        explicit_axial_roles={"spatial": [0, 2], "temporal": [1]},
    ).train()
    model.enable_gradient_checkpointing()
    projector = RepresentationAlignmentProjector([1, 2], model.inner_dim, 4, 8)
    output = model(
        hidden_states=torch.randn(4, 3, 4), timestep=torch.tensor([0., .3, 0., .6]),
        encoder_hidden_states=torch.randn(4, 3, 6),
        attention_kwargs={"num_frames": 2, "num_parts": 2},
        return_representation_features=True, representation_feature_block_ids=[1, 2],
    )
    target = torch.randn(4, 3, 4)
    kwargs = dict(
        projected_features=projector(output.representation_features), target_latents=target,
        num_parts=torch.tensor([4]), num_frames=torch.tensor([2]),
        num_spatial_parts=torch.tensor([2]), sigmas=torch.tensor([0., .3, 0., .6]),
        direct_weight=.002, relational_weight=.01, sigma_power=1.,
        max_sigma=None, fallback_consecutive=False,
    )
    alignment, terms = _compute_representation_alignment_loss(**kwargs, return_loss_components=True)
    ordinary, ordinary_terms = _compute_representation_alignment_loss(**kwargs)
    torch.testing.assert_close(alignment, ordinary, rtol=0, atol=0)
    assert "weighted_direct" not in ordinary_terms
    assert terms["pairs"].item() > 0
    torch.testing.assert_close(alignment, terms["weighted_direct"] + terms["weighted_relational"])
    # Target-only DF loss; clean history still participates in alignment.
    base = (output.sample[[1, 3]] - target[[1, 3]]).square().mean()
    named = dict(model.named_parameters())
    params = [named[f"blocks.{i}.norm1.weight"] for i in (0, 1, 2)]
    expected = torch.autograd.grad(base + alignment, params, retain_graph=True)
    result = probe_loss_gradients(base, {
        "direct": terms["weighted_direct"], "relational": terms["weighted_relational"],
    }, params)
    assert result["representation/shared_scalars"] == sum(p.numel() for p in params)
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in projector.parameters())
    (base + alignment).backward()
    for p, grad in zip(params, expected):
        torch.testing.assert_close(p.grad, grad)
    assert any(p.grad is not None for p in projector.parameters())
