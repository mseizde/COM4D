import pytest

from src.pipelines.pipeline_partcrafter import resolve_mix_cutoff_steps


@pytest.mark.parametrize(
    ("cutoff", "total", "expected"),
    [(0.0, 50, 0), (0.5, 50, 25), (1.0, 50, 50), (0.01, 50, 1)],
)
def test_normalized_mix_cutoff(cutoff, total, expected):
    assert resolve_mix_cutoff_steps(cutoff, total) == expected


def test_integer_cutoff_retains_legacy_semantics():
    assert resolve_mix_cutoff_steps(10, 50) == 10
    assert resolve_mix_cutoff_steps(10, 50, legacy_inclusive=True) == 11


@pytest.mark.parametrize("cutoff", [-0.1, 1.1, 10.0])
def test_invalid_fraction_is_rejected(cutoff):
    with pytest.raises(ValueError, match="normalized mix cutoff"):
        resolve_mix_cutoff_steps(cutoff, 50)
