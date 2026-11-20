import pytest
import torch

from src.train_com4d import build_frame_major_history_mask


def test_frame_major_history_mask_marks_complete_prefix_frames():
    mask = build_frame_major_history_mask(
        num_parts=torch.tensor([6, 8]),
        num_frames=torch.tensor([3, 4]),
        num_spatial_parts=torch.tensor([2, 2]),
        history_frames=torch.tensor([1, 3]),
    )
    assert mask.tolist() == [
        True, True, False, False, False, False,
        True, True, True, True, True, True, False, False,
    ]


def test_frame_major_history_mask_rejects_inconsistent_grid():
    with pytest.raises(ValueError, match="invalid frame-major grid"):
        build_frame_major_history_mask(
            num_parts=torch.tensor([5]),
            num_frames=torch.tensor([3]),
            num_spatial_parts=torch.tensor([2]),
            history_frames=torch.tensor([1]),
        )


@pytest.mark.parametrize("history_frames", [0, 3])
def test_frame_major_history_mask_requires_history_and_target(history_frames):
    with pytest.raises(ValueError, match="history_frames must be"):
        build_frame_major_history_mask(
            num_parts=torch.tensor([6]),
            num_frames=torch.tensor([3]),
            num_spatial_parts=torch.tensor([2]),
            history_frames=torch.tensor([history_frames]),
        )
