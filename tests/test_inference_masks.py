from PIL import Image
import pytest

from src.utils.inference import _gather_all_masks


def write_masks(root, ids, frames=(0, 1)):
    for object_id in ids:
        for frame in frames:
            Image.new("L", (4, 4), object_id + frame * 20).save(
                root / f"{frame:06d}_object_{object_id:03d}.png"
            )


@pytest.mark.parametrize("ids", [(0, 1), (1, 2), (1, 2, 3, 4), (2, 10)])
def test_loads_all_requested_objects_in_numeric_order(tmp_path, ids):
    write_masks(tmp_path, reversed(ids))
    masks = _gather_all_masks(tmp_path, len(ids))
    assert [[image.getpixel((0, 0)) for image in frames] for frames in masks] == [
        [object_id, object_id + 20] for object_id in ids
    ]


def test_respects_requested_count(tmp_path):
    write_masks(tmp_path, (0, 1, 2))
    assert len(_gather_all_masks(tmp_path, 2)) == 2
    assert _gather_all_masks(tmp_path, 0) == []


def test_partial_object_set_fails_instead_of_repeating_conditioning(tmp_path):
    write_masks(tmp_path, (1,))
    with pytest.raises(ValueError, match="Requested 2 objects"):
        _gather_all_masks(tmp_path, 2)


def test_misaligned_mask_frames_fail(tmp_path):
    write_masks(tmp_path, (1,), frames=(0, 1))
    write_masks(tmp_path, (2,), frames=(0, 2))
    with pytest.raises(ValueError, match="Mask frames do not match"):
        _gather_all_masks(tmp_path, 2)


def test_empty_optional_mask_directory_preserves_fallback(tmp_path):
    assert _gather_all_masks(tmp_path, 4) == []
