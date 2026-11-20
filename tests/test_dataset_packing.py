from collections import Counter
import random

import pytest
import torch

from src.datasets import MultiEpochsDataLoader
from src.datasets.animated_frame import BatchedObjaversePartDataset as TemporalDataset
from src.datasets.objaverse_part import (
    BatchedObjaversePartDataset as SpatialDataset,
    BatchedObjaversePartDatasetOriginal as SingleDataset,
)
from src.datasets.packing import pack_configs


def configs(sizes):
    return [{"num_parts": size, "sample_id": i + 1} for i, size in enumerate(sizes)]


def groups(packed, budget):
    return [[x for x in packed[i:i + budget] if x] for i in range(0, len(packed), budget)]


def test_partial_visibility_retains_every_clip_within_memory_budget():
    samples = configs([16] * 75 + [24] * 25)
    random.Random(123).shuffle(samples)
    packed, stats = pack_configs(samples, 24)
    batches = groups(packed, 24)
    assert Counter(x["sample_id"] for b in batches for x in b) == Counter(x["sample_id"] for x in samples)
    assert Counter(sum(x["num_parts"] for x in b) for b in batches) == {16: 75, 24: 25}
    assert stats == dict(samples=100, batches=100, banks=1800, min_banks=16,
                         max_banks=24, mean_banks=18.0, partial_batches=75)


def test_humoto_remainders_and_single_object_tail_are_not_dropped():
    for sizes in ([12] * 9 + [16] * 7 + [20] * 11 + [24] * 4, [1] * 25):
        packed, stats = pack_configs(configs(sizes), 24)
        batches = groups(packed, 24)
        assert stats["samples"] == len(sizes)
        assert stats["banks"] == sum(sizes)
        assert all(0 < sum(x["num_parts"] for x in b) <= 24 for b in batches)
        assert sorted(x["sample_id"] for b in batches for x in b) == list(range(1, len(sizes) + 1))


@pytest.mark.parametrize("seed", range(5))
def test_mixed_part_counts_are_preserved_once(seed):
    sizes = [random.Random(seed + i).randint(1, 24) for i in range(150)]
    packed, stats = pack_configs(configs(sizes), 24)
    assert stats["banks"] == sum(sizes)
    batches = groups(packed, 24)
    assert all(0 < sum(x["num_parts"] for x in b) <= 24 for b in batches)
    assert sorted(x["sample_id"] for b in batches for x in b) == list(range(1, 151))


def test_empty_and_invalid_configs():
    packed, stats = pack_configs([], 24)
    assert packed == [] and stats["mean_banks"] == 0
    for size in (0, -1, 25):
        with pytest.raises(ValueError, match="geometry banks"):
            pack_configs(configs([size]), 24)


def sample(config):
    size, identity = config["num_parts"], config["sample_id"]
    return {
        "images": torch.full((size, 2, 2, 3), identity, dtype=torch.uint8),
        "images_full": torch.full((size, 2, 2, 3), identity, dtype=torch.uint8),
        "part_surfaces": torch.full((size, 4, 6), float(identity)),
        "num_frames": torch.tensor([4]),
        "num_spatial_parts": torch.tensor([size // 4]),
        "motion_type_ids": torch.full((size,), 1),
    }


@pytest.mark.parametrize("dataset_type", [SpatialDataset, TemporalDataset, SingleDataset])
def test_real_collators_and_repeating_loader_keep_underfilled_batches(dataset_type):
    dataset = dataset_type.__new__(dataset_type)
    dataset.batch_size = 24
    dataset.configs = {}
    dataset.data_configs = dataset._get_batched_configs(configs([16, 20, 24, 12, 12]), 24)
    dataset._get_data_by_config = sample
    dataset._getitem_with_retry = lambda i: sample(dataset.data_configs[i])
    loader = MultiEpochsDataLoader(dataset, batch_size=24, drop_last=True,
                                  num_workers=0, collate_fn=dataset.collate_fn)
    assert len(loader) == 4
    for _ in range(2):
        seen, sizes = [], []
        for batch in loader:
            counts = batch["num_parts"].tolist()
            total = sum(counts)
            sizes.append(total)
            assert batch["images"].shape[0] == batch["part_surfaces"].shape[0] == total
            offset = 0
            for count in counts:
                seen.append(int(batch["images"][offset, 0, 0, 0]))
                offset += count
            if dataset_type is TemporalDataset:
                assert torch.equal(batch["num_frames"] * batch["num_spatial_parts"], batch["num_parts"])
                assert batch["images_full"].shape == batch["images"].shape
                assert batch["motion_type_ids"].shape[0] == total
        assert sorted(seen) == [1, 2, 3, 4, 5]
        assert sorted(sizes) == [16, 20, 24, 24]


def test_accumulation_crosses_loader_boundaries_and_keeps_microbatch_mean():
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin

    accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=GradientAccumulationPlugin(
        num_steps=4, sync_with_dataloader=False,
    ))
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    # Two differently sized microbatches per traversal; updates must still wait
    # for four, and keep equal source/microbatch weighting rather than size weighting.
    loader = torch.utils.data.DataLoader([torch.ones(16, 1), torch.full((24, 1), 2.0)], batch_size=None)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    syncs = []
    for _ in range(2):
        for x in loader:
            with accelerator.accumulate(model):
                accelerator.backward(model(x).square().mean())
                syncs.append(accelerator.sync_gradients)
                optimizer.step()
                optimizer.zero_grad()
    assert syncs == [False, False, False, True]
    assert model.weight.item() == pytest.approx(0.5)
