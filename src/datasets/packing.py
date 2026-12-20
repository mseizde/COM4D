"""Pack whole samples within a geometry-bank budget without dropping remainders."""

from collections import deque


def pack_configs(data_configs, batch_size):
    """Return padded loader entries and statistics for batches of at most the budget.

    Best-fit packing preserves each eligible sample exactly once. Empty dictionaries
    pad *loader entries*, not model inputs: collators remove them. Every group still
    has ``batch_size`` entries, so existing DataLoaders (including drop_last=True)
    keep partial geometry batches intact. Callers must not shuffle individual entries.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches, sizes = [], []
    available = [deque() for _ in range(batch_size + 1)]
    sample_count = 0
    for config in data_configs:
        size = int(config["num_parts"])
        if not 1 <= size <= batch_size:
            raise ValueError(f"Sample has {size} geometry banks; budget is {batch_size}")
        # Prefer the tightest available fit. Work per sample is bounded by the
        # small budget rather than repeatedly scanning the entire manifest.
        remaining = next((r for r in range(size, batch_size + 1) if available[r]), None)
        if remaining is None:
            index = len(batches)
            batches.append([])
            sizes.append(0)
            remaining = batch_size
        else:
            index = available[remaining].popleft()
        batches[index].append(config)
        sizes[index] += size
        sample_count += 1
        if remaining > size:
            available[remaining - size].append(index)

    packed = []
    for batch in batches:
        packed.extend(batch)
        packed.extend({} for _ in range(batch_size - len(batch)))
    stats = {
        "samples": sample_count,
        "batches": len(batches),
        "banks": sum(sizes),
        "min_banks": min(sizes, default=0),
        "max_banks": max(sizes, default=0),
        "mean_banks": sum(sizes) / len(sizes) if sizes else 0.0,
        "partial_batches": sum(size < batch_size for size in sizes),
    }
    return packed, stats
