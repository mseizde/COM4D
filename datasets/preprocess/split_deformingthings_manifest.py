#!/usr/bin/env python3
"""Split a DeformingThings frame manifest into humanoid and animal manifests."""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--humanoids-output", type=Path, required=True)
    parser.add_argument("--animals-output", type=Path, required=True)
    parser.add_argument(
        "--training-only",
        action="store_true",
        help="Keep only the initial global training split before dividing by category.",
    )
    parser.add_argument(
        "--training-ratio",
        type=float,
        default=0.9,
        help="Match dataset.training_ratio when using --training-only (default: 0.9).",
    )
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def classify_sequence(name: str, frames: list[dict]) -> str:
    paths = [
        str(frame.get(field, "")).replace("\\", "/")
        for frame in frames
        for field in ("surface_path", "image_path")
    ]
    has_humanoid = any("/humanoids_" in path or "/humanoids/" in path for path in paths)
    has_animal = any("/animals_" in path or "/animals/" in path for path in paths)
    if has_humanoid == has_animal:
        raise ValueError(
            f"Could not uniquely classify sequence {name!r}; "
            "expected its paths to contain either humanoids or animals."
        )
    return "humanoids" if has_humanoid else "animals"


def main() -> None:
    args = parse_args()
    with args.input.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    if not isinstance(source, dict):
        raise ValueError("Expected a dict mapping sequence names to frame lists.")

    outputs = {"humanoids": {}, "animals": {}}
    metadata = {}
    sequences = [(name, frames) for name, frames in source.items() if isinstance(frames, list) and frames]
    selected_names = None
    if args.training_only:
        if not 0.0 <= args.training_ratio <= 1.0:
            raise ValueError("--training-ratio must be in [0, 1].")
        # Match ObjaversePartDataset's ordered split over nonempty sequences;
        # split before category separation so no global validation IDs leak.
        selected_names = {name for name, _ in sequences[:int(len(sequences) * args.training_ratio)]}
    for name, frames in source.items():
        if not isinstance(frames, list):
            metadata[name] = frames
            continue
        if not frames:
            continue
        if selected_names is not None and name not in selected_names:
            continue
        outputs[classify_sequence(name, frames)][name] = frames

    indent = 2 if args.pretty else None
    for subset, output_path in (
        ("humanoids", args.humanoids_output),
        ("animals", args.animals_output),
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**metadata, **outputs[subset]}
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent)
            handle.write("\n")
        frame_count = sum(len(frames) for frames in outputs[subset].values())
        suffix = " (global training split only)" if args.training_only else ""
        print(f"{subset}: {len(outputs[subset])} sequences, {frame_count} frames{suffix} -> {output_path}")


if __name__ == "__main__":
    main()
