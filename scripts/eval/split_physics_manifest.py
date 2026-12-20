#!/usr/bin/env python3
"""Select explicit sequence ranges from a physics dataset manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True, help="Inclusive final sequence index.")
    parser.add_argument("--digits", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start < 0 or args.end < args.start:
        raise ValueError(f"Invalid inclusive range: {args.start}..{args.end}")
    with args.manifest.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    names = [f"{args.prefix}{index:0{args.digits}d}" for index in range(args.start, args.end + 1)]
    missing = [name for name in names if name not in manifest]
    if missing:
        raise KeyError(f"Missing sequences in {args.manifest}: {', '.join(missing)}")
    selected = {name: manifest[name] for name in names}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(selected, handle, indent=2)
    print(f"Wrote {args.output}: {len(selected)} sequences, "
          f"{sum(len(frames) for frames in selected.values())} frames")


if __name__ == "__main__":
    main()
