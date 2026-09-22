#!/usr/bin/env python3
"""Rewrite a cleaned physics manifest onto a regenerated processed data root.

This keeps the sample/frame selection and cleanup-derived fields from the input
manifest, but replaces paths that point into one processed root with the same
relative paths under another processed root. Use it after re-running physics
preprocessing with a different --num-points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PATH_KEYS = {
    "surface_path",
    "image_path",
    "physics_metadata_path",
}
PATH_LIST_KEYS = {
    "visible_mask_paths",
    "amodal_mask_paths",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Existing cleaned manifest JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Rewritten manifest JSON.")
    parser.add_argument("--old-root", type=Path, required=True, help="Processed root currently referenced by --input.")
    parser.add_argument("--new-root", type=Path, required=True, help="Regenerated processed root to reference.")
    parser.add_argument("--check", action="store_true", help="Fail if any rewritten path does not exist.")
    return parser.parse_args()


def rewrite_path(value: Any, old_root: Path, new_root: Path) -> Any:
    if value is None:
        return None
    path = Path(str(value))
    try:
        rel = path.resolve().relative_to(old_root.resolve())
    except ValueError:
        return value
    return str((new_root / rel).resolve())


def rewrite_frame(frame: dict[str, Any], old_root: Path, new_root: Path) -> dict[str, Any]:
    out = dict(frame)
    for key in PATH_KEYS:
        if key in out:
            out[key] = rewrite_path(out[key], old_root, new_root)
    for key in PATH_LIST_KEYS:
        if key in out and isinstance(out[key], list):
            out[key] = [rewrite_path(item, old_root, new_root) for item in out[key]]
    return out


def iter_paths(manifest: dict[str, list[dict[str, Any]]]):
    for frames in manifest.values():
        for frame in frames:
            for key in PATH_KEYS:
                value = frame.get(key)
                if value is not None:
                    yield Path(str(value)), key
            for key in PATH_LIST_KEYS:
                values = frame.get(key)
                if isinstance(values, list):
                    for value in values:
                        if value is not None:
                            yield Path(str(value)), key


def main() -> None:
    args = parse_args()
    data = json.loads(args.input.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"Expected object manifest: {args.input}")
    rewritten = {
        sample: [rewrite_frame(frame, args.old_root, args.new_root) for frame in frames]
        for sample, frames in data.items()
    }
    if args.check:
        missing = [(str(path), key) for path, key in iter_paths(rewritten) if not path.exists()]
        if missing:
            preview = "\n".join(f"  {key}: {path}" for path, key in missing[:40])
            raise FileNotFoundError(f"Missing {len(missing)} rewritten paths:\n{preview}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rewritten, indent=2) + "\n")
    print(f"Wrote {args.output} with {len(rewritten)} sequences")


if __name__ == "__main__":
    main()
