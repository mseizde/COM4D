#!/usr/bin/env python3
"""Stage color-varied RGB frames from saved physics render commands.

Keeps simulation, point surfaces, and masks unchanged. Dry-run by default;
--execute renders and writes a complete manifest with updated RGB paths.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from PIL import Image


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--sequence", action="append", help="Limit rerendering to named sequences; repeatable.")
    parser.add_argument("--exclude-prefix", action="append", default=[], help="Skip sequence names with this prefix; repeatable.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent Blender processes; each uses its saved thread limit.")
    parser.add_argument("--diverse-colors", action="store_true", help="Use continuous rigid/static colors instead of the three static palettes.")
    parser.add_argument("--resume", action="store_true", help="Reuse fully rendered sequence directories in stage-root.")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def renderer_command(log: Path, destination: Path, diverse: bool) -> list[str]:
    lines = log.read_text(errors="replace").splitlines()
    commands = [line[2:] for line in lines if line.startswith("+ ") and "render_physics_outputs.py" in line]
    if not commands:
        raise ValueError(f"No Blender render command in {log}")
    command = shlex.split(commands[-1])
    if "--base-dir" not in command:
        raise ValueError(f"No --base-dir in {log}")
    command[command.index("--base-dir") + 1] = str(destination)
    if "--skip-rgb" in command:
        command.remove("--skip-rgb")
    if diverse and "--vary-static-colors" in command:
        command.remove("--vary-static-colors")
    flags = ("--skip-masks", "--skip-transforms", "--skip-canonical-meshes",
             "--diverse-colors" if diverse else "--vary-static-colors")
    for flag in flags:
        if flag not in command:
            command.append(flag)
    return command


def complete(stage: Path, frames: list[dict], diverse: bool) -> bool:
    marker = stage / "rgb_color_mode.txt"
    mode = marker.read_text().strip() if marker.is_file() else "legacy"
    if mode != ("diverse_v2" if diverse else "legacy"):
        return False
    if not (stage / "physics_metadata.json").is_file():
        return False
    expected = [stage / "render_rgb" / Path(frame["image_path"]).name for frame in frames]
    return all(image.is_file() and image.stat().st_size > 0 for image in expected)


def render_sequence(args: argparse.Namespace, name: str, frames: list[dict]) -> tuple[str, list[dict], str]:
    source = args.raw_root / name
    stage = args.stage_root / name
    status = "reused" if args.resume and complete(stage, frames, args.diverse_colors) else "rendered"
    if status == "rendered":
        command = renderer_command(source / "pipeline.log", stage, args.diverse_colors)
        stage.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "physics_metadata.json", stage / "physics_metadata.json")
        with (stage / "rgb_color_rerender.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        (stage / "rgb_color_mode.txt").write_text("diverse_v2" if args.diverse_colors else "legacy")
    updated = copy.deepcopy(frames)
    for frame in updated:
        image = stage / "render_rgb" / Path(frame["image_path"]).name
        if not image.is_file():
            raise FileNotFoundError(image)
        with Image.open(image) as im:
            im.verify()
        frame["image_path"] = str(image.resolve())
        frame["physics_metadata_path"] = str((stage / "physics_metadata.json").resolve())
    return name, updated, status


def main() -> None:
    args = arguments()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    original = json.loads(args.manifest.read_text())
    wanted = set(args.sequence or original.keys())
    missing = wanted - original.keys()
    wanted = {name for name in wanted if not any(name.startswith(prefix) for prefix in args.exclude_prefix)}
    if missing:
        raise ValueError(f"Unknown sequences: {sorted(missing)}")
    print(f"Selected {len(wanted)} sequences; execute={args.execute}; workers={args.workers}", flush=True)
    if not args.execute:
        for name in sorted(wanted):
            stage = args.stage_root / name
            status = "reused" if args.resume and complete(stage, original[name], args.diverse_colors) else "render"
            print(f"{name}: {status}", flush=True)
        return

    output = copy.deepcopy(original)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(render_sequence, args, name, original[name]): name
            for name in sorted(wanted)
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                _, updated, status = future.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f"{name} failed; see {args.stage_root / name / 'rgb_color_rerender.log'}") from exc
            output[name] = updated
            print(f"{status}: {name} ({len(updated)} frames)", flush=True)

    destination = args.stage_root / f"{args.manifest.stem}_static_colors.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(output, indent=2))
    temporary.replace(destination)
    print(f"Wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
