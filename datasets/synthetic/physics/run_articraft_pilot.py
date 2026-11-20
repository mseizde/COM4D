#!/usr/bin/env python3
"""Prepare and optionally render a repeatable Articraft training pilot.

Reads only the archive names in a shortlist. Extracted assets and generated
sequences live under --work-root; the downloaded archive repository is read only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from generate_articraft_metadata import TRAJECTORY_TYPES, build


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ARCHIVES = Path("/mnt/mocap_b/work/com4d/datasets/raw/Articraft-10K")
DEFAULT_WORK = Path("/data/mseizde/com4d/COM4D/outputs/articraft_pilot")


def extract_asset(archive: Path, destination: Path) -> Path:
    """Extract regular files within the archive's single top-level directory."""
    urdf = destination / "model.urdf"
    marker = destination / ".extraction_complete"
    if urdf.is_file() and marker.is_file():
        return urdf
    destination.mkdir(parents=True, exist_ok=True)
    total = 0
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not name.parts or name.parts[0] != destination.name:
                raise ValueError(f"Unsafe archive member: {member.name}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive member: {member.name}")
            total += member.size
            if total > 200_000_000:
                raise ValueError(f"Archive expands beyond 200 MB: {archive.name}")
            target = destination.parent.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as incoming, target.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
    if not urdf.is_file():
        raise FileNotFoundError(f"No model.urdf in {archive.name}")
    marker.touch()
    return urdf


def render_complete(sequence: Path, metadata: dict) -> bool:
    frames = len(metadata["frames"])
    names = list(metadata["objects"])
    return all((sequence / "render_rgb" / f"frame_{i:04d}.png").is_file() for i in range(frames)) and all(
        (sequence / "masks" / name / f"frame_{i:04d}.png").is_file()
        for name in names for i in range(frames)
    ) and all(
        (sequence / "masks_amodal" / name / f"frame_{i:04d}.png").is_file()
        for name in names for i in range(frames)
    )


def camera_args(metadata: dict) -> list[str]:
    """Frame the posed geometry over the whole trajectory from a fixed camera."""
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    corners = []
    for name, spec in metadata["objects"].items():
        mesh = trimesh.load(spec["mesh_path"], force="mesh")
        bounds = mesh.bounds
        local = np.array([[x, y, z] for x in (bounds[0, 0], bounds[1, 0])
                          for y in (bounds[0, 1], bounds[1, 1])
                          for z in (bounds[0, 2], bounds[1, 2])])
        for frame in metadata["frames"]:
            state = frame["objects"][name]
            rotated = Rotation.from_quat(state["quaternion"]).apply(local)
            corners.append(rotated + np.asarray(state["position"]))
    points = np.concatenate(corners)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite posed geometry")
    low, high = points.min(axis=0), points.max(axis=0)
    span = high - low
    if max(span) > 20 or max(span) < 0.02:
        raise ValueError(f"Implausible asset span in metres: {span.tolist()}")
    center = (low + high) / 2
    radius = float(np.linalg.norm(span) / 2)
    distance = max(1.0, 3.5 * radius)
    # argparse does not recognize every negative scientific-notation spelling as
    # a numeric value (for example, ``-6.8e-05`` can look like another option).
    # Fixed-point CLI values avoid that ambiguity without losing useful precision.
    cli_float = lambda value: format(float(value), ".17f")
    return ["--camera-target", *(cli_float(value) for value in center),
            "--camera-distance", cli_float(distance),
            "--camera-height", cli_float(0.3 * distance), "--random-view"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-root", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--shortlist", type=Path)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--stage", choices=("prepare", "render", "preprocess", "all"), default="prepare")
    parser.add_argument("--force", action="store_true", help="Regenerate metadata, renders, and processed files")
    parser.add_argument("--limit", type=int, help="Use the first N shortlist entries for a smoke test")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--joint", help="Drive this named joint instead of the first movable joint")
    parser.add_argument("--trajectory-type", choices=(*TRAJECTORY_TYPES, "mixed"), default="single_sweep")
    parser.add_argument("--trajectory-seed", type=int, default=0)
    parser.add_argument("--max-active-joints", type=int, default=4)
    parser.add_argument("--joint-range-margin", type=float, default=0.05)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--blender-bin", default="blender")
    parser.add_argument("--camera-azimuth", type=float, help="Fixed camera azimuth in degrees")
    parser.add_argument(
        "--camera-azimuth-map",
        type=Path,
        help="JSON object mapping asset names or archive names to fixed azimuths in degrees",
    )
    parser.add_argument("--view-seed", type=int, default=0, help="Base seed for per-asset camera azimuth")
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--preprocess-workers", type=int, default=1)
    args = parser.parse_args()
    archives = args.archives_root.expanduser().resolve()
    shortlist = (args.shortlist or archives / "pilot_files.txt").expanduser().resolve()
    work = args.work_root.expanduser().resolve()
    if args.frames < 2 or args.resolution < 32 or args.samples < 1 or (args.limit is not None and args.limit < 1):
        parser.error("frames must be >=2, resolution >=32, samples >=1, and limit >=1")
    chosen = [line.strip() for line in shortlist.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if args.limit is not None:
        chosen = chosen[:args.limit]
    if not chosen or len(chosen) != len(set(chosen)):
        parser.error("shortlist must contain unique archive names")
    camera_azimuths = {}
    if args.camera_azimuth_map is not None:
        camera_azimuths = json.loads(args.camera_azimuth_map.expanduser().read_text())
        if not isinstance(camera_azimuths, dict):
            parser.error("--camera-azimuth-map must contain a JSON object")
        try:
            camera_azimuths = {str(key): float(value) for key, value in camera_azimuths.items()}
        except (TypeError, ValueError):
            parser.error("--camera-azimuth-map values must be numeric degrees")
    work.mkdir(parents=True, exist_ok=True)
    processed_root = (args.processed_root or work / "processed").expanduser().resolve()
    json_output = (args.json_output or work / "articraft.json").expanduser().resolve()
    report = {"archives_root": str(archives), "shortlist": str(shortlist), "stage": args.stage,
              "frames": args.frames, "assets": {}}
    for number, filename in enumerate(chosen, 1):
        name = filename.removesuffix(".tar.gz")
        row = report["assets"][name] = {"archive": filename}
        try:
            if Path(filename).name != filename or not filename.endswith(".tar.gz"):
                raise ValueError(f"Invalid shortlist entry: {filename}")
            archive = archives / filename
            if not archive.is_file():
                raise FileNotFoundError(archive)
            sequence = work / "raw" / name
            metadata_file = sequence / "physics_metadata.json"
            if args.stage in ("prepare", "all"):
                urdf = extract_asset(archive, work / "extracted" / name)
                if args.force or not metadata_file.is_file():
                    trajectory_type = (
                        TRAJECTORY_TYPES[(number - 1) % len(TRAJECTORY_TYPES)]
                        if args.trajectory_type == "mixed" else args.trajectory_type
                    )
                    build(urdf, sequence, args.frames, args.joint, trajectory_type,
                          args.trajectory_seed + number, args.max_active_joints,
                          args.joint_range_margin)
                row["prepared"] = True
            if args.stage in ("render", "all"):
                metadata = json.loads(metadata_file.read_text())
                if len(metadata["frames"]) != args.frames:
                    raise ValueError(f"Existing metadata has {len(metadata['frames'])} frames, expected {args.frames}")
                if args.joint and metadata.get("driven_joint") != args.joint:
                    raise ValueError(f"Existing metadata drives {metadata.get('driven_joint')}, expected {args.joint}")
                asset_azimuth = camera_azimuths.get(name, camera_azimuths.get(filename, args.camera_azimuth))
                row["camera_azimuth"] = asset_azimuth
                if args.force or not render_complete(sequence, metadata):
                    command = [args.blender_bin, "--background", "--python", str(SCRIPT_DIR / "render_physics_outputs.py"),
                               "--", "--base-dir", str(sequence), "--device", args.device,
                               "--resolution", str(args.resolution), "--samples", str(args.samples),
                               "--write-amodal-masks",
                               "--view-seed", str(args.view_seed + number), *camera_args(metadata)]
                    if asset_azimuth is not None:
                        command.extend(("--camera-azimuth", str(asset_azimuth)))
                    log = work / "logs" / f"{name}.log"
                    log.parent.mkdir(exist_ok=True)
                    with log.open("w") as output:
                        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=False)
                    row["render_log"] = str(log)
                    if result.returncode or not render_complete(sequence, metadata):
                        raise RuntimeError(f"Blender exited {result.returncode}; see {log}")
                row["rendered"] = True
            if args.stage == "preprocess":
                metadata = json.loads(metadata_file.read_text())
                if not render_complete(sequence, metadata):
                    raise FileNotFoundError(f"Incomplete RGB/masks: {sequence}")
                row["rendered"] = True
            print(f"[{number}/{len(chosen)}] OK {name}", flush=True)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            print(f"[{number}/{len(chosen)}] FAIL {name}: {row['error']}", file=sys.stderr, flush=True)
        (work / "pilot_report.json").write_text(json.dumps(report, indent=2))
    passed = sum("error" not in row for row in report["assets"].values())
    if args.stage in ("preprocess", "all") and passed:
        ready = [name for name, row in report["assets"].items() if row.get("rendered") and "error" not in row]
        command = [sys.executable, str(SCRIPT_DIR / "preprocess_physics_outputs.py"),
                   "--input-root", str(work / "raw"), "--output-root", str(processed_root),
                   "--json-output", str(json_output), "--include-parts", "--require-masks",
                   "--num-points", str(args.num_points), "--workers", str(args.preprocess_workers)]
        if args.force:
            command.append("--overwrite")
        for name in ready:
            command.extend(("--sequence", name))
        result = subprocess.run(command, check=False)
        report["preprocess"] = {"sequence_count": len(ready), "json_output": str(json_output),
                                "processed_root": str(processed_root), "returncode": result.returncode}
        (work / "pilot_report.json").write_text(json.dumps(report, indent=2))
        if result.returncode:
            sys.exit(result.returncode)
    print(f"{passed}/{len(chosen)} assets passed {args.stage}; report: {work / 'pilot_report.json'}")
    if passed != len(chosen):
        sys.exit(1)


if __name__ == "__main__":
    main()
