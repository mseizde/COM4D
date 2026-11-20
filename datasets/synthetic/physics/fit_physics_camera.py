"""Fit one fixed Blender camera to finite object bounds over a physics sequence."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _rotation(quaternion: list[float]) -> np.ndarray:
    x, y, z, w = quaternion
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def scene_points(metadata: dict[str, Any]) -> np.ndarray:
    """Corners of every finite rendered object at every saved pose."""
    points = []
    rendered = set(metadata.get('render_objects', metadata['objects']))
    for name, spec in metadata['objects'].items():
        if name not in rendered or spec.get('type') == 'plane':
            continue
        size = spec.get('size') or spec.get('collision_size')
        if size is None and spec.get('type') == 'sphere' and spec.get('radius') is not None:
            size = [2 * float(spec['radius'])] * 3
        if size is None:
            continue
        half = np.asarray(size, dtype=float) / 2
        offsets = np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * half
        for frame in metadata['frames']:
            # Dataset metadata stores poses under frame['objects'][name],
            # while eval scenario metadata stores them directly at frame[name].
            state = frame.get('objects', {}).get(name, frame.get(name, {}))
            center = np.asarray(state.get('position', spec.get('position', [0, 0, 0])), dtype=float)
            rotation = _rotation(state.get('quaternion', [0, 0, 0, 1]))
            points.extend(center + offsets @ rotation.T)
    if not points:
        raise ValueError('No finite rendered object bounds')
    return np.asarray(points)


def projected_bounds(points: np.ndarray, target: np.ndarray, distance: float, height: float, azimuth_deg: float, lens_mm: float, margin: float = 0.06) -> tuple[float, bool]:
    az = math.radians(azimuth_deg)
    camera = target + np.array([distance * math.sin(az), -distance * math.cos(az), height])
    forward = target - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    delta = points - camera
    depth = delta @ forward
    if np.min(depth) <= 0.1:
        return float('inf'), False
    # Blender AUTO sensor fit on a square image uses the 36 mm sensor width.
    xy = np.column_stack((delta @ right, delta @ up)) / depth[:, None] * (lens_mm / 36.0)
    extent = float(np.max(np.abs(xy)))
    return extent, bool(extent <= 0.5 - margin)


def fit_camera(metadata: dict[str, Any], azimuth_deg: float, height: float, lens_mm: float, margin: float = 0.06, min_distance: float = 0.0) -> tuple[list[float], float]:
    points = scene_points(metadata)
    target = (points.min(axis=0) + points.max(axis=0)) / 2
    low, high = 0.35, 1.0
    while not projected_bounds(points, target, high, height, azimuth_deg, lens_mm, margin)[1]:
        high *= 1.5
        if high > 40:
            raise ValueError('Could not fit sequence into camera')
    for _ in range(28):
        mid = (low + high) / 2
        if projected_bounds(points, target, mid, height, azimuth_deg, lens_mm, margin)[1]:
            high = mid
        else:
            low = mid
    return target.tolist(), max(high, min_distance)
