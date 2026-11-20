from src.utils.typing_utils import *

import json
import math
import os
import random

import accelerate
import torch
from torchvision import transforms
from torchvision.transforms import functional as TVF
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.utils.data_utils import load_surface, load_surfaces
from src.datasets.local_cache import prefetch_data_configs, resolve_path
from src.datasets.packing import pack_configs
from src.utils.pose_symmetry import pose_symmetry_id

# --- Robust image loader for WebP/alpha ---
def _load_rgb_image(image_path: str, size: tuple[int, int]) -> torch.Tensor:
    """
    Open an image (incl. WebP with alpha), composite on white, resize, and return
    a uint8 tensor shaped [H, W, 3]. Handles animated WebP by taking frame 0.
    """
    im = Image.open(image_path)  # do NOT pass custom mode
    # If animated (e.g., WebP), use first frame
    if getattr(im, "is_animated", False):
        try:
            im.seek(0)
        except Exception:
            pass
    # Ensure it is fully loaded before further ops (avoids lazy-loading issues)
    im.load()

    # Handle transparency correctly: composite onto white before dropping alpha
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
    else:
        im = im.convert("RGB")

    # Resize with a stable resampler
    im = im.resize(size, Image.Resampling.BILINEAR)

    # Convert to tensor HWC uint8
    arr = np.asarray(im, dtype=np.uint8)
    return torch.from_numpy(arr)


def _load_rgb_pil(image_path: str) -> Image.Image:
    im = Image.open(image_path)
    if getattr(im, "is_animated", False):
        try:
            im.seek(0)
        except Exception:
            pass
    im.load()
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
    else:
        im = im.convert("RGB")
    return im


def _vector_norm(values) -> float:
    if not isinstance(values, (list, tuple)):
        return 0.0
    try:
        return float(np.linalg.norm(np.asarray(values, dtype=np.float32)))
    except Exception:
        return 0.0


def _is_static_manifest_part(
    frame: dict,
    part_idx: int,
    *,
    velocity_epsilon: float,
    name_prefixes: tuple[str, ...],
) -> bool:
    names = frame.get("object_names")
    if isinstance(names, (list, tuple)) and part_idx < len(names):
        name = str(names[part_idx])
        if name_prefixes and name.startswith(name_prefixes):
            return True

    linear_velocities = frame.get("object_linear_velocity")
    angular_velocities = frame.get("object_angular_velocity")
    if (
        isinstance(linear_velocities, (list, tuple))
        and isinstance(angular_velocities, (list, tuple))
        and part_idx < len(linear_velocities)
        and part_idx < len(angular_velocities)
    ):
        return (
            _vector_norm(linear_velocities[part_idx]) <= velocity_epsilon
            and _vector_norm(angular_velocities[part_idx]) <= velocity_epsilon
        )
    return False


def _masked_image_tensor(
    image: Image.Image,
    mask_path: str,
    size: tuple[int, int],
    *,
    background: tuple[int, int, int] = (255, 255, 255),
) -> torch.Tensor:
    mask = Image.open(resolve_path(mask_path)).convert("L")
    image = image.resize(size, Image.Resampling.BILINEAR)
    mask = mask.resize(size, Image.Resampling.NEAREST)
    bg = Image.new("RGB", image.size, background)
    hard_mask = mask.point(lambda value: 255 if value > 127 else 0)
    masked = Image.composite(image, bg, hard_mask)
    return torch.from_numpy(np.asarray(masked, dtype=np.uint8).copy())

def _extract_single_surface_array(surface_data: dict, num_points: int) -> torch.Tensor:
    """Return a single [P,6] surface tensor from a loaded npy dict.

    Supports three shapes:
    - Top-level dict with keys 'surface_points' & 'surface_normals'
    - Dict with key 'object' containing the above
    - Dict with key 'parts' (expects length 1); takes the first part
    """
    if surface_data is None:
        raise ValueError("surface_data is None")
    if 'surface_points' in surface_data and 'surface_normals' in surface_data:
        return load_surface(surface_data, num_pc=num_points)
    if 'object' in surface_data:
        return load_surface(surface_data['object'], num_pc=num_points)
    if 'parts' in surface_data:
        parts = surface_data['parts']
        if isinstance(parts, list) and len(parts) > 0:
            return load_surface(parts[0], num_pc=num_points)
    raise KeyError("Unrecognized surface data format: expected 'surface_points'+'surface_normals', or 'object', or non-empty 'parts'.")


def _extract_part_surface_arrays(surface_data: dict, num_points: int, max_parts: Optional[int] = None) -> torch.Tensor:
    """Return [num_parts, P, 6] surface tensors, preserving explicit parts when present."""
    if surface_data is None:
        raise ValueError("surface_data is None")
    if 'parts' in surface_data and isinstance(surface_data['parts'], list) and len(surface_data['parts']) > 0:
        parts = surface_data['parts'][:max_parts] if max_parts is not None else surface_data['parts']
        return load_surfaces(parts, num_pc=num_points)
    return _extract_single_surface_array(surface_data, num_points).unsqueeze(0)


def _collapse_surface_to_object(surface_data: dict) -> dict:
    """Expose a decomposed asset's whole-object surface as one spatial part."""
    if not isinstance(surface_data, dict) or "object" not in surface_data:
        raise ValueError(
            "Single-object canonical data requires a top-level 'object' surface"
        )
    return {**surface_data, "parts": [surface_data["object"]]}


def _count_surface_parts(surface_path: str) -> int:
    surface_data = np.load(resolve_path(surface_path), allow_pickle=True).item()
    parts = surface_data.get('parts', None) if isinstance(surface_data, dict) else None
    if isinstance(parts, list) and len(parts) > 0:
        return len(parts)
    return 1


_PART_ALIGNED_FRAME_FIELDS = (
    "object_names", "motion_types", "object_translation", "object_quaternion_xyzw",
    "object_linear_velocity", "object_angular_velocity", "object_scale", "visibility",
    "visibility_valid", "visible_mask_paths", "amodal_mask_paths",
    "visible_mask_area", "amodal_mask_area", "mask_touches_border",
    "sensor_coverage_proxy", "observation_quality",
    "object_symmetry",
)

MOTION_TYPE_TO_ID = {"static": 0, "dynamic-rigid": 1, "dynamic-deformable": 2}


def sample_ordered_orbit_indices(
    num_available: int,
    num_selected: int,
    modes=("contiguous", "uniform", "stratified"),
    stride_choices=(1, 2),
    reverse_probability: float = 0.5,
    index_jitter: int = 1,
    rng=None,
) -> list[int]:
    """Sample an ordered subset from a closed orbit without assuming fixed spacing."""
    rng = rng or random
    if not 1 <= num_selected <= num_available:
        raise ValueError("num_selected must be in [1, num_available]")
    modes = [str(mode) for mode in modes]
    if not modes:
        raise ValueError("At least one orbit sampling mode is required")
    mode = rng.choice(modes)
    start = rng.randrange(num_available)
    if num_selected == num_available:
        indices = [(start + offset) % num_available for offset in range(num_available)]
    elif mode == "contiguous":
        valid_strides = [
            max(1, int(value)) for value in stride_choices
            if math.gcd(max(1, int(value)), num_available) == 1
            or max(1, int(value)) * (num_selected - 1) < num_available
        ] or [1]
        stride = rng.choice(valid_strides)
        indices = [(start + stride * offset) % num_available for offset in range(num_selected)]
    elif mode in {"uniform", "stratified"}:
        # Work in continuous bins around the circle, then preserve cyclic order.
        selected = []
        used = set()
        for offset in range(num_selected):
            center = offset * num_available / num_selected
            if mode == "stratified":
                center += rng.uniform(-0.4, 0.4) * num_available / num_selected
            elif index_jitter > 0:
                center += rng.randint(-index_jitter, index_jitter)
            candidate = (start + int(round(center))) % num_available
            while candidate in used:
                candidate = (candidate + 1) % num_available
            used.add(candidate)
            selected.append(candidate)
        indices = selected
    else:
        raise ValueError(f"Unknown orbit sampling mode: {mode}")
    if rng.random() < float(reverse_probability):
        # Reflect the forward offsets around the chosen start. This gives a
        # genuine backwards contiguous walk (s, s-1, s-2, ...) rather than a
        # large first jump produced by merely reversing the selected list.
        indices = [(2 * indices[0] - index) % num_available for index in indices]
    return indices


def _selected_part_indices(frame: dict, include_name_prefixes: tuple[str, ...],
                           exclude_names: frozenset[str],
                           expected_parts: Optional[int] = None) -> list[int]:
    """Select ordered frame-part indices using manifest object names."""
    names = frame.get("object_names")
    filtering = bool(include_name_prefixes or exclude_names)
    if names is None:
        if filtering:
            raise ValueError("Part-name filtering requires object_names in every frame")
        if expected_parts is None:
            raise ValueError("expected_parts is required when object_names are absent")
        return list(range(expected_parts))
    if not isinstance(names, (list, tuple)):
        raise ValueError("object_names must be a list")
    if expected_parts is not None and len(names) != expected_parts:
        raise ValueError(
            f"object_names has {len(names)} entries, but the surface has {expected_parts} parts"
        )
    selected = [
        index for index, raw_name in enumerate(names)
        if ((not include_name_prefixes or str(raw_name).startswith(include_name_prefixes))
            and str(raw_name) not in exclude_names)
    ]
    if not selected:
        raise ValueError(
            "Part-name filtering removed every object from frame "
            f"{frame.get('surface_path', '<unknown>')}"
        )
    return selected


def _filter_frame_parts(frame: dict, surface_data: dict,
                        include_name_prefixes: tuple[str, ...],
                        exclude_names: frozenset[str]) -> tuple[dict, dict]:
    """Filter surface parts and all manifest fields aligned with those parts."""
    parts = surface_data.get("parts") if isinstance(surface_data, dict) else None
    if not isinstance(parts, list) or not parts:
        if include_name_prefixes or exclude_names:
            raise ValueError("Part-name filtering requires a non-empty surface parts list")
        return frame, surface_data
    indices = _selected_part_indices(
        frame, include_name_prefixes, exclude_names, expected_parts=len(parts)
    )
    if len(indices) == len(parts):
        return frame, surface_data
    filtered_frame = dict(frame)
    for field in _PART_ALIGNED_FRAME_FIELDS:
        if field not in frame:
            continue
        values = frame[field]
        if not isinstance(values, (list, tuple)) or len(values) != len(parts):
            raise ValueError(
                f"{field} must contain one value per surface part before filtering; "
                f"expected {len(parts)} values"
            )
        filtered_frame[field] = [values[index] for index in indices]
    filtered_surface = dict(surface_data)
    filtered_surface["parts"] = [parts[index] for index in indices]
    return filtered_frame, filtered_surface


def _is_spatiotemporal_part_count_error(exc: Exception) -> bool:
    return (
        isinstance(exc, ValueError)
        and "Physics/spatio-temporal grid expected" in str(exc)
    )


def _data_config_key(data_config: dict) -> str:
    if not data_config:
        return ""
    if "object_key" in data_config:
        return str(data_config["object_key"])
    if "frames" in data_config and len(data_config["frames"]) > 0:
        return str(data_config["frames"][0].get("surface_path", ""))
    return str(data_config.get("surface_path", ""))


def _as_float_tensor(value, shape: tuple[int, ...]) -> Optional[torch.Tensor]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape == shape:
        return torch.from_numpy(arr)
    flat = arr.reshape(-1)
    expected = int(np.prod(shape))
    if flat.size == expected:
        return torch.from_numpy(flat.reshape(shape))
    return None



_DEFAULT_TRAINING_COORDINATE_CONVENTION = {
    "world": "right_handed_z_up_meters",
    "world_origin": "fixed_scene_origin",
    "object_origin": "center_of_mass_for_physics_else_asset_origin",
    "quaternion": "xyzw_object_to_world",
    "scale": "uniform_canonical_to_world",
}


def _to_plain_dict(value) -> dict:
    if value is None:
        return {}
    if hasattr(value, "items"):
        return {str(k): _to_plain_dict(v) if hasattr(v, "items") else v for k, v in value.items()}
    return {}


def _pose_convention_enabled(config: dict) -> bool:
    return bool(config.get("enabled", config.get("normalize_object_pose", False)))


def _as_rotation_matrix(value, *, name: str) -> np.ndarray:
    if value is None:
        return np.eye(3, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape == (3, 3):
        return arr
    flat = arr.reshape(-1)
    if flat.size == 9:
        return flat.reshape(3, 3)
    raise ValueError(f"{name} must be a 3x3 rotation/basis matrix")


def _as_translation_vector(value, *, name: str) -> np.ndarray:
    if value is None:
        return np.zeros(3, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"{name} must contain 3 values")
    return arr


def _quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32).reshape(4)
    norm = np.linalg.norm(q)
    if norm <= 1e-8:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = q / norm
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _matrix_to_quat_xyzw(matrix: np.ndarray) -> list[float]:
    m = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 0.0)) * 2.0
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / max(s, 1e-8)
        z = (m[0, 2] + m[2, 0]) / max(s, 1e-8)
        w = (m[2, 1] - m[1, 2]) / max(s, 1e-8)
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 0.0)) * 2.0
        x = (m[0, 1] + m[1, 0]) / max(s, 1e-8)
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / max(s, 1e-8)
        w = (m[0, 2] - m[2, 0]) / max(s, 1e-8)
    else:
        s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 0.0)) * 2.0
        x = (m[0, 2] + m[2, 0]) / max(s, 1e-8)
        y = (m[1, 2] + m[2, 1]) / max(s, 1e-8)
        z = 0.25 * s
        w = (m[1, 0] - m[0, 1]) / max(s, 1e-8)
    q = np.asarray([x, y, z, w], dtype=np.float32)
    q /= max(float(np.linalg.norm(q)), 1e-8)
    return [float(v) for v in q]


def _normalize_source_quaternion(quat, order: str, direction: str) -> np.ndarray:
    raw = np.asarray(quat, dtype=np.float32).reshape(4)
    order = str(order).lower()
    if order == "xyzw":
        q = raw
    elif order == "wxyz":
        q = np.asarray([raw[1], raw[2], raw[3], raw[0]], dtype=np.float32)
    else:
        raise ValueError("object pose convention quaternion_order must be 'xyzw' or 'wxyz'")
    norm = np.linalg.norm(q)
    if norm <= 1e-8:
        q = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    else:
        q = q / norm
    direction = str(direction).lower()
    if direction in ("object_to_world", "object-to-world"):
        return q
    if direction in ("world_to_object", "world-to-object"):
        q = q.copy()
        q[:3] *= -1.0
        return q
    raise ValueError(
        "object pose convention quaternion_direction must be 'object_to_world' or 'world_to_object'"
    )


def _merge_pose_conventions(manifest: Optional[dict], config: dict) -> dict:
    merged = {}
    if isinstance(manifest, dict):
        merged.update(manifest)
    merged.update(config)
    return merged


def _convert_object_pose_to_training_convention(
    translations,
    quaternions,
    scales,
    convention: dict,
) -> tuple[list[list[float]], list[list[float]], Optional[list[list[float]]]]:
    """Convert manifest pose fields into COM4D's normalized training convention.

    The conversion is opt-in. It expects source object-to-world poses and emits
    right-handed +Z-up meter translations, XYZW object-to-world quaternions, and
    uniform canonical-to-world scale.
    """
    if not _pose_convention_enabled(convention):
        return translations, quaternions, scales

    meters_per_unit = float(convention.get("meters_per_unit", 1.0))
    scale_multiplier = float(convention.get("scale_multiplier", 1.0))
    source_to_training = convention.get("source_to_training", {}) or {}
    world_rotation = _as_rotation_matrix(
        source_to_training.get("rotation", convention.get("world_rotation")),
        name="source_to_training.rotation",
    )
    world_translation = _as_translation_vector(
        source_to_training.get("translation", convention.get("world_translation")),
        name="source_to_training.translation",
    )
    object_mapping = convention.get("source_object_from_training_object", {}) or {}
    object_rotation_value = object_mapping.get("rotation", convention.get("object_rotation", None))
    if object_rotation_value is None:
        object_rotation = np.linalg.inv(world_rotation).astype(np.float32)
    else:
        object_rotation = _as_rotation_matrix(
            object_rotation_value,
            name="source_object_from_training_object.rotation",
        )
    quat_order = convention.get("quaternion_order", "xyzw")
    quat_direction = convention.get("quaternion_direction", "object_to_world")

    converted_t = []
    converted_q = []
    for translation, quaternion in zip(translations, quaternions):
        source_t = np.asarray(translation, dtype=np.float32).reshape(3)
        train_t = world_rotation @ (source_t * meters_per_unit) + world_translation
        source_q = _normalize_source_quaternion(quaternion, quat_order, quat_direction)
        source_r = _quat_xyzw_to_matrix(source_q)
        train_r = world_rotation @ source_r @ object_rotation
        converted_t.append([float(v) for v in train_t])
        converted_q.append(_matrix_to_quat_xyzw(train_r))

    converted_s = None
    if scales is not None:
        converted_s = []
        for value in scales:
            raw = value[0] if isinstance(value, (list, tuple)) else value
            converted_s.append([float(raw) * scale_multiplier])
    return converted_t, converted_q, converted_s


def _convert_object_velocity_to_training_convention(linear, angular, convention):
    if not _pose_convention_enabled(convention):
        return linear, angular
    meters_per_unit = float(convention.get("meters_per_unit", 1.0))
    source_to_training = convention.get("source_to_training", {}) or {}
    world_rotation = _as_rotation_matrix(
        source_to_training.get("rotation", convention.get("world_rotation")),
        name="source_to_training.rotation",
    )
    converted_linear = [
        [float(v) for v in world_rotation @ (np.asarray(value, dtype=np.float32) * meters_per_unit)]
        for value in linear
    ]
    converted_angular = [
        [float(v) for v in world_rotation @ np.asarray(value, dtype=np.float32)]
        for value in angular
    ]
    return converted_linear, converted_angular

def _camera_condition_from_frame(frame: dict) -> tuple[torch.Tensor, torch.Tensor]:
    intr = _as_float_tensor(
        frame.get("intrinsics", frame.get("K", frame.get("camera_intrinsics"))),
        (3, 3),
    )
    c2w = _as_float_tensor(
        frame.get(
            "camera_to_world",
            frame.get("c2w", frame.get("world_from_camera", frame.get("transform_matrix"))),
        ),
        (4, 4),
    )
    w2c = _as_float_tensor(
        frame.get(
            "world_to_camera",
            frame.get("w2c", frame.get("camera_from_world", frame.get("extrinsics_camera_from_world"))),
        ),
        (4, 4),
    )
    if c2w is None and w2c is not None:
        c2w = torch.linalg.inv(w2c.float())
    if intr is None or c2w is None:
        return torch.zeros(25, dtype=torch.float32), torch.tensor(False)
    return torch.cat([intr.float().reshape(-1), c2w.float().reshape(-1)], dim=0), torch.tensor(True)


def _frame_time_from_frame(frame: dict, fallback_index: int, sequence_len: int) -> torch.Tensor:
    for key in ("tau", "frame_time", "time", "timestamp"):
        if key in frame:
            try:
                return torch.tensor(float(frame[key]), dtype=torch.float32)
            except (TypeError, ValueError):
                pass
    frame_idx = frame.get("frame_index", frame.get("frame", fallback_index))
    try:
        frame_idx = float(frame_idx)
    except (TypeError, ValueError):
        frame_idx = float(fallback_index)
    denom = max(float(sequence_len - 1), 1.0)
    return torch.tensor(frame_idx / denom, dtype=torch.float32)



class ObjaversePartDataset(torch.utils.data.Dataset):
    def __init__(
        self, 
        configs: DictConfig, 
        training: bool = True, 
    ):
        super().__init__()
        self.configs = configs
        self.training = training
        self._latent_cache_arrays = {}

        self.min_num_parts = configs['dataset']['min_num_parts']
        self.max_num_parts = configs['dataset']['max_num_parts']
        # For new frame-format datasets, min/max_num_parts historically mean
        # sampled frame count. Prefer explicit aliases when provided.
        self.min_num_frames = int(configs['dataset'].get('min_num_frames', self.min_num_parts))
        self.max_num_frames = int(configs['dataset'].get('max_num_frames', self.max_num_parts))
        self.val_min_num_parts = configs['val']['min_num_parts']
        self.val_max_num_parts = configs['val']['max_num_parts']

        self.max_iou_mean = configs['dataset'].get('max_iou_mean', None)
        self.max_iou_max = configs['dataset'].get('max_iou_max', None)

        self.shuffle_parts = configs['dataset']['shuffle_parts']
        self.training_ratio = configs['dataset']['training_ratio']
        self.balance_object_and_parts = configs['dataset'].get('balance_object_and_parts', False)
        self.spatiotemporal_grid = bool(configs['dataset'].get('spatiotemporal_grid', False))
        self.include_object_name_prefixes = tuple(
            str(value) for value in configs['dataset'].get('include_object_name_prefixes', [])
        )
        self.exclude_object_names = frozenset(
            str(value) for value in configs['dataset'].get('exclude_object_names', [])
        )
        self.object_pose_convention_config = _to_plain_dict(
            configs['dataset'].get('object_pose_convention', {})
        )
        self.use_object_mask_conditioning = bool(
            configs['dataset'].get('use_object_mask_conditioning', False)
        )
        self.return_full_frame_conditioning = bool(
            configs['dataset'].get('return_full_frame_conditioning', False)
        )
        self.object_mask_conditioning_source = str(
            configs['dataset'].get('object_mask_conditioning_source', 'visible')
        )
        if self.object_mask_conditioning_source not in {'visible', 'amodal'}:
            raise ValueError(
                "dataset.object_mask_conditioning_source must be 'visible' or 'amodal'"
            )
        self.object_mask_conditioning_static_mode = str(
            configs['dataset'].get('object_mask_conditioning_static_mode', 'mask')
        )
        if self.object_mask_conditioning_static_mode not in {'mask', 'full_frame'}:
            raise ValueError(
                "dataset.object_mask_conditioning_static_mode must be 'mask' or 'full_frame'"
            )
        self.static_object_velocity_epsilon = float(
            configs['dataset'].get('static_object_velocity_epsilon', 1e-6)
        )
        self.static_object_name_prefixes = tuple(
            str(value) for value in configs['dataset'].get(
                'static_object_name_prefixes', []
            )
        )
        if _pose_convention_enabled(self.object_pose_convention_config):
            self.object_pose_convention_config.setdefault(
                "target", _DEFAULT_TRAINING_COORDINATE_CONVENTION
            )
        configured_num_spatial_parts = configs['dataset'].get('num_spatial_parts', None)
        self.num_spatial_parts = int(configured_num_spatial_parts) if configured_num_spatial_parts is not None else None
        configured_max_spatial_parts = configs['dataset'].get('max_num_spatial_parts', None)
        self.max_num_spatial_parts = int(configured_max_spatial_parts) if configured_max_spatial_parts is not None else None
        self.max_spatiotemporal_grid_retries = int(configs['dataset'].get('max_spatiotemporal_grid_retries', 64))
        self._bad_spatiotemporal_configs = set()
        self.frame_sampling_strategy = str(configs['dataset'].get('frame_sampling_strategy', 'linear'))
        self.orbit_sampling_modes = list(configs['dataset'].get(
            'orbit_sampling_modes', ['contiguous', 'uniform', 'stratified']
        ))
        self.orbit_reverse_probability = float(
            configs['dataset'].get('orbit_reverse_probability', 0.5)
        )
        self.orbit_index_jitter = int(configs['dataset'].get('orbit_index_jitter', 1))

        self.rotating_ratio = configs['dataset'].get('rotating_ratio', 0.0)
        self.rotating_degree = configs['dataset'].get('rotating_degree', 10.0)
        self.transform = transforms.Compose([
            transforms.RandomRotation(degrees=(-self.rotating_degree, self.rotating_degree), fill=(255, 255, 255)),
        ])

        # Load dataset configs. Support two formats:
        # 1) Old list format: a list of dicts with keys including 'num_parts', 'valid', etc.
        # 2) New frame format: a dict mapping object_key -> list of frame dicts ({surface_path, image_path, iou_*}).
        def _load_one(path):
            with open(path, 'r') as f:
                return json.load(f)

        raw_entries = []
        if isinstance(configs['dataset']['config'], ListConfig):
            for config_path in configs['dataset']['config']:
                raw_entries.append(_load_one(config_path))
        else:
            raw_entries.append(_load_one(configs['dataset']['config']))

        # Detect format by inspecting the first top-level element
        data_configs: list[dict] = []
        new_format_objects: list[dict] = []
        any_new_format = False
        for entry in raw_entries:
            if isinstance(entry, list):
                # Old flat list format
                data_configs += entry
            elif isinstance(entry, dict):
                # New format: object_key -> list[frame]. Reserved top-level keys
                # such as coordinate_convention provide manifest metadata.
                any_new_format = True
                manifest_coordinate_convention = entry.get('coordinate_convention', None)
                for object_key, frames in entry.items():
                    if object_key == 'coordinate_convention':
                        continue
                    if not isinstance(frames, list) or len(frames) == 0:
                        continue
                    # Normalize frames: only keep those with both surface_path & image_path
                    norm_frames = []
                    for fr in frames:
                        sp = fr.get('surface_path', None)
                        ip = fr.get('image_path', None)
                        if sp is None or ip is None:
                            continue
                        norm_frame = dict(fr)
                        norm_frame['surface_path'] = sp
                        norm_frame['image_path'] = ip
                        norm_frames.append(norm_frame)
                    if len(norm_frames) == 0:
                        continue
                    new_format_objects.append({
                        'object_key': object_key,
                        'frames': norm_frames,
                        'num_frames': len(norm_frames),
                        'valid': True,
                        'coordinate_convention': manifest_coordinate_convention,
                    })
            else:
                raise ValueError("Unsupported dataset JSON root type; expected list or dict")

        if any_new_format:
            # We keep dataset min/max parts from the config. Do not override with global frame stats.
            if len(new_format_objects) == 0:
                raise ValueError("No valid objects found in the new frame-format dataset JSON")

            # Split train/val by ratio if not balancing objects/parts
            objects = new_format_objects
            if not self.balance_object_and_parts:
                split = int(len(objects) * self.training_ratio)
                if self.training:
                    objects = objects[:split]
                else:
                    objects = objects[split:]

            # Assign a fixed sampled-frame count to each object. For new frame-format
            # datasets, min/max_num_frames are the clear names; min/max_num_parts are
            # kept as backward-compatible aliases.
            data_configs = []
            for obj in objects:
                n_frames = obj['num_frames']
                # Limit upper bound by available frames. The actual temporal stride is
                # selected later in _get_data_by_config; exact seen-frame overfits use stride 1.
                upper = min(self.max_num_frames, n_frames)
                # If object has fewer frames than dataset min, lower falls back to what's available
                lower = min(max(1, self.min_num_frames), upper)
                if lower <= 0:
                    continue
                num_frames_sample = random.randint(lower, upper)
                if self.spatiotemporal_grid:
                    if self.include_object_name_prefixes or self.exclude_object_names:
                        selected_signatures = {
                            tuple(
                                str(frame["object_names"][index])
                                for index in _selected_part_indices(
                                    frame,
                                    self.include_object_name_prefixes,
                                    self.exclude_object_names,
                                    expected_parts=len(frame.get("object_names", [])),
                                )
                            )
                            for frame in obj["frames"]
                        }
                        if len(selected_signatures) != 1:
                            raise ValueError(
                                "Part-name filtering must select one stable ordered object set "
                                f"per sequence; {obj['object_key']} produced "
                                f"{sorted(selected_signatures)}"
                            )
                        spatial_parts = len(next(iter(selected_signatures)))
                    elif self.num_spatial_parts is None:
                        spatial_parts = _count_surface_parts(obj['frames'][0]['surface_path'])
                    else:
                        spatial_parts = self.num_spatial_parts
                    if self.max_num_spatial_parts is not None and spatial_parts > self.max_num_spatial_parts:
                        continue
                    num_parts = num_frames_sample * spatial_parts
                else:
                    spatial_parts = 1
                    num_parts = num_frames_sample
                data_configs.append({
                    'object_key': obj['object_key'],
                    'frames': obj['frames'],
                    'num_frames': n_frames,
                    'num_sampled_frames': num_frames_sample,
                    'num_spatial_parts': spatial_parts,
                    'num_parts': num_parts,
                    'valid': True,
                    'coordinate_convention': obj.get('coordinate_convention', None),
                    # Placeholders for compatibility
                    'iou_mean': 0.0,
                    'iou_max': 0.0,
                })

        # Filter and finalize data_configs
        if len(data_configs) > 0 and 'surface_path' in data_configs[0] or (len(data_configs) > 0 and 'surface_paths' in data_configs[0]):
            # Old format path: apply old filters
            data_configs = [config for config in data_configs if config.get('valid', True)]
            data_configs = [config for config in data_configs if self.min_num_parts <= config['num_parts'] <= self.max_num_parts]
            if self.max_iou_mean is not None and self.max_iou_max is not None:
                data_configs = [config for config in data_configs if config.get('iou_mean', 0.0) <= self.max_iou_mean]
                data_configs = [config for config in data_configs if config.get('iou_max', 0.0) <= self.max_iou_max]
            if not self.balance_object_and_parts:
                if self.training:
                    data_configs = data_configs[:int(len(data_configs) * self.training_ratio)]
                else:
                    data_configs = data_configs[int(len(data_configs) * self.training_ratio):]
                    data_configs = [config for config in data_configs if self.val_min_num_parts <= config['num_parts'] <= self.val_max_num_parts]
        else:
            # New format: we already assigned num_parts and split by ratio above; optional extra filter by val min/max when not training
            if not self.training:
                data_configs = [config for config in data_configs if self.val_min_num_parts <= config['num_parts'] <= self.val_max_num_parts]

        self.data_configs = data_configs
        image_load_size = int(configs["train"].get("image_load_size", 512))
        self.image_size = (image_load_size, image_load_size)
        self.surface_num_points = int(
            configs.get("dataset", {}).get(
                "surface_num_points",
                configs["train"].get("surface_num_points", 204800),
            )
        )

    def __len__(self) -> int:
        return len(self.data_configs)

    def _load_latent_cache(self, path: str) -> np.ndarray:
        path = resolve_path(path)
        cached = self._latent_cache_arrays.get(path)
        if cached is None:
            cached = np.load(path, mmap_mode="r", allow_pickle=False)
            if cached.ndim != 4:
                raise ValueError(
                    "Expected cached latents with [frames, parts, tokens, channels], "
                    f"got {cached.shape} from {path}"
                )
            self._latent_cache_arrays[path] = cached
        return cached
    
    def _get_data_by_config(self, data_config):
        # Support three cases:
        # 1) Old format with a single 'surface_path' + one 'image_path'
        # 2) Old format with 'surface_paths' list + one 'image_path' (replicate image)
        # 3) New format with 'frames' list and fixed 'num_parts' -> sample that many frames
        if 'frames' in data_config:
            # New frame-based format
            frames = data_config['frames']
            k = int(data_config.get('num_sampled_frames', data_config['num_parts']))
            # Standard sequences retain their linear sampler. Closed Objaverse
            # trajectories opt into circular, mixed-spacing sampling.
            F = len(frames)
            stride = int(self.configs['dataset'].get('temporal_stride', 2))
            stride_choices = self.configs['dataset'].get('temporal_stride_choices', None)
            is_closed_orbit = bool(frames and frames[0].get('closed_orbit', False))
            if self.frame_sampling_strategy == 'orbit_mixed' or is_closed_orbit:
                frame_policy = frames[0]
                chosen_indices = sample_ordered_orbit_indices(
                    F,
                    k,
                    modes=frame_policy.get('orbit_sampling_modes', self.orbit_sampling_modes),
                    stride_choices=list(stride_choices) if stride_choices else (1, 2),
                    reverse_probability=float(frame_policy.get(
                        'orbit_reverse_probability', self.orbit_reverse_probability
                    )),
                    index_jitter=int(frame_policy.get(
                        'orbit_index_jitter', self.orbit_index_jitter
                    )),
                )
                s = chosen_indices[0]
                chosen = [frames[index] for index in chosen_indices]
            else:
                if stride_choices:
                    stride = int(random.choice(list(stride_choices)))
                stride = max(stride, 1)
                max_start = max((F - 1) - stride * (k - 1), 0)
                valid_starts = list(range(0, max_start + 1, stride)) or [0]
                s = random.choice(valid_starts)
                chosen_indices = [min(s + stride * i, F - 1) for i in range(k)]
                chosen = [frames[index] for index in chosen_indices]
            # Load surfaces per chosen frame
            part_surfaces = []
            part_latents = []
            used_raw_surfaces = False
            used_cached_latents = False
            images_list = []
            images_full_list = []
            # [center_x, center_y, width, height, area, valid], all normalized
            # in the resized full-image coordinate system.  Kept separate from
            # masked RGB so pose heads can use clean image-plane geometry.
            pose_mask_features_list = []
            camera_list = []
            has_camera_list = []
            frame_time_list = []
            visibility_list = []
            visibility_valid_list = []
            observation_quality_list = []
            non_border_list = []
            translation_list = []
            quaternion_list = []
            scale_list = []
            pose_valid_list = []
            linear_velocity_list = []
            angular_velocity_list = []
            velocity_valid_list = []
            motion_type_list = []
            symmetry_id_list = []
            canonical_surfaces = None
            for local_idx, fr in enumerate(chosen):
                surface_path = resolve_path(fr['surface_path'])
                image_path = resolve_path(fr['image_path'])
                expected_parts = int(
                    data_config.get('num_spatial_parts', self.num_spatial_parts or 1)
                )
                frame_latents = None
                if fr.get("latent_path"):
                    if not self.spatiotemporal_grid:
                        raise ValueError("Precomputed physics latents require spatiotemporal_grid=true")
                    names = fr.get("object_names")
                    if not isinstance(names, (list, tuple)):
                        raise ValueError("Cached-latent frames require object_names for part alignment")
                    selected_indices = _selected_part_indices(
                        fr, self.include_object_name_prefixes, self.exclude_object_names,
                        expected_parts=len(names),
                    )
                    selected_names = [str(names[index]) for index in selected_indices]
                    cached_names = fr.get("latent_object_names")
                    if list(cached_names or []) != selected_names:
                        raise ValueError(
                            "latent_object_names must match the ordered parts selected by the "
                            f"dataset name filter; expected {selected_names}, got {cached_names}"
                        )
                    cache = self._load_latent_cache(fr["latent_path"])
                    cache_index = int(fr.get("latent_frame_index", chosen_indices[local_idx]))
                    if not 0 <= cache_index < cache.shape[0]:
                        raise IndexError(
                            f"latent_frame_index={cache_index} is outside cache frame count "
                            f"{cache.shape[0]} ({fr['latent_path']})"
                        )
                    if cache.shape[1] != len(selected_names):
                        raise ValueError(
                            f"Latent cache has {cache.shape[1]} parts, expected {len(selected_names)}"
                        )
                    frame_latents = torch.from_numpy(np.asarray(cache[cache_index]).copy())
                    fr = dict(fr)
                    for field in _PART_ALIGNED_FRAME_FIELDS:
                        if field in fr:
                            values = fr[field]
                            if not isinstance(values, (list, tuple)) or len(values) != len(names):
                                raise ValueError(
                                    f"{field} must contain one value per source part before latent filtering"
                                )
                            fr[field] = [values[index] for index in selected_indices]
                    used_cached_latents = True
                else:
                    surface_data = np.load(surface_path, allow_pickle=True).item()
                    used_raw_surfaces = True
                if frame_latents is None:
                    collapse_canonical_object = bool(
                        self.spatiotemporal_grid
                        and expected_parts == 1
                        and fr.get("canonical_only", False)
                    )
                    if collapse_canonical_object:
                        # Objaverse point files retain their mesh decomposition in
                        # ``parts``, while this source intentionally trains each asset
                        # as one rigid object. Align the surface representation with
                        # the manifest's one object_name before part-aligned filtering.
                        surface_data = _collapse_surface_to_object(surface_data)
                    fr, surface_data = _filter_frame_parts(
                        fr,
                        surface_data,
                        self.include_object_name_prefixes,
                        self.exclude_object_names,
                    )
                camera_condition, has_camera = _camera_condition_from_frame(fr)
                frame_time = _frame_time_from_frame(fr, chosen_indices[local_idx], F)
                if self.spatiotemporal_grid:
                    if frame_latents is not None:
                        part_latents.append(frame_latents)
                        repeat_count = frame_latents.shape[0]
                    else:
                        frame_surfaces = _extract_part_surface_arrays(
                            surface_data,
                            self.surface_num_points,
                            max_parts=expected_parts,
                        )
                        if frame_surfaces.shape[0] != expected_parts:
                            raise ValueError(
                                f"Physics/spatio-temporal grid expected {expected_parts} explicit parts in {surface_path}, "
                                f"but found {frame_surfaces.shape[0]}. Regenerate/preprocess physics data with --include-parts "
                                "or set dataset_physics.num_spatial_parts to match the data."
                            )
                        part_surfaces.append(frame_surfaces)
                        repeat_count = frame_surfaces.shape[0]
                    raw_motion_types = fr.get("motion_types", ["dynamic-deformable"] * repeat_count)
                    if len(raw_motion_types) != repeat_count:
                        raise ValueError(f"motion_types must have {repeat_count} values for {surface_path}")
                    motion_type_list.extend(MOTION_TYPE_TO_ID[str(value)] for value in raw_motion_types)
                    raw_symmetries = fr.get("object_symmetry")
                    if raw_symmetries is not None and (
                        not isinstance(raw_symmetries, (list, tuple))
                        or len(raw_symmetries) != repeat_count
                    ):
                        raise ValueError(
                            f"object_symmetry must have {repeat_count} values for {surface_path}"
                        )
                    object_names = fr.get("object_names", [None] * repeat_count)
                    if not isinstance(object_names, (list, tuple)) or len(object_names) != repeat_count:
                        object_names = [None] * repeat_count
                    symmetry_id_list.extend(
                        pose_symmetry_id(
                            raw_symmetries[part_idx] if raw_symmetries is not None else None,
                            object_names[part_idx],
                        )
                        for part_idx in range(repeat_count)
                    )
                    if canonical_surfaces is None and fr.get("canonical_surface_path"):
                        if frame_latents is not None:
                            raise ValueError("Cached-latent frames cannot also request canonical point surfaces")
                        canonical_data = np.load(
                            resolve_path(fr["canonical_surface_path"]), allow_pickle=True
                        ).item()
                        if collapse_canonical_object:
                            canonical_data = _collapse_surface_to_object(canonical_data)
                        elif "parts" in canonical_data:
                            canonical_data = {
                                **canonical_data,
                                "parts": canonical_data["parts"][:repeat_count],
                            }
                        canonical_surfaces = _extract_part_surface_arrays(
                            canonical_data, self.surface_num_points, max_parts=repeat_count
                        )
                else:
                    part_surfaces.append(_extract_single_surface_array(surface_data, self.surface_num_points))
                    repeat_count = 1
                camera_list.extend([camera_condition] * repeat_count)
                has_camera_list.extend([has_camera] * repeat_count)
                frame_time_list.extend([frame_time] * repeat_count)
                raw_visibility = fr.get("visibility", 0.0)
                if isinstance(raw_visibility, (list, tuple)):
                    if len(raw_visibility) != repeat_count:
                        raise ValueError(
                            f"visibility must have {repeat_count} values for {surface_path}"
                        )
                    visibility_list.extend(float(value) for value in raw_visibility)
                else:
                    visibility_list.extend([float(raw_visibility)] * repeat_count)
                raw_visibility_valid = fr.get("visibility_valid", False)
                if isinstance(raw_visibility_valid, (list, tuple)):
                    if len(raw_visibility_valid) != repeat_count:
                        raise ValueError(
                            f"visibility_valid must have {repeat_count} values for {surface_path}"
                        )
                    visibility_valid_list.extend(bool(value) for value in raw_visibility_valid)
                else:
                    visibility_valid_list.extend([bool(raw_visibility_valid)] * repeat_count)

                raw_quality = fr.get("observation_quality", raw_visibility)
                if isinstance(raw_quality, (list, tuple)):
                    if len(raw_quality) != repeat_count:
                        raise ValueError(
                            f"observation_quality must have {repeat_count} values for {surface_path}"
                        )
                    observation_quality_list.extend(float(value) for value in raw_quality)
                else:
                    observation_quality_list.extend([float(raw_quality)] * repeat_count)

                raw_border = fr.get("mask_touches_border", False)
                if isinstance(raw_border, (list, tuple)):
                    if len(raw_border) != repeat_count:
                        raise ValueError(
                            f"mask_touches_border must have {repeat_count} values for {surface_path}"
                        )
                    non_border_list.extend(not bool(value) for value in raw_border)
                else:
                    non_border_list.extend([not bool(raw_border)] * repeat_count)

                translations = fr.get("object_translation")
                quaternions = fr.get("object_quaternion_xyzw")
                scales = fr.get("object_scale")
                linear_velocities = fr.get("object_linear_velocity")
                angular_velocities = fr.get("object_angular_velocity")
                pose_valid = (
                    isinstance(translations, (list, tuple))
                    and isinstance(quaternions, (list, tuple))
                    and len(translations) == repeat_count
                    and len(quaternions) == repeat_count
                )
                scale_valid = isinstance(scales, (list, tuple)) and len(scales) == repeat_count
                if pose_valid:
                    normalized_scales = (
                        [[float(value)] if not isinstance(value, (list, tuple)) else [float(value[0])] for value in scales]
                        if scale_valid else None
                    )
                    frame_convention = _merge_pose_conventions(
                        data_config.get('coordinate_convention', None),
                        _to_plain_dict(fr.get('coordinate_convention', None)),
                    )
                    pose_convention = _merge_pose_conventions(
                        frame_convention, self.object_pose_convention_config
                    )
                    translations, quaternions, converted_scales = _convert_object_pose_to_training_convention(
                        translations, quaternions, normalized_scales, pose_convention
                    )
                    translation_list.extend(translations)
                    quaternion_list.extend(quaternions)
                    if converted_scales is not None:
                        scale_list.extend(converted_scales)
                    else:
                        scale_list.extend([[1.0]] * repeat_count)
                    pose_valid_list.extend([True] * repeat_count)
                    velocity_valid = (
                        isinstance(linear_velocities, (list, tuple))
                        and isinstance(angular_velocities, (list, tuple))
                        and len(linear_velocities) == repeat_count
                        and len(angular_velocities) == repeat_count
                    )
                    if velocity_valid:
                        linear_velocities, angular_velocities = _convert_object_velocity_to_training_convention(
                            linear_velocities, angular_velocities, pose_convention
                        )
                        linear_velocity_list.extend(linear_velocities)
                        angular_velocity_list.extend(angular_velocities)
                        velocity_valid_list.extend([True] * repeat_count)
                    else:
                        linear_velocity_list.extend([[0.0, 0.0, 0.0]] * repeat_count)
                        angular_velocity_list.extend([[0.0, 0.0, 0.0]] * repeat_count)
                        velocity_valid_list.extend([False] * repeat_count)
                else:
                    translation_list.extend([[0.0, 0.0, 0.0]] * repeat_count)
                    quaternion_list.extend([[0.0, 0.0, 0.0, 1.0]] * repeat_count)
                    scale_list.extend([[1.0]] * repeat_count)
                    pose_valid_list.extend([False] * repeat_count)
                    linear_velocity_list.extend([[0.0, 0.0, 0.0]] * repeat_count)
                    angular_velocity_list.extend([[0.0, 0.0, 0.0]] * repeat_count)
                    velocity_valid_list.extend([False] * repeat_count)
                # Load image per frame
                pil_image = _load_rgb_pil(image_path)
                rotation_angle = None
                if random.random() < self.rotating_ratio:
                    rotation_angle = random.uniform(-self.rotating_degree, self.rotating_degree)
                    pil_image = TVF.rotate(pil_image, rotation_angle, fill=(255, 255, 255))
                resized_full_image = pil_image.resize(self.image_size, Image.Resampling.BILINEAR)
                full_image_tensor = torch.from_numpy(
                    np.asarray(resized_full_image, dtype=np.uint8).copy()
                ).to(torch.uint8)

                if self.spatiotemporal_grid and self.use_object_mask_conditioning:
                    mask_key = (
                        "amodal_mask_paths"
                        if self.object_mask_conditioning_source == "amodal"
                        else "visible_mask_paths"
                    )
                    mask_paths = fr.get(mask_key)
                    if not isinstance(mask_paths, (list, tuple)) or len(mask_paths) != repeat_count:
                        raise ValueError(
                            f"Object-mask conditioning requires {mask_key} with {repeat_count} entries for {surface_path}"
                        )
                    for part_idx, mask_path in enumerate(mask_paths):
                        use_full_frame_for_part = (
                            self.object_mask_conditioning_static_mode == 'full_frame'
                            and _is_static_manifest_part(
                                fr,
                                part_idx,
                                velocity_epsilon=self.static_object_velocity_epsilon,
                                name_prefixes=self.static_object_name_prefixes,
                            )
                        )
                        if use_full_frame_for_part:
                            images_list.append(full_image_tensor)
                            pose_mask_features_list.append([0.0] * 6)
                        else:
                            mask_image = Image.open(resolve_path(mask_path)).convert("L")
                            if rotation_angle is not None:
                                mask_image = TVF.rotate(mask_image, rotation_angle, fill=0)
                            resized_image = pil_image.resize(self.image_size, Image.Resampling.BILINEAR)
                            mask_image = mask_image.resize(self.image_size, Image.Resampling.NEAREST)
                            bg = Image.new("RGB", resized_image.size, (255, 255, 255))
                            hard_mask = mask_image.point(lambda value: 255 if value > 127 else 0)
                            masked = Image.composite(resized_image, bg, hard_mask)
                            images_list.append(torch.from_numpy(np.asarray(masked, dtype=np.uint8).copy()))
                            mask_array = np.asarray(hard_mask, dtype=np.uint8) > 0
                            ys, xs = np.nonzero(mask_array)
                            height, width = mask_array.shape
                            if len(xs):
                                x0, x1 = xs.min(), xs.max() + 1
                                y0, y1 = ys.min(), ys.max() + 1
                                pose_mask_features_list.append([
                                    float((x0 + x1) * 0.5 / width),
                                    float((y0 + y1) * 0.5 / height),
                                    float((x1 - x0) / width),
                                    float((y1 - y0) / height),
                                    float(mask_array.mean()), 1.0,
                                ])
                            else:
                                pose_mask_features_list.append([0.0] * 6)
                        if self.return_full_frame_conditioning:
                            images_full_list.append(full_image_tensor)
                else:
                    if self.spatiotemporal_grid:
                        images_list.extend([full_image_tensor] * repeat_count)
                        pose_mask_features_list.extend([[0.0] * 6] * repeat_count)
                        if self.return_full_frame_conditioning:
                            images_full_list.extend([full_image_tensor] * repeat_count)
                    else:
                        images_list.append(full_image_tensor)
                        pose_mask_features_list.append([0.0] * 6)
                        if self.return_full_frame_conditioning:
                            images_full_list.append(full_image_tensor)
            if self.spatiotemporal_grid:
                if used_cached_latents and used_raw_surfaces:
                    raise ValueError("A sampled clip cannot mix cached latents and raw point surfaces")
                if used_cached_latents:
                    part_latents = torch.cat(part_latents, dim=0)
                else:
                    part_surfaces = torch.cat(part_surfaces, dim=0)  # frame-major [F*num_parts, P, 6]
            else:
                part_surfaces = torch.stack(part_surfaces, dim=0)  # [N, P, 6]
            images = torch.stack(images_list, dim=0)  # [N, H, W, 3]
            out = {
                "images": images,
                "pose_mask_features": torch.tensor(pose_mask_features_list, dtype=torch.float32),
                "camera_params": torch.stack(camera_list, dim=0),
                "has_camera": torch.stack(has_camera_list, dim=0).bool(),
                "frame_time": torch.stack(frame_time_list, dim=0),
                "visibility": torch.tensor(visibility_list, dtype=torch.float32).clamp_(0, 1),
                "visibility_valid": torch.tensor(visibility_valid_list, dtype=torch.bool),
                "observation_quality": torch.tensor(observation_quality_list, dtype=torch.float32).clamp_(0, 1),
                "non_border": torch.tensor(non_border_list, dtype=torch.bool),
                "object_translation": torch.tensor(translation_list, dtype=torch.float32),
                "object_quaternion_xyzw": torch.tensor(quaternion_list, dtype=torch.float32),
                "object_scale": torch.tensor(scale_list, dtype=torch.float32),
                "object_pose_valid": torch.tensor(pose_valid_list, dtype=torch.bool),
                "object_linear_velocity": torch.tensor(linear_velocity_list, dtype=torch.float32),
                "object_angular_velocity": torch.tensor(angular_velocity_list, dtype=torch.float32),
                "object_velocity_valid": torch.tensor(velocity_valid_list, dtype=torch.bool),
                "canonical_only": torch.tensor(
                    bool(frames[0].get("canonical_only", False)), dtype=torch.bool
                ),
            }
            if used_cached_latents:
                out["part_latents"] = part_latents
            else:
                out["part_surfaces"] = part_surfaces
            # Legacy non-grid 4D manifests have no physical motion labels.
            # Omit the optional field instead of emitting a misleading empty
            # tensor; the training mode supplies its explicit deformable default.
            bank_count = part_latents.shape[0] if used_cached_latents else part_surfaces.shape[0]
            if len(motion_type_list) == bank_count:
                out["motion_type_ids"] = torch.tensor(motion_type_list, dtype=torch.long)
            if len(symmetry_id_list) == bank_count:
                out["object_symmetry_ids"] = torch.tensor(symmetry_id_list, dtype=torch.long)
            if self.spatiotemporal_grid:
                out["num_frames"] = torch.LongTensor([k])
                out["num_spatial_parts"] = torch.LongTensor([int(data_config.get('num_spatial_parts', self.num_spatial_parts or 1))])
                if canonical_surfaces is not None:
                    out["canonical_part_surfaces"] = canonical_surfaces
                    out["spatial_motion_type_ids"] = torch.tensor(
                        motion_type_list[:canonical_surfaces.shape[0]], dtype=torch.long
                    )
            if images_full_list:
                out["images_full"] = torch.stack(images_full_list, dim=0)
            return out
        elif 'surface_path' in data_config:
            surface_path = resolve_path(data_config['surface_path'])
            surface_data = np.load(surface_path, allow_pickle=True).item()
            # If parts is empty, the object is the only part
            part_surfaces = surface_data['parts'] if len(surface_data['parts']) > 0 else [surface_data['object']]
            if self.shuffle_parts:
                random.shuffle(part_surfaces)
            part_surfaces = load_surfaces(part_surfaces, num_pc=self.surface_num_points) # [N, P, 6]
            image_path = resolve_path(data_config['image_path'])
            # Robustly load WebP/alpha images and resize
            pil_image = Image.open(image_path)
            # Apply optional rotation on the PIL image first (needs RGB mode)
            if getattr(pil_image, "is_animated", False):
                try:
                    pil_image.seek(0)
                except Exception:
                    pass
            pil_image.load()
            if pil_image.mode in ("RGBA", "LA"):
                bg = Image.new("RGBA", pil_image.size, (255, 255, 255, 255))
                pil_image = Image.alpha_composite(bg, pil_image.convert("RGBA")).convert("RGB")
            else:
                pil_image = pil_image.convert("RGB")
            if random.random() < self.rotating_ratio:
                pil_image = self.transform(pil_image)
            pil_image = pil_image.resize(self.image_size, Image.Resampling.BILINEAR)
            image = np.asarray(pil_image, dtype=np.uint8)
            image = torch.from_numpy(image).to(torch.uint8)  # [H, W, 3]
            images = torch.stack([image] * part_surfaces.shape[0], dim=0) # [N, H, W, 3]
            out = {
                "images": images,
                "part_surfaces": part_surfaces,
            }
            return out
        else:
            part_surfaces = []
            for surface_path in data_config['surface_paths']:
                surface_path = resolve_path(surface_path)
                surface_data = np.load(surface_path, allow_pickle=True).item()
                part_surfaces.append(_extract_single_surface_array(surface_data, self.surface_num_points))
            part_surfaces = torch.stack(part_surfaces, dim=0) # [N, P, 6]
            image_path = resolve_path(data_config['image_path'])
            # Robustly load WebP/alpha images and resize
            pil_image = Image.open(image_path)
            # Apply optional rotation on the PIL image first (needs RGB mode)
            if getattr(pil_image, "is_animated", False):
                try:
                    pil_image.seek(0)
                except Exception:
                    pass
            pil_image.load()
            if pil_image.mode in ("RGBA", "LA"):
                bg = Image.new("RGBA", pil_image.size, (255, 255, 255, 255))
                pil_image = Image.alpha_composite(bg, pil_image.convert("RGBA")).convert("RGB")
            else:
                pil_image = pil_image.convert("RGB")
            if random.random() < self.rotating_ratio:
                pil_image = self.transform(pil_image)
            pil_image = pil_image.resize(self.image_size, Image.Resampling.BILINEAR)
            image = np.asarray(pil_image, dtype=np.uint8)
            image = torch.from_numpy(image).to(torch.uint8)  # [H, W, 3]
            images = torch.stack([image] * part_surfaces.shape[0], dim=0) # [N, H, W, 3]
            out = {
                "images": images,
                "part_surfaces": part_surfaces,
            }
            return out
    
    def __getitem__(self, idx: int):
        # The dataset can only support batchsize == 1 training. 
        # Because the number of parts is not fixed.
        # Please see BatchedObjaversePartDataset for batched training.
        data_config = self.data_configs[idx]
        cache = getattr(self, "configs", {}).get("dataset_cache", {})
        prefetch_data_configs(self.data_configs, idx + 1, int(cache.get("prefetch_window", 0)))
        try:
            return self._get_data_by_config(data_config)
        except Exception as exc:
            if not (self.spatiotemporal_grid and _is_spatiotemporal_part_count_error(exc)):
                raise

            target_num_parts = data_config.get("num_parts", None)
            self._bad_spatiotemporal_configs.add(_data_config_key(data_config))
            for _ in range(max(self.max_spatiotemporal_grid_retries, 0)):
                replacement = random.choice(self.data_configs)
                if not replacement or replacement.get("num_parts", None) != target_num_parts:
                    continue
                if _data_config_key(replacement) in self._bad_spatiotemporal_configs:
                    continue
                try:
                    return self._get_data_by_config(replacement)
                except Exception as replacement_exc:
                    if not _is_spatiotemporal_part_count_error(replacement_exc):
                        raise
                    self._bad_spatiotemporal_configs.add(_data_config_key(replacement))

            raise RuntimeError(
                f"Could not replace malformed spatio-temporal physics sample after "
                f"{self.max_spatiotemporal_grid_retries} retries; num_parts={target_num_parts}. "
                "The physics data likely needs preprocessing with explicit per-part surfaces."
            ) from exc
        
class BatchedObjaversePartDataset(ObjaversePartDataset):
    def __init__(
        self,
        configs: DictConfig,
        batch_size: int,
        is_main_process: bool = False,
        shuffle: bool = True,
        training: bool = True,
    ):
        assert training
        assert batch_size > 1
        super().__init__(configs, training)
        self.batch_size = batch_size
        self.is_main_process = is_main_process
        # Exclude only objects larger than a complete token batch. Exact-fit
        # configs are valid and are important for dense spatio-temporal grids.
        self.data_configs = [config for config in self.data_configs if config['num_parts'] <= batch_size]
        
        if shuffle:
            random.shuffle(self.data_configs)

        self.object_configs = [config for config in self.data_configs if config['num_parts'] == 1]
        self.parts_configs = [config for config in self.data_configs if config['num_parts'] > 1]
        
        self.object_ratio = configs['dataset']['object_ratio']
        # Here we keep the ratio of object to parts
        self.object_configs = self.object_configs[:int(len(self.parts_configs) * self.object_ratio)]

        dropped_data_configs = self.parts_configs + self.object_configs
        if shuffle:
            random.shuffle(dropped_data_configs)

        self.data_configs = self._get_batched_configs(dropped_data_configs, batch_size)
    
    def _get_batched_configs(self, data_configs, batch_size):
        packed, self.packing_stats = pack_configs(data_configs, batch_size)
        return packed
        
    def __getitem__(self, idx: int):
        data_config = self.data_configs[idx]
        if len(data_config) == 0:
            # placeholder
            return {}
        cache = getattr(self, "configs", {}).get("dataset_cache", {})
        prefetch_data_configs(self.data_configs, idx + 1, int(cache.get("prefetch_window", 0)))
        try:
            return self._get_data_by_config(data_config)
        except Exception as exc:
            if not (self.spatiotemporal_grid and _is_spatiotemporal_part_count_error(exc)):
                raise

            target_num_parts = data_config.get("num_parts", None)
            self._bad_spatiotemporal_configs.add(_data_config_key(data_config))
            for _ in range(max(self.max_spatiotemporal_grid_retries, 0)):
                replacement = random.choice(self.data_configs)
                if not replacement or replacement.get("num_parts", None) != target_num_parts:
                    continue
                if _data_config_key(replacement) in self._bad_spatiotemporal_configs:
                    continue
                try:
                    return self._get_data_by_config(replacement)
                except Exception as replacement_exc:
                    if not _is_spatiotemporal_part_count_error(replacement_exc):
                        raise
                    self._bad_spatiotemporal_configs.add(_data_config_key(replacement))

            raise RuntimeError(
                f"Could not replace malformed spatio-temporal physics sample after "
                f"{self.max_spatiotemporal_grid_retries} retries; num_parts={target_num_parts}. "
                "The physics data likely needs preprocessing with explicit per-part surfaces."
            ) from exc
    
    def collate_fn(self, batch):
        batch = [data for data in batch if len(data) > 0]
        images = torch.cat([data['images'] for data in batch], dim=0) # [N, H, W, 3]
        has_latents = ["part_latents" in data for data in batch]
        if any(has_latents) and not all(has_latents):
            raise ValueError("A physics batch cannot mix cached latents and point surfaces")
        num_parts = torch.LongTensor([
            data["part_latents" if has_latents[0] else "part_surfaces"].shape[0]
            for data in batch
        ])
        if has_latents[0]:
            geometry = torch.cat([data["part_latents"] for data in batch], dim=0)
            geometry_key = "part_latents"
        else:
            geometry = torch.cat([data["part_surfaces"] for data in batch], dim=0)
            geometry_key = "part_surfaces"
        assert images.shape[0] == geometry.shape[0] == num_parts.sum() and 0 < images.shape[0] <= self.batch_size, \
            f"Batch size mismatch: {images.shape[0]} != {geometry.shape[0]} != {num_parts.sum()} (budget {self.batch_size})"

        out = {"images": images, geometry_key: geometry, "num_parts": num_parts}
        if all("images_full" in data for data in batch):
            images_full = torch.cat([data["images_full"] for data in batch], dim=0)
            if images_full.shape != images.shape:
                raise ValueError(
                    f"images_full shape must match images shape, got {images_full.shape} and {images.shape}"
                )
            out["images_full"] = images_full
        if all("camera_params" in data for data in batch):
            out["camera_params"] = torch.cat([data["camera_params"] for data in batch], dim=0)
            out["has_camera"] = torch.cat([data["has_camera"] for data in batch], dim=0)
            out["frame_time"] = torch.cat([data["frame_time"] for data in batch], dim=0)
        if all("visibility" in data for data in batch):
            out["visibility"] = torch.cat([data["visibility"] for data in batch], dim=0)
            out["visibility_valid"] = torch.cat([data["visibility_valid"] for data in batch], dim=0)
            out["observation_quality"] = torch.cat([data["observation_quality"] for data in batch], dim=0)
            out["non_border"] = torch.cat([data["non_border"] for data in batch], dim=0)
        if all("object_translation" in data for data in batch):
            out["object_translation"] = torch.cat([data["object_translation"] for data in batch], dim=0)
            out["object_quaternion_xyzw"] = torch.cat([data["object_quaternion_xyzw"] for data in batch], dim=0)
            if all("object_scale" in data for data in batch):
                out["object_scale"] = torch.cat([data["object_scale"] for data in batch], dim=0)
            out["object_pose_valid"] = torch.cat([data["object_pose_valid"] for data in batch], dim=0)
            if all("object_velocity_valid" in data for data in batch):
                out["object_linear_velocity"] = torch.cat([data["object_linear_velocity"] for data in batch], dim=0)
                out["object_angular_velocity"] = torch.cat([data["object_angular_velocity"] for data in batch], dim=0)
                out["object_velocity_valid"] = torch.cat([data["object_velocity_valid"] for data in batch], dim=0)
        if all("num_frames" in data and "num_spatial_parts" in data for data in batch):
            out["num_frames"] = torch.cat([data["num_frames"] for data in batch], dim=0)
            out["num_spatial_parts"] = torch.cat([data["num_spatial_parts"] for data in batch], dim=0)
        if all("motion_type_ids" in data for data in batch):
            out["motion_type_ids"] = torch.cat([data["motion_type_ids"] for data in batch], dim=0)
        if all("object_symmetry_ids" in data for data in batch):
            out["object_symmetry_ids"] = torch.cat(
                [data["object_symmetry_ids"] for data in batch], dim=0
            )
        if all("canonical_part_surfaces" in data for data in batch):
            out["canonical_part_surfaces"] = torch.cat(
                [data["canonical_part_surfaces"] for data in batch], dim=0
            )
            out["spatial_motion_type_ids"] = torch.cat(
                [data["spatial_motion_type_ids"] for data in batch], dim=0
            )
        if all("canonical_only" in data for data in batch):
            out["canonical_only"] = torch.stack(
                [data["canonical_only"] for data in batch], dim=0
            )
        return out
