from src.utils.typing_utils import *

import json
import random

import torch
from torchvision import transforms
from torchvision.transforms import functional as TVF
import numpy as np
from PIL import Image

from src.utils.data_utils import load_surface, load_surfaces
from src.datasets.packing import pack_configs

# --- Robust image loader for WebP/alpha ---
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
    surface_data = np.load(surface_path, allow_pickle=True).item()
    parts = surface_data.get('parts', None) if isinstance(surface_data, dict) else None
    if isinstance(parts, list) and len(parts) > 0:
        return len(parts)
    return 1


_PART_ALIGNED_FRAME_FIELDS = (
    "object_names",
    "motion_types",
    "visible_mask_paths",
    "amodal_mask_paths",
)

MOTION_TYPE_TO_ID = {"static": 0, "dynamic-rigid": 1, "dynamic-deformable": 2}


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

    names = frame.get("object_names")
    if isinstance(names, (list, tuple)) and len(names) != len(parts):
        # Some prepared manifests retain sequence-level names for objects whose
        # per-frame surfaces were omitted (typically static context such as a
        # floor). If configured name filtering selects exactly the parts present
        # in the surface file, align the metadata to that compact surface list.
        indices = _selected_part_indices(
            frame, include_name_prefixes, exclude_names, expected_parts=None
        )
        if len(indices) != len(parts):
            raise ValueError(
                "Cannot align filtered object_names with surface parts: "
                f"selected {len(indices)} of {len(names)} names, but the surface "
                f"contains {len(parts)} parts ({frame.get('surface_path', '<unknown>')})"
            )
        filtered_frame = dict(frame)
        for field in _PART_ALIGNED_FRAME_FIELDS:
            values = frame.get(field)
            if values is None:
                continue
            if not isinstance(values, (list, tuple)):
                raise ValueError(f"{field} must be a list aligned with object_names")
            if len(values) == len(names):
                filtered_frame[field] = [values[index] for index in indices]
            elif len(values) != len(parts):
                raise ValueError(
                    f"{field} has {len(values)} entries; expected either {len(names)} "
                    f"manifest entries or {len(parts)} stored surface parts"
                )
        return filtered_frame, surface_data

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
        and (
            "Physics/spatio-temporal grid expected" in str(exc)
            or "Cannot align filtered object_names with surface parts" in str(exc)
        )
    )


def _data_config_key(data_config: dict) -> str:
    if not data_config:
        return ""
    if "object_key" in data_config:
        return str(data_config["object_key"])
    if "frames" in data_config and len(data_config["frames"]) > 0:
        return str(data_config["frames"][0].get("surface_path", ""))
    return str(data_config.get("surface_path", ""))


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
        configured_num_spatial_parts = configs['dataset'].get('num_spatial_parts', None)
        self.num_spatial_parts = int(configured_num_spatial_parts) if configured_num_spatial_parts is not None else None
        configured_max_spatial_parts = configs['dataset'].get('max_num_spatial_parts', None)
        self.max_num_spatial_parts = int(configured_max_spatial_parts) if configured_max_spatial_parts is not None else None
        self.max_spatiotemporal_grid_retries = int(configs['dataset'].get('max_spatiotemporal_grid_retries', 64))
        self._bad_spatiotemporal_configs = set()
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
            motion_type_list = []
            for local_idx, fr in enumerate(chosen):
                surface_path = fr['surface_path']
                image_path = fr['image_path']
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
                    if self.spatiotemporal_grid and expected_parts == 1 and "object" in surface_data:
                        surface_data = _collapse_surface_to_object(surface_data)
                    fr, surface_data = _filter_frame_parts(
                        fr,
                        surface_data,
                        self.include_object_name_prefixes,
                        self.exclude_object_names,
                    )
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
                else:
                    part_surfaces.append(_extract_single_surface_array(surface_data, self.surface_num_points))
                    repeat_count = 1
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
                    for mask_path in mask_paths:
                        mask_image = Image.open(mask_path).convert("L")
                        if rotation_angle is not None:
                            mask_image = TVF.rotate(mask_image, rotation_angle, fill=0)
                        resized_image = pil_image.resize(self.image_size, Image.Resampling.BILINEAR)
                        mask_image = mask_image.resize(self.image_size, Image.Resampling.NEAREST)
                        bg = Image.new("RGB", resized_image.size, (255, 255, 255))
                        hard_mask = mask_image.point(lambda value: 255 if value > 127 else 0)
                        masked = Image.composite(resized_image, bg, hard_mask)
                        images_list.append(torch.from_numpy(np.asarray(masked, dtype=np.uint8).copy()))
                        if self.return_full_frame_conditioning:
                            images_full_list.append(full_image_tensor)
                else:
                    if self.spatiotemporal_grid:
                        images_list.extend([full_image_tensor] * repeat_count)
                        if self.return_full_frame_conditioning:
                            images_full_list.extend([full_image_tensor] * repeat_count)
                    else:
                        images_list.append(full_image_tensor)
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
            out = {"images": images}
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
            if self.spatiotemporal_grid:
                out["num_frames"] = torch.LongTensor([k])
                out["num_spatial_parts"] = torch.LongTensor([int(data_config.get('num_spatial_parts', self.num_spatial_parts or 1))])
            if images_full_list:
                out["images_full"] = torch.stack(images_full_list, dim=0)
            return out
        elif 'surface_path' in data_config:
            surface_path = data_config['surface_path']
            surface_data = np.load(surface_path, allow_pickle=True).item()
            # If parts is empty, the object is the only part
            part_surfaces = surface_data['parts'] if len(surface_data['parts']) > 0 else [surface_data['object']]
            if self.shuffle_parts:
                random.shuffle(part_surfaces)
            part_surfaces = load_surfaces(part_surfaces, num_pc=self.surface_num_points) # [N, P, 6]
            image_path = data_config['image_path']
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
                surface_data = np.load(surface_path, allow_pickle=True).item()
                part_surfaces.append(_extract_single_surface_array(surface_data, self.surface_num_points))
            part_surfaces = torch.stack(part_surfaces, dim=0) # [N, P, 6]
            image_path = data_config['image_path']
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
        if all("num_frames" in data and "num_spatial_parts" in data for data in batch):
            out["num_frames"] = torch.cat([data["num_frames"] for data in batch], dim=0)
            out["num_spatial_parts"] = torch.cat([data["num_spatial_parts"] for data in batch], dim=0)
        if all("motion_type_ids" in data for data in batch):
            out["motion_type_ids"] = torch.cat([data["motion_type_ids"] for data in batch], dim=0)
        return out
