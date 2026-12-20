import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")  # ignore all warnings
import diffusers.utils.logging as diffusion_logging
diffusion_logging.set_verbosity_error()  # ignore diffusers warnings

from src.utils.typing_utils import *

import argparse
import json
import logging
import time
import signal
import math
import gc
import random
import re
from datetime import timedelta
from contextlib import nullcontext
from packaging import version
from pathlib import Path

import trimesh
from PIL import Image
import numpy as np
import wandb
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as tF
import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger as get_accelerate_logger
from accelerate.utils import GradientAccumulationPlugin
from accelerate import (
    DataLoaderConfiguration, DeepSpeedPlugin,
    InitProcessGroupKwargs,
)
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3
)

from transformers import (
    BitImageProcessor,
    Dinov2Model,
)
from src.schedulers import RectifiedFlowScheduler
from src.models.autoencoders import TripoSGVAEModel
from src.models.transformers import PartFrameCrafterDiTModel
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline, FourDCrafterPipeline
from src.utils.inference_matrix_training import prepare_matrix_training
from src.utils.training_routes import resolve_df_modes
from src.utils.training_tracking import TrainingTracker
from src.utils.gradient_interference import probe_loss_gradients
from src.utils.inference_utils import resolve_mix_cutoff_steps

# Datasets: 3D parts and 4D frames (frames-as-parts)
from src.datasets.objaverse_part import (
    ObjaversePartDataset as ObjaversePartDataset3D,
    BatchedObjaversePartDataset as BatchedObjaversePartDataset3D,
    ObjaversePartDatasetOriginal as ObjaversePartDatasetOriginal,
    BatchedObjaversePartDatasetOriginal as BatchedObjaversePartDatasetOriginal,
)
from src.datasets.animated_frame import (
    ObjaversePartDataset as ObjaversePartDataset4D,
    BatchedObjaversePartDataset as BatchedObjaversePartDataset4D,
)
from src.datasets import (
    MultiEpochsDataLoader,
    yield_forever,
)
from src.datasets.local_cache import configure_dataset_cache, prefetch_data_configs, resolve_path
from src.utils.data_utils import get_colored_mesh_composition
from src.utils.train_utils import (
    MyEMAModel, 
    get_configs,
    get_optimizer,
    get_lr_scheduler,
    save_experiment_params,
    save_model_architecture,
)
from src.utils.render_utils import (
    render_views_around_mesh, 
    render_normal_views_around_mesh, 
    make_grid_for_images_or_videos,
    export_renderings
)
from src.utils.metric_utils import compute_cd_and_f_score_in_training
import copy
from src.models.attention_processor import (
    PartCrafterAttnProcessor,
    PartFrameCrafterAttnProcessor,
    TripoSGAttnProcessor2_0,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HUMOTO_PHYSICS_DATASET_JSON = os.environ.get(
    "HUMOTO_PHYSICS_DATASET_JSON",
    str(REPO_ROOT / "dataset_json" / "humoto.json"),
)


class ValidationSampleTimeout(RuntimeError):
    pass


class RepresentationAlignmentProjector(nn.Module):
    def __init__(
        self,
        block_ids: list[int],
        hidden_dim: int,
        target_dim: int,
        projector_hidden_dim: int = 1024,
    ):
        super().__init__()
        self.block_ids = [int(block_id) for block_id in block_ids]
        self.projectors = nn.ModuleDict({
            str(block_id): nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, projector_hidden_dim),
                nn.SiLU(),
                nn.Linear(projector_hidden_dim, target_dim),
            )
            for block_id in self.block_ids
        })

    def forward(self, features: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        projected: dict[int, torch.Tensor] = {}
        for block_id in self.block_ids:
            feature = features.get(block_id)
            if feature is None:
                continue
            projected[block_id] = self.projectors[str(block_id)](feature.float())
        return projected


def _checkpoint_aux_head_path(
    pretrained_root: Optional[str],
    pretrained_ckpt: Optional[int],
    filename: str,
) -> Optional[str]:
    if pretrained_root is None or pretrained_ckpt is None:
        return None
    root = os.path.abspath(pretrained_root)
    ckpt_name = f"{int(pretrained_ckpt):06d}"
    candidates = [
        os.path.join(root, "checkpoints", ckpt_name, filename),
        os.path.join(root, ckpt_name, filename),
        os.path.join(root, filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _load_aux_head_state_if_available(
    head: Optional[nn.Module],
    path: Optional[str],
    name: str,
    logger,
) -> None:
    if head is None or path is None:
        return
    if not os.path.isfile(path):
        logger.info(f"{name} auxiliary init path does not exist, keeping random init: {path}\n")
        return
    state = torch.load(path, map_location="cpu")
    head.load_state_dict(state)
    logger.info(f"Initialized {name} auxiliary head from {path}\n")


def _temporal_grid_pairs(
    num_parts: torch.Tensor,
    num_frames: torch.Tensor | None,
    num_spatial_parts: torch.Tensor | None,
    *,
    fallback_consecutive: bool,
    skip_first_spatial_parts: int = 0,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], int]:
    pairs: list[tuple[int, int]] = []
    triples: list[tuple[int, int, int]] = []
    valid_objects = 0
    ptr = 0
    counts = [int(v) for v in num_parts.detach().cpu().tolist()]
    frame_counts = [int(v) for v in num_frames.detach().cpu().tolist()] if num_frames is not None else []
    spatial_counts = [int(v) for v in num_spatial_parts.detach().cpu().tolist()] if num_spatial_parts is not None else []

    for obj_idx, count in enumerate(counts):
        if count <= 1:
            ptr += count
            continue
        frames = frame_counts[obj_idx] if obj_idx < len(frame_counts) else 0
        spatial = spatial_counts[obj_idx] if obj_idx < len(spatial_counts) else 0
        if frames > 1 and spatial > 0 and frames * spatial == count:
            first_spatial = min(max(int(skip_first_spatial_parts), 0), spatial)
            if first_spatial < spatial:
                valid_objects += 1
            for spatial_idx in range(first_spatial, spatial):
                seq = [ptr + frame_idx * spatial + spatial_idx for frame_idx in range(frames)]
                pairs.extend((seq[i], seq[i + 1]) for i in range(len(seq) - 1))
                triples.extend((seq[i], seq[i + 1], seq[i + 2]) for i in range(len(seq) - 2))
        elif fallback_consecutive:
            start = ptr + min(max(int(skip_first_spatial_parts), 0), count)
            if start < ptr + count:
                valid_objects += 1
            seq = list(range(start, ptr + count))
            pairs.extend((seq[i], seq[i + 1]) for i in range(len(seq) - 1))
            triples.extend((seq[i], seq[i + 1], seq[i + 2]) for i in range(len(seq) - 2))
        ptr += count

    return pairs, triples, valid_objects


def _compute_representation_alignment_loss(
    projected_features: dict[int, torch.Tensor],
    target_latents: torch.Tensor,
    num_parts: torch.Tensor,
    num_frames: torch.Tensor | None,
    num_spatial_parts: torch.Tensor | None,
    sigmas: torch.Tensor,
    *,
    direct_weight: float,
    relational_weight: float,
    sigma_power: float,
    max_sigma: Optional[float],
    fallback_consecutive: bool,
    skip_first_spatial_parts: int = 0,
    return_loss_components: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if projected_features:
        ref = next(iter(projected_features.values()))
        zero = ref.sum() * 0.0
    else:
        zero = target_latents.sum() * 0.0
    terms = {
        "direct": zero.detach(),
        "relational": zero.detach(),
        "weight": zero.detach(),
        "pairs": torch.tensor(0, device=target_latents.device, dtype=torch.long),
        "blocks": torch.tensor(len(projected_features), device=target_latents.device, dtype=torch.long),
    }
    if return_loss_components:
        terms.update(weighted_direct=zero, weighted_relational=zero)
    if not projected_features or (direct_weight <= 0.0 and relational_weight <= 0.0):
        return zero, terms

    target = tF.normalize(target_latents.detach().float().mean(dim=1), dim=-1, eps=1e-6)
    sigma_flat = sigmas.reshape(sigmas.shape[0], -1).float().mean(dim=1)
    sample_weight = (1.0 / (1.0 + sigma_flat.pow(2))).pow(float(sigma_power))
    if max_sigma is not None and float(max_sigma) > 0.0:
        sample_weight = sample_weight * (sigma_flat <= float(max_sigma)).to(sample_weight.dtype)
    terms["weight"] = sample_weight.mean().detach()

    pairs, _, _ = _temporal_grid_pairs(
        num_parts,
        num_frames,
        num_spatial_parts,
        fallback_consecutive=fallback_consecutive,
        skip_first_spatial_parts=skip_first_spatial_parts,
    )
    terms["pairs"] = torch.tensor(len(pairs), device=target_latents.device, dtype=torch.long)
    pair_idx = None
    if pairs:
        pair_idx = torch.tensor(pairs, device=target_latents.device, dtype=torch.long)

    direct_losses = []
    relational_losses = []
    for feature in projected_features.values():
        pred = tF.normalize(feature.float(), dim=-1, eps=1e-6)
        if pred.shape != target.shape:
            raise ValueError(
                f"representation alignment projected feature shape {tuple(pred.shape)} "
                f"does not match target shape {tuple(target.shape)}"
            )
        if direct_weight > 0.0:
            per_item = 1.0 - (pred * target).sum(dim=-1)
            denom = sample_weight.sum().clamp_min(1e-6)
            direct_losses.append((per_item * sample_weight).sum() / denom)
        if relational_weight > 0.0 and pair_idx is not None:
            src_idx, dst_idx = pair_idx[:, 0], pair_idx[:, 1]
            pred_sim = (pred[src_idx] * pred[dst_idx]).sum(dim=-1)
            target_sim = (target[src_idx] * target[dst_idx]).sum(dim=-1)
            pair_weight = 0.5 * (sample_weight[src_idx] + sample_weight[dst_idx])
            denom = pair_weight.sum().clamp_min(1e-6)
            relational_losses.append(((pred_sim - target_sim).pow(2) * pair_weight).sum() / denom)

    direct_loss = torch.stack(direct_losses).mean() if direct_losses else zero
    relational_loss = torch.stack(relational_losses).mean() if relational_losses else zero
    total = float(direct_weight) * direct_loss + float(relational_weight) * relational_loss
    if return_loss_components:
        terms.update(
            weighted_direct=float(direct_weight) * direct_loss,
            weighted_relational=float(relational_weight) * relational_loss,
        )
    terms["direct"] = direct_loss.detach()
    terms["relational"] = relational_loss.detach()
    return total, terms


def main():
    PROJECT_NAME = "COM4D_1"

    parser = argparse.ArgumentParser(
        description="Train a diffusion model for 3D object generation",
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the config file"
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Tag that refers to the current experiment"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Path to the output directory"
    )
    parser.add_argument(
        "--resume_from_iter",
        type=int,
        default=None,
        help="The iteration to load the checkpoint from"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for the PRNG"
    )
    parser.add_argument(
        "--offline_wandb",
        action="store_true",
        help="Use offline WandB for experiment tracking"
    )

    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="The max iteration step for training"
    )
    parser.add_argument(
        "--max_val_steps",
        type=int,
        default=2,
        help="The max iteration step for validation"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="The number of processed spawned by the batch provider"
    )
    parser.add_argument(
        "--pin_memory",
        action="store_true",
        help="Pin memory for the data loader"
    )
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=2,
        help="Number of batches each DataLoader worker prefetches. Only used when num_workers > 0."
    )
    parser.add_argument(
        "--persistent_workers",
        action="store_true",
        help="Keep DataLoader workers alive across epochs. MultiEpochsDataLoader already keeps one iterator alive, but this makes the intent explicit."
    )
    parser.add_argument(
        "--dataset_cache_root",
        type=str,
        default=None,
        help="Optional local cache root for dataset files."
    )
    parser.add_argument(
        "--dataset_source_root",
        type=str,
        default=os.environ.get(
            "COM4D_DATASET_SOURCE_ROOT",
            str(REPO_ROOT.parent / "datasets"),
        ),
        help="Dataset source root mirrored under --dataset_cache_root."
    )
    parser.add_argument(
        "--dataset_cache_prefetch_window",
        type=int,
        default=16,
        help="Number of upcoming dataset entries to stage in background per DataLoader worker."
    )
    parser.add_argument(
        "--dataset_cache_prefetch_workers",
        type=int,
        default=2,
        help="Background copy threads per DataLoader worker for local dataset staging."
    )
    parser.add_argument(
        "--dataset_cache_max_gb",
        type=float,
        default=300.0,
        help="Approximate local cache size cap. Set 0 to disable cache eviction."
    )

    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Use EMA model for training"
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        help="Scale lr with total batch size (base batch size: 256)"
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.,
        help="Max gradient norm for gradient clipping"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass"
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Type of mixed precision training"
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help="Enable TF32 for faster training on Ampere GPUs"
    )

    parser.add_argument(
        "--val_guidance_scales",
        type=str,
        default="7.0",
        help="Comma-separated CFG scale(s) used for validation, e.g. 7.0 or 3.0,5.0,7.0"
    )
    parser.add_argument(
        "--val_only_rank0",
        action="store_true",
        help="Run validation only on the main process and make other ranks wait"
    )

    parser.add_argument(
        "--use_deepspeed",
        action="store_true",
        help="Use DeepSpeed for training"
    )
    parser.add_argument(
        "--zero_stage",
        type=int,
        default=1,
        choices=[1, 2, 3],  # https://huggingface.co/docs/accelerate/usage_guides/deepspeed
        help="ZeRO stage type for DeepSpeed"
    )

    parser.add_argument(
        "--from_scratch",
        action="store_true",
        help="Train from scratch"
    )
    parser.add_argument(
        "--load_pretrained_model",
        type=str,
        default=None,
        help="Tag of a pretrained PartFrameCrafterDiTModel in this project"
    )
    parser.add_argument(
        "--load_pretrained_model_ckpt",
        type=int,
        default=-1,
        help="Iteration of the pretrained PartFrameCrafterDiTModel checkpoint"
    )
    # Parse the arguments
    args, extras = parser.parse_known_args()
    if args.load_pretrained_model_ckpt is not None and args.load_pretrained_model_ckpt < 0:
        args.load_pretrained_model_ckpt = None
    # Parse the config file
    configs = get_configs(args.config, extras)  # change yaml configs by `extras`
    dataset_cache_enabled = args.dataset_cache_root is not None
    configure_dataset_cache(
        args.dataset_source_root,
        args.dataset_cache_root,
        enabled=dataset_cache_enabled,
        prefetch_window=args.dataset_cache_prefetch_window,
        prefetch_workers=args.dataset_cache_prefetch_workers,
        max_cache_gb=args.dataset_cache_max_gb,
    )
    configs["dataset_cache"] = {
        "enabled": dataset_cache_enabled,
        "source_root": args.dataset_source_root,
        "cache_root": args.dataset_cache_root,
        "prefetch_window": args.dataset_cache_prefetch_window if dataset_cache_enabled else 0,
        "prefetch_workers": args.dataset_cache_prefetch_workers,
        "max_gb": args.dataset_cache_max_gb,
    }

    if isinstance(args.val_guidance_scales, str):
        args.val_guidance_scales = [
            float(x.strip())
            for x in args.val_guidance_scales.split(",")
            if x.strip()
        ]
    else:
        args.val_guidance_scales = [float(x) for x in args.val_guidance_scales]
    if args.max_val_steps > 0: 
        # If enable validation, the max_val_steps must be a multiple of nrow
        # Always keep validation batchsize 1
        divider = configs["val"]["nrow"]
        args.max_val_steps = max(args.max_val_steps, divider)
        if args.max_val_steps % divider != 0:
            args.max_val_steps = (args.max_val_steps // divider + 1) * divider

    # Create an experiment directory using the `tag`
    if args.tag is None:
        args.tag = time.strftime("%Y%m%d_%H_%M_%S")
        
    exp_dir = os.path.join(args.output_dir, args.tag)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    eval_dir = os.path.join(exp_dir, "evaluations")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    # Initialize the logger
    logging.basicConfig(
        format="%(asctime)s - %(message)s",
        datefmt="%Y/%m/%d %H:%M:%S",
        level=logging.INFO
    )
    logger = get_accelerate_logger(__name__, log_level="INFO")
    file_handler = logging.FileHandler(os.path.join(exp_dir, "log.txt"))  # output to file
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s - %(message)s",
        datefmt="%Y/%m/%d %H:%M:%S"
    ))
    logger.logger.addHandler(file_handler)
    logger.logger.propagate = True  # propagate to the root logger (console)

    # Set DeepSpeed config
    if args.use_deepspeed:
        deepspeed_plugin = DeepSpeedPlugin(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_clipping=args.max_grad_norm,
            zero_stage=int(args.zero_stage),
            offload_optimizer_device="cpu",  # hard-coded here, TODO: make it configurable
        )
    else:
        deepspeed_plugin = None

    # Initialize the accelerator
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    ddp_timeout_minutes = int(os.environ.get("COM4D_DDP_TIMEOUT_MINUTES", "180"))
    process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=ddp_timeout_minutes))
    accelerator = Accelerator(
        project_dir=exp_dir,
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=args.gradient_accumulation_steps, sync_with_dataloader=False,
        ),
        mixed_precision=args.mixed_precision,
        split_batches=False,  # batch size per GPU
        dataloader_config=DataLoaderConfiguration(non_blocking=args.pin_memory),
        deepspeed_plugin=deepspeed_plugin,
        kwargs_handlers=[process_group_kwargs],
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(accelerator.local_process_index)
    logger.info(f"Accelerator state:\n{accelerator.state}\n")
    logger.info(
        f"Distributed process group timeout: [{ddp_timeout_minutes}] minutes\n"
    )

    # Set the random seed
    if args.seed >= 0:
        accelerate.utils.set_seed(args.seed)
        logger.info(f"You have chosen to seed([{args.seed}]) the experiment [{args.tag}]\n")

    # Enable TF32 for faster training on Ampere GPUs
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Build two dataset configs by overriding the 'dataset' key
    cfgs_3d = copy.deepcopy(configs)
    cfgs_4d = copy.deepcopy(configs)
    cfgs_physics = None
    if 'dataset_3d' in configs:
        cfgs_3d['dataset'] = copy.deepcopy(configs['dataset_3d'])
    if 'dataset_4d' in configs:
        cfgs_4d['dataset'] = copy.deepcopy(configs['dataset_4d'])

    def _train_config_list(value):
        """Normalize OmegaConf/list/comma-delimited source settings."""
        if value is None:
            return []
        if isinstance(value, (list, tuple, ListConfig)):
            return list(value)
        text = str(value).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        if "," in text:
            return [item.strip() for item in text.split(",") if item.strip()]
        return [text]

    # Optional independently weighted 4D sources. Without these settings the
    # historical dataset_4d.config behavior is preserved exactly.
    dataset_4d_specs = []
    dataset_4d_jsons = _train_config_list(configs["train"].get("dataset_4d_jsons", None))
    dataset_4d_training_ratios = _train_config_list(
        configs["train"].get("dataset_4d_training_ratios", None)
    )
    if dataset_4d_jsons:
        dataset_4d_probs = _train_config_list(configs["train"].get("dataset_4d_probs", None))
        if dataset_4d_probs:
            dataset_4d_probs = [float(prob) for prob in dataset_4d_probs]
            if len(dataset_4d_probs) != len(dataset_4d_jsons):
                raise ValueError(
                    "train.dataset_4d_probs must have the same length as "
                    "train.dataset_4d_jsons."
                )
        else:
            dataset_4d_probs = [1.0 / len(dataset_4d_jsons)] * len(dataset_4d_jsons)
        dataset_4d_prob_sum = float(sum(dataset_4d_probs))
        if dataset_4d_prob_sum <= 0.0 or any(prob < 0.0 for prob in dataset_4d_probs):
            raise ValueError("train.dataset_4d_probs must be non-negative and sum to a positive value.")
        dataset_4d_probs = [prob / dataset_4d_prob_sum for prob in dataset_4d_probs]
        if dataset_4d_training_ratios:
            if len(dataset_4d_training_ratios) != len(dataset_4d_jsons):
                raise ValueError(
                    "train.dataset_4d_training_ratios must have the same length as "
                    "train.dataset_4d_jsons."
                )
            dataset_4d_training_ratios = [float(ratio) for ratio in dataset_4d_training_ratios]
            if any(not 0.0 <= ratio <= 1.0 for ratio in dataset_4d_training_ratios):
                raise ValueError("train.dataset_4d_training_ratios values must be in [0, 1].")
        else:
            dataset_4d_training_ratios = [
                float(cfgs_4d["dataset"].get("training_ratio", 0.9))
            ] * len(dataset_4d_jsons)
        for dataset_json, source_prob, source_training_ratio in zip(
            dataset_4d_jsons, dataset_4d_probs, dataset_4d_training_ratios
        ):
            dataset_path = Path(str(dataset_json)).expanduser()
            if not dataset_path.is_file():
                raise FileNotFoundError(
                    f"4D dataset JSON does not exist: {dataset_path}. "
                    "Set train.dataset_4d_jsons to existing manifest files."
                )
            source_cfgs_4d = copy.deepcopy(cfgs_4d)
            source_cfgs_4d["dataset"]["config"] = [str(dataset_path)]
            source_cfgs_4d["dataset"]["training_ratio"] = source_training_ratio
            dataset_4d_specs.append({
                "path": str(dataset_path),
                "prob": float(source_prob),
                "training_ratio": source_training_ratio,
                "configs": source_cfgs_4d,
            })
    else:
        if dataset_4d_training_ratios:
            raise ValueError(
                "train.dataset_4d_training_ratios requires train.dataset_4d_jsons."
            )
        dataset_4d_specs.append({
            "path": "combined",
            "prob": 1.0,
            "training_ratio": float(cfgs_4d["dataset"].get("training_ratio", 0.9)),
            "configs": cfgs_4d,
        })
    physics_dataset_specs = []
    if 'dataset_physics' in configs:
        cfgs_physics = copy.deepcopy(configs)
        cfgs_physics['dataset'] = copy.deepcopy(configs['dataset_physics'])

        def _config_list(value):
            if value is None:
                return []
            if isinstance(value, (list, tuple, ListConfig)):
                return list(value)
            text = str(value).strip()
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1]
            if "," in text:
                return [item.strip() for item in text.split(",") if item.strip()]
            return [text]

        physics_dataset_jsons = _config_list(configs["train"].get("physics_dataset_jsons", None))
        if not physics_dataset_jsons:
            physics_dataset_jsons = _config_list(configs["train"].get("physics_dataset_json", HUMOTO_PHYSICS_DATASET_JSON))
        def _optional_int(value):
            if value is None:
                return None
            text = str(value).strip().lower()
            if text in {"", "none", "null", "auto"}:
                return None
            return int(value)

        def _bool_value(value):
            if isinstance(value, bool):
                return value
            text = str(value).strip().lower()
            if text in {"1", "true", "yes", "y", "on"}:
                return True
            if text in {"0", "false", "no", "n", "off"}:
                return False
            raise ValueError(f"Expected a boolean value, got {value!r}")

        physics_dataset_num_spatial_parts = _config_list(configs["train"].get("physics_dataset_num_spatial_parts", None))
        if physics_dataset_num_spatial_parts:
            physics_dataset_num_spatial_parts = [_optional_int(num_parts) for num_parts in physics_dataset_num_spatial_parts]
            if len(physics_dataset_num_spatial_parts) != len(physics_dataset_jsons):
                raise ValueError(
                    "train.physics_dataset_num_spatial_parts must have the same length as "
                    "train.physics_dataset_jsons."
                )
        else:
            physics_dataset_num_spatial_parts = [cfgs_physics['dataset'].get('num_spatial_parts', None)] * len(physics_dataset_jsons)

        physics_dataset_spatiotemporal_grid = _config_list(configs["train"].get("physics_dataset_spatiotemporal_grid", None))

        def _per_source_optional_ints(key, default):
            values = _config_list(configs["train"].get(key, None))
            if values:
                values = [_optional_int(value) for value in values]
                if len(values) != len(physics_dataset_jsons):
                    raise ValueError(
                        f"train.{key} must have the same length as train.physics_dataset_jsons."
                    )
                return values
            return [default] * len(physics_dataset_jsons)

        physics_dataset_min_num_frames = _per_source_optional_ints(
            "physics_dataset_min_num_frames",
            cfgs_physics["dataset"].get("min_num_frames", None),
        )
        physics_dataset_max_num_frames = _per_source_optional_ints(
            "physics_dataset_max_num_frames",
            cfgs_physics["dataset"].get("max_num_frames", None),
        )

        def _per_source_string_lists(key, default):
            configured = configs["train"].get(key, None)
            if configured is None:
                return [list(default)] * len(physics_dataset_jsons)
            values = list(configured)
            if len(values) != len(physics_dataset_jsons):
                raise ValueError(
                    f"train.{key} must have the same length as train.physics_dataset_jsons."
                )
            normalized = []
            for value in values:
                if value is None:
                    normalized.append([])
                elif isinstance(value, (list, tuple, ListConfig)):
                    normalized.append([str(item) for item in value])
                else:
                    normalized.append([str(value)])
            return normalized

        physics_dataset_include_name_prefixes = _per_source_string_lists(
            "physics_dataset_include_object_name_prefixes",
            cfgs_physics["dataset"].get("include_object_name_prefixes", []),
        )
        physics_dataset_exclude_names = _per_source_string_lists(
            "physics_dataset_exclude_object_names",
            cfgs_physics["dataset"].get("exclude_object_names", []),
        )
        def _per_source_optional_bools(key, default):
            values = _config_list(configs["train"].get(key, None))
            if values:
                values = [_bool_value(value) if value is not None else None for value in values]
                if len(values) != len(physics_dataset_jsons):
                    raise ValueError(
                        f"train.{key} must have the same length as train.physics_dataset_jsons."
                    )
                return values
            return [default] * len(physics_dataset_jsons)

        def _per_source_optional_strings(key, default):
            values = _config_list(configs["train"].get(key, None))
            if values:
                values = [None if value is None else str(value) for value in values]
                if len(values) != len(physics_dataset_jsons):
                    raise ValueError(
                        f"train.{key} must have the same length as train.physics_dataset_jsons."
                    )
                return values
            return [default] * len(physics_dataset_jsons)

        physics_dataset_use_object_mask_conditioning = _per_source_optional_bools(
            "physics_dataset_use_object_mask_conditioning",
            cfgs_physics["dataset"].get("use_object_mask_conditioning", False),
        )
        physics_dataset_return_full_frame_conditioning = _per_source_optional_bools(
            "physics_dataset_return_full_frame_conditioning",
            cfgs_physics["dataset"].get("return_full_frame_conditioning", False),
        )
        physics_dataset_object_mask_conditioning_source = _per_source_optional_strings(
            "physics_dataset_object_mask_conditioning_source",
            cfgs_physics["dataset"].get("object_mask_conditioning_source", "visible"),
        )
        physics_dataset_object_mask_conditioning_static_mode = _per_source_optional_strings(
            "physics_dataset_object_mask_conditioning_static_mode",
            cfgs_physics["dataset"].get("object_mask_conditioning_static_mode", "mask"),
        )
        physics_dataset_surface_num_points = _config_list(
            configs["train"].get("physics_dataset_surface_num_points", None)
        )
        if physics_dataset_surface_num_points:
            physics_dataset_surface_num_points = [int(value) for value in physics_dataset_surface_num_points]
            if len(physics_dataset_surface_num_points) != len(physics_dataset_jsons):
                raise ValueError(
                    "train.physics_dataset_surface_num_points must have the same length as "
                    "train.physics_dataset_jsons."
                )
        else:
            physics_dataset_surface_num_points = [
                cfgs_physics['dataset'].get(
                    'surface_num_points',
                    configs["train"].get("surface_num_points", 204800),
                )
            ] * len(physics_dataset_jsons)
        if physics_dataset_spatiotemporal_grid:
            physics_dataset_spatiotemporal_grid = [_bool_value(value) for value in physics_dataset_spatiotemporal_grid]
            if len(physics_dataset_spatiotemporal_grid) != len(physics_dataset_jsons):
                raise ValueError(
                    "train.physics_dataset_spatiotemporal_grid must have the same length as "
                    "train.physics_dataset_jsons."
                )
        else:
            physics_dataset_spatiotemporal_grid = [True] * len(physics_dataset_jsons)

        physics_dataset_probs = _config_list(configs["train"].get("physics_dataset_probs", None))
        if physics_dataset_probs:
            physics_dataset_probs = [float(prob) for prob in physics_dataset_probs]
            if len(physics_dataset_probs) != len(physics_dataset_jsons):
                raise ValueError(
                    "train.physics_dataset_probs must have the same length as "
                    "train.physics_dataset_jsons."
                )
        else:
            physics_dataset_probs = [1.0 / len(physics_dataset_jsons)] * len(physics_dataset_jsons)
        prob_sum = float(sum(physics_dataset_probs))
        if prob_sum <= 0.0:
            raise ValueError("train.physics_dataset_probs must sum to a positive value.")
        physics_dataset_probs = [float(prob) / prob_sum for prob in physics_dataset_probs]

        for source_idx, (
            physics_dataset_json,
            source_prob,
            source_surface_num_points,
            source_num_spatial_parts,
            source_spatiotemporal_grid,
            source_include_name_prefixes,
            source_exclude_names,
            source_min_num_frames,
            source_max_num_frames,
            source_use_object_mask_conditioning,
            source_return_full_frame_conditioning,
            source_object_mask_conditioning_source,
            source_object_mask_conditioning_static_mode,
        ) in enumerate(
            zip(
                physics_dataset_jsons,
                physics_dataset_probs,
                physics_dataset_surface_num_points,
                physics_dataset_num_spatial_parts,
                physics_dataset_spatiotemporal_grid,
                physics_dataset_include_name_prefixes,
                physics_dataset_exclude_names,
                physics_dataset_min_num_frames,
                physics_dataset_max_num_frames,
                physics_dataset_use_object_mask_conditioning,
                physics_dataset_return_full_frame_conditioning,
                physics_dataset_object_mask_conditioning_source,
                physics_dataset_object_mask_conditioning_static_mode,
            )
        ):
            physics_dataset_path = Path(str(physics_dataset_json)).expanduser()
            if not physics_dataset_path.is_file():
                raise FileNotFoundError(
                    f"Physics dataset JSON does not exist: {physics_dataset_path}. "
                    "Set train.physics_dataset_json or train.physics_dataset_jsons to existing dataset_json/*.json files."
                )
            source_cfgs_physics = copy.deepcopy(cfgs_physics)
            source_cfgs_physics['dataset']['surface_num_points'] = int(source_surface_num_points)
            source_cfgs_physics['dataset']['config'] = [str(physics_dataset_path)]
            source_cfgs_physics['dataset']['spatiotemporal_grid'] = bool(source_spatiotemporal_grid)
            source_cfgs_physics['dataset']['include_object_name_prefixes'] = source_include_name_prefixes
            source_cfgs_physics['dataset']['exclude_object_names'] = source_exclude_names
            source_cfgs_physics['dataset']['use_object_mask_conditioning'] = bool(source_use_object_mask_conditioning)
            source_cfgs_physics['dataset']['return_full_frame_conditioning'] = bool(source_return_full_frame_conditioning)
            if source_object_mask_conditioning_source is not None:
                source_cfgs_physics['dataset']['object_mask_conditioning_source'] = source_object_mask_conditioning_source
            if source_object_mask_conditioning_static_mode is not None:
                source_cfgs_physics['dataset']['object_mask_conditioning_static_mode'] = source_object_mask_conditioning_static_mode
            if source_min_num_frames is not None:
                source_cfgs_physics['dataset']['min_num_frames'] = int(source_min_num_frames)
            if source_max_num_frames is not None:
                source_cfgs_physics['dataset']['max_num_frames'] = int(source_max_num_frames)
            if source_spatiotemporal_grid:
                if source_num_spatial_parts is not None:
                    source_cfgs_physics['dataset']['num_spatial_parts'] = int(source_num_spatial_parts)
                else:
                    source_cfgs_physics['dataset'].pop('num_spatial_parts', None)
            else:
                source_cfgs_physics['dataset'].pop('num_spatial_parts', None)
            physics_dataset_specs.append(
                {
                    "index": source_idx,
                    "path": str(physics_dataset_path),
                    "prob": float(source_prob),
                    "spatiotemporal_grid": bool(source_spatiotemporal_grid),
                    "num_spatial_parts": source_num_spatial_parts,
                    "configs": source_cfgs_physics,
                    "surface_num_points": int(source_surface_num_points),
                    "min_num_frames": source_min_num_frames,
                    "max_num_frames": source_max_num_frames,
                    "use_object_mask_conditioning": bool(source_use_object_mask_conditioning),
                    "return_full_frame_conditioning": bool(source_return_full_frame_conditioning),
                    "object_mask_conditioning_source": source_object_mask_conditioning_source,
                    "object_mask_conditioning_static_mode": source_object_mask_conditioning_static_mode,
                }
            )

    loader_kwargs = {}
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = args.persistent_workers

    def prewarm_dataset_cache_streams(streams: list[tuple[str, torch.utils.data.Dataset]]) -> dict[str, int]:
        if not accelerator.is_main_process or not dataset_cache_enabled or args.dataset_cache_prefetch_window <= 0:
            return {}
        entries_per_stream = configs["train"]["batch_size_per_gpu"] + args.dataset_cache_prefetch_window
        prewarmed: dict[str, int] = {}
        for name, dataset in streams:
            data_configs = getattr(dataset, "data_configs", None)
            if not data_configs:
                continue
            count = min(len(data_configs), entries_per_stream)
            prefetch_data_configs(data_configs, 0, count)
            prewarmed[name] = count
        return prewarmed

    # Train/Val: 3D
    train_dataset_3d = BatchedObjaversePartDataset3D(
        configs=cfgs_3d,
        batch_size=configs["train"]["batch_size_per_gpu"],
        is_main_process=accelerator.is_main_process,
        shuffle=True,
        training=True,
    )
    val_dataset_3d = ObjaversePartDataset3D(
        configs=cfgs_3d,
        training=False
    )
    train_loader_3d = MultiEpochsDataLoader(
        train_dataset_3d,
        batch_size=configs["train"]["batch_size_per_gpu"],
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=args.pin_memory,
        collate_fn=train_dataset_3d.collate_fn,
        **loader_kwargs,
    )
    val_loader_3d = MultiEpochsDataLoader(
        val_dataset_3d,
        batch_size=configs["val"]["batch_size_per_gpu"],
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=args.pin_memory,
        **loader_kwargs,
    )
    random_val_loader_3d = MultiEpochsDataLoader(
        val_dataset_3d,
        batch_size=configs["val"]["batch_size_per_gpu"],
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=args.pin_memory,
        **loader_kwargs,
    )

    # Train/Val: 4D (frames as parts)
    train_datasets_4d = []
    train_loaders_4d = []
    for spec in dataset_4d_specs:
        source_dataset_4d = BatchedObjaversePartDataset4D(
            configs=spec["configs"],
            batch_size=configs["train"]["batch_size_per_gpu"],
            is_main_process=accelerator.is_main_process,
            shuffle=True,
            training=True,
        )
        source_loader_4d = MultiEpochsDataLoader(
            source_dataset_4d,
            batch_size=configs["train"]["batch_size_per_gpu"],
            num_workers=args.num_workers,
            drop_last=True,
            pin_memory=args.pin_memory,
            collate_fn=source_dataset_4d.collate_fn,
            **loader_kwargs,
        )
        if len(source_dataset_4d) == 0 or len(source_loader_4d) == 0:
            raise RuntimeError(
                "Weighted 4D data mixing produced an empty source. "
                f"source={spec['path']}. Check its manifest and batch-size settings."
            )
        train_datasets_4d.append(source_dataset_4d)
        train_loaders_4d.append(source_loader_4d)
    train_dataset_4d = train_datasets_4d[0]
    train_loader_4d = train_loaders_4d[0]
    val_dataset_4d = ObjaversePartDataset4D(
        configs=cfgs_4d,
        training=False
    )
    val_loader_4d = MultiEpochsDataLoader(
        val_dataset_4d,
        batch_size=configs["val"]["batch_size_per_gpu"],
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=args.pin_memory,
        **loader_kwargs,
    )
    random_val_loader_4d = MultiEpochsDataLoader(
        val_dataset_4d,
        batch_size=configs["val"]["batch_size_per_gpu"],
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=args.pin_memory,
        **loader_kwargs,
    )

    train_dataset_physics = None
    train_loader_physics = None
    train_datasets_physics = []
    train_loaders_physics = []
    physics_data_prob = float(configs["train"].get("physics_data_prob", 0.0))
    if physics_dataset_specs and physics_data_prob > 0.0:
        for spec in physics_dataset_specs:
            train_dataset_physics_source = BatchedObjaversePartDataset4D(
                configs=spec["configs"],
                batch_size=configs["train"]["batch_size_per_gpu"],
                is_main_process=accelerator.is_main_process,
                shuffle=True,
                training=True,
            )
            train_loader_physics_source = MultiEpochsDataLoader(
                train_dataset_physics_source,
                batch_size=configs["train"]["batch_size_per_gpu"],
                num_workers=args.num_workers,
                drop_last=True,
                pin_memory=args.pin_memory,
                collate_fn=train_dataset_physics_source.collate_fn,
                **loader_kwargs,
            )
            if len(train_dataset_physics_source) == 0 or len(train_loader_physics_source) == 0:
                raise RuntimeError(
                    "Physics data mixing is enabled, but a batched physics dataset is empty. "
                    f"source={spec['path']}. Generate more physics sequences, lower "
                    "train.batch_size_per_gpu, or lower dataset_physics.min_num_parts/max_num_parts."
                )
            train_datasets_physics.append(train_dataset_physics_source)
            train_loaders_physics.append(train_loader_physics_source)
        train_dataset_physics = train_datasets_physics[0] if train_datasets_physics else None
        train_loader_physics = train_loaders_physics[0] if train_loaders_physics else None

    objaverse_dataset_configs = copy.deepcopy(configs)
    objaverse_dataset_configs['dataset'] = configs['dataset_objaverse']
    objaverse_dataset = BatchedObjaversePartDatasetOriginal(
        configs=objaverse_dataset_configs,
        batch_size=configs["train"]["batch_size_per_gpu"],
        is_main_process=accelerator.is_main_process,
        shuffle=False,
        training=True,
    )
    objaverse_train_loader = MultiEpochsDataLoader(
        objaverse_dataset,
        batch_size=configs["train"]["batch_size_per_gpu"],
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=args.pin_memory,
        collate_fn=objaverse_dataset.collate_fn,
        **loader_kwargs,
    )

    cache_prewarm_streams = [
        ("3d", train_dataset_3d),
        ("objaverse", objaverse_dataset),
    ]
    for spec, dataset in zip(dataset_4d_specs, train_datasets_4d):
        cache_prewarm_streams.append((f"4d:{Path(spec['path']).stem}", dataset))
    for spec, dataset in zip(physics_dataset_specs, train_datasets_physics):
        cache_prewarm_streams.append((f"physics:{Path(spec['path']).stem}", dataset))
    cache_prewarmed = prewarm_dataset_cache_streams(cache_prewarm_streams)

    logger.info(
        f"Loaded 3D [{len(train_dataset_3d)}] train / [{len(val_dataset_3d)}] val; "
        f"4D [{sum(len(dataset) for dataset in train_datasets_4d)}] train / [{len(val_dataset_4d)}] val; "
        f"Physics [{sum(len(dataset) for dataset in train_datasets_physics)}] train; "
        f"Objaverse [{len(objaverse_dataset)}] train\n"
    )
    if accelerator.is_main_process:
        source_summary_4d = [
            f"{Path(spec['path']).name}:{spec['prob']:.3f}:train_ratio={spec['training_ratio']:.3f}:len={len(dataset)}"
            for spec, dataset in zip(dataset_4d_specs, train_datasets_4d)
        ]
        logger.info(f"4D dataset sources: {source_summary_4d}\n")
        logger.info(
            f"Physics data mix: prob={physics_data_prob} "
            f"enabled={len(train_loaders_physics) > 0}\n"
        )
        if physics_dataset_specs:
            source_summary = [
                (
                    f"{Path(spec['path']).name}:{spec['prob']:.3f}:len={len(dataset)}:"
                    f"grid={spec['spatiotemporal_grid']}:spatial={spec['num_spatial_parts']}:"
                    f"frames={spec['min_num_frames']}-{spec['max_num_frames']}"
                )
                for spec, dataset in zip(physics_dataset_specs, train_datasets_physics)
            ]
            logger.info(f"Physics dataset sources: {source_summary}\n")
        logger.info(
            f"Dataset cache: enabled={dataset_cache_enabled} "
            f"source_root={args.dataset_source_root} cache_root={args.dataset_cache_root} "
            f"prefetch_window={args.dataset_cache_prefetch_window if dataset_cache_enabled else 0} "
            f"max_gb={args.dataset_cache_max_gb}\n"
        )
        if cache_prewarmed:
            logger.info(
                "Dataset cache prewarm: "
                + ", ".join(f"{name}={count}" for name, count in cache_prewarmed.items())
                + " upcoming entries staged per stream\n"
            )

    single_object_reg_prob = float(configs["train"].get("single_object_regularizer_prob", 0.0))
    single_object_configs = [
        cfg for cfg in getattr(objaverse_dataset, 'data_configs', [])
        if isinstance(cfg, dict) and cfg.get('num_parts', 0) == 1
    ]
    if accelerator.is_main_process:
        logger.info(
            f"Single-object regularizer: prob={single_object_reg_prob} with {len(single_object_configs)} Objaverse candidates\n"
        )

    # Keep the configured capacity for compatibility; packing may use fewer banks.
    packing_sources = [("3d", train_dataset_3d), ("single", objaverse_dataset)]
    packing_sources += [(f"4d:{spec['path']}", dataset) for spec, dataset in zip(dataset_4d_specs, train_datasets_4d)]
    packing_sources += [(f"physics:{spec['path']}", dataset) for spec, dataset in zip(physics_dataset_specs, train_datasets_physics)]
    for source_name, dataset in packing_sources:
        logger.info(f"Packing [{source_name}]: {dataset.packing_stats}")
    physics_probability = min(1.0, max(0.0, physics_data_prob)) if train_loaders_physics else 0.0
    single_probability = min(1.0, max(0.0, single_object_reg_prob)) if single_object_configs else 0.0
    temporal_probability = min(1.0, max(0.0, float(configs["train"].get("prob_4d", 0.5))))
    mean_4d = sum(spec["prob"] * dataset.packing_stats["mean_banks"] for spec, dataset in zip(dataset_4d_specs, train_datasets_4d))
    mean_physics = sum(spec["prob"] * dataset.packing_stats["mean_banks"] for spec, dataset in zip(physics_dataset_specs, train_datasets_physics))
    expected_banks_per_microbatch = (
        physics_probability * mean_physics
        + (1.0 - physics_probability) * (
            single_probability * objaverse_dataset.packing_stats["mean_banks"]
            + (1.0 - single_probability) * (
                temporal_probability * mean_4d
                + (1.0 - temporal_probability) * train_dataset_3d.packing_stats["mean_banks"]
            )
        )
    )
    configs["train"]["expected_banks_per_microbatch_per_gpu"] = expected_banks_per_microbatch
    configs["train"]["expected_banks_per_update_per_gpu"] = expected_banks_per_microbatch * args.gradient_accumulation_steps
    logger.info(
        f"Expected geometry banks per GPU: microbatch={expected_banks_per_microbatch:.3f}, "
        f"update={configs['train']['expected_banks_per_update_per_gpu']:.3f}; "
        "loss remains a mean over targets in each microbatch to preserve source sampling weights."
    )
    # Compute the maximum effective batch size and optional legacy LR scaling.
    total_batch_size = configs["train"]["batch_size_per_gpu"] * \
        accelerator.num_processes * args.gradient_accumulation_steps
    configs["train"]["total_batch_size"] = total_batch_size
    if args.scale_lr:
        configs["optimizer"]["lr"] *= (total_batch_size / 256)
        configs["lr_scheduler"]["max_lr"] = configs["optimizer"]["lr"]
    if accelerator.is_main_process:
        logger.info(
            "Runtime memory settings: "
            f"num_processes={accelerator.num_processes}, "
            f"mixed_precision={accelerator.mixed_precision}, "
            f"batch_size_per_gpu={configs['train']['batch_size_per_gpu']}, "
            f"gradient_accumulation_steps={args.gradient_accumulation_steps}, "
            f"total_batch_size={total_batch_size}, "
            f"image_load_size={configs['train'].get('image_load_size', 'unset')}, "
            f"dino_preprocess_size={configs['train'].get('dino_preprocess_size', 'unset')}, "
            f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE', 'unset')}, "
            f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'unset')}\n"
        )
    
    # Initialize the model
    logger.info("Initializing the model...")
    vae = TripoSGVAEModel.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"],
        subfolder="vae"
    )
    feature_extractor_dinov2 = BitImageProcessor.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"],
        subfolder="feature_extractor_dinov2"
    )
    image_encoder_dinov2 = Dinov2Model.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"],
        subfolder="image_encoder_dinov2"
    )
    target_image_size = configs["train"].get("dino_preprocess_size", None)
    target_image_size = int(target_image_size) if target_image_size is not None else None
    if accelerator.is_main_process:
        image_load_size = int(configs["train"].get("image_load_size", 512))
        logger.info(
            f"Image sizing - dataloader: {image_load_size}x{image_load_size}, "
            f"DINO preprocess: {target_image_size if target_image_size is not None else 'feature-extractor default'}\n"
        )

    def _normalize_range(raw_range, default_range):
        if raw_range is None:
            low, high = default_range
        else:
            values = list(raw_range)
            if len(values) != 2:
                low, high = default_range
            else:
                low, high = float(values[0]), float(values[1])
        if high < low:
            low, high = high, low
        return float(low), float(high)

    advanced_image_masking_cfg = configs["train"].get("advanced_image_masking", {})
    if not hasattr(advanced_image_masking_cfg, "get"):
        advanced_image_masking_cfg = {}

    advanced_image_masking_enabled = bool(advanced_image_masking_cfg.get("enabled", False))
    advanced_image_masking_mode_cfg = {}
    for mode_key in ["3d", "4d", "single"]:
        mode_cfg = advanced_image_masking_cfg.get(mode_key, {})
        if not hasattr(mode_cfg, "get"):
            mode_cfg = {}
        advanced_image_masking_mode_cfg[mode_key] = {
            "prob": float(mode_cfg.get("prob", 0.0)),
            "mask_size_ratio_range": _normalize_range(mode_cfg.get("mask_size_ratio_range", [0.1, 0.5]), (0.1, 0.5)),
            "mask_frame_propagate_range": _normalize_range(mode_cfg.get("mask_frame_propagate_range", [1.0, 1.0]), (1.0, 1.0)),
        }
        advanced_image_masking_mode_cfg[mode_key]["prob"] = max(
            0.0, min(1.0, advanced_image_masking_mode_cfg[mode_key]["prob"])
        )

    if accelerator.is_main_process and advanced_image_masking_enabled:
        logger.info(
            "Advanced image masking enabled: "
            f"3d={advanced_image_masking_mode_cfg['3d']}, "
            f"4d={advanced_image_masking_mode_cfg['4d']}, "
            f"single={advanced_image_masking_mode_cfg['single']}\n"
        )

    enable_part_embedding = configs["model"]["transformer"].get("enable_part_embedding", True)
    enable_frame_embedding = configs["model"]["transformer"].get("enable_frame_embedding", True)
    enable_local_cross_attn = configs["model"]["transformer"].get("enable_local_cross_attn", True)
    enable_global_cross_attn = configs["model"]["transformer"].get("enable_global_cross_attn", True)
    enable_static_embedding = configs["model"]["transformer"].get("enable_static_embedding", True)
    enable_dynamic_embedding = configs["model"]["transformer"].get("enable_dynamic_embedding", True)
    enable_static_embedding_per_block = configs["model"]["transformer"].get("enable_static_embedding_per_block", False)
    enable_dynamic_embedding_per_block = configs["model"]["transformer"].get("enable_dynamic_embedding_per_block", False)
    enable_instance_type_embedding = configs["model"]["transformer"].get("enable_instance_type_embedding", False)
    enable_motion_type_embedding = configs["model"]["transformer"].get("enable_motion_type_embedding", False)
    enable_object_id_embedding = configs["model"]["transformer"].get("enable_object_id_embedding", False)
    max_object_ids = int(configs["model"]["transformer"].get("max_object_ids", 32))
    mixing_mode = str(configs["model"]["transformer"].get("mixing_mode", "fgst"))
    explicit_axial_roles_cfg = configs["model"]["transformer"].get("explicit_axial_roles", None)
    explicit_axial_roles = None
    if explicit_axial_roles_cfg is not None:
        explicit_axial_roles = {
            role: [int(layer) for layer in layers]
            for role, layers in dict(explicit_axial_roles_cfg).items()
        }
    flash_attention_cfg = configs["model"]["transformer"].get("flash_attention", {}) or {}
    transformer_sdpa_backend = str(flash_attention_cfg.get("backend", "auto")).lower()
    verify_flash_attention_once = bool(flash_attention_cfg.get("verify_once", False))
    valid_sdpa_backends = {"auto", "flash", "mem_efficient", "math"}
    if transformer_sdpa_backend not in valid_sdpa_backends:
        raise ValueError(
            "model.transformer.flash_attention.backend must be one of "
            f"{sorted(valid_sdpa_backends)}, got {transformer_sdpa_backend!r}."
        )
    # Separate spatial and temporal global-attn block ids; fallback to global_attn_block_ids
    spatial_global_attn_block_ids = configs["model"]["transformer"].get("spatial_global_attn_block_ids", None)
    if spatial_global_attn_block_ids is not None:
        spatial_global_attn_block_ids = list(spatial_global_attn_block_ids)
    temporal_global_attn_block_ids = configs["model"]["transformer"].get("temporal_global_attn_block_ids", None)
    if temporal_global_attn_block_ids is not None:
        temporal_global_attn_block_ids = list(temporal_global_attn_block_ids)
    # Back-compat: if neither provided, use global_attn_block_ids/range
    fallback_global_ids = configs["model"]["transformer"].get("global_attn_block_ids", None)
    if fallback_global_ids is not None:
        fallback_global_ids = list(fallback_global_ids)
    global_attn_block_id_range = configs["model"]["transformer"].get("global_attn_block_id_range", None)
    if global_attn_block_id_range is not None:
        global_attn_block_id_range = list(global_attn_block_id_range)
        if fallback_global_ids is None:
            fallback_global_ids = list(range(global_attn_block_id_range[0], global_attn_block_id_range[1] + 1))
    if spatial_global_attn_block_ids is None:
        spatial_global_attn_block_ids = fallback_global_ids or []
    if temporal_global_attn_block_ids is None:
        temporal_global_attn_block_ids = fallback_global_ids or []
    if explicit_axial_roles is not None:
        unknown_roles = set(explicit_axial_roles) - {"spatial", "temporal"}
        if unknown_roles:
            raise ValueError(f"Unknown explicit axial roles: {sorted(unknown_roles)}")
        spatial_global_attn_block_ids = list(explicit_axial_roles.get("spatial", []))
        temporal_global_attn_block_ids = list(explicit_axial_roles.get("temporal", []))
    transformer_init_source = "unknown"
    if args.from_scratch:
        transformer_init_source = (
            "from_scratch:"
            f"{os.path.join(configs['model']['pretrained_model_name_or_path'], 'transformer')}"
        )
        logger.info(f"Initialize PartFrameCrafterDiTModel from scratch\n")
        transformer = PartFrameCrafterDiTModel.from_config(
            os.path.join(
                configs["model"]["pretrained_model_name_or_path"],
                "transformer"
            ), 
            enable_part_embedding=enable_part_embedding,
            enable_frame_embedding=enable_frame_embedding,
            enable_static_embedding=enable_static_embedding,
            enable_dynamic_embedding=enable_dynamic_embedding,
            enable_static_embedding_per_block=enable_static_embedding_per_block,
            enable_dynamic_embedding_per_block=enable_dynamic_embedding_per_block,
            enable_instance_type_embedding=enable_instance_type_embedding,
            enable_object_id_embedding=enable_object_id_embedding,
            max_object_ids=max_object_ids,
            enable_local_cross_attn=enable_local_cross_attn,
            enable_global_cross_attn=enable_global_cross_attn,
            global_attn_block_ids=spatial_global_attn_block_ids,
            spatial_global_attn_block_ids=spatial_global_attn_block_ids,
            temporal_global_attn_block_ids=temporal_global_attn_block_ids,
            explicit_axial_roles=explicit_axial_roles,
            global_attn_block_id_range=None,
            mixing_mode=mixing_mode,
            enable_motion_type_embedding=enable_motion_type_embedding,
        )
    elif args.load_pretrained_model is None or args.load_pretrained_model_ckpt is None:
        direct_pretrained_dir = None
        if args.load_pretrained_model is not None:
            cand = os.path.join(args.load_pretrained_model, "transformer_ema")
            if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "diffusion_pytorch_model.safetensors")):
                direct_pretrained_dir = cand
            elif os.path.isdir(args.load_pretrained_model) and os.path.exists(
                os.path.join(args.load_pretrained_model, "diffusion_pytorch_model.safetensors")
            ):
                direct_pretrained_dir = args.load_pretrained_model
            elif os.path.isdir(os.path.join(args.load_pretrained_model, "transformer")):
                direct_pretrained_dir = os.path.join(args.load_pretrained_model, "transformer")

        if direct_pretrained_dir is not None:
            transformer_init_source = f"direct_pretrained_dir:{direct_pretrained_dir}"
            logger.info(
                f"Load PartFrameCrafterDiTModel weights directly from [{direct_pretrained_dir}] "
                "without a stage checkpoint iteration.\n"
            )
            transformer, loading_info = PartFrameCrafterDiTModel.from_pretrained(
                direct_pretrained_dir,
                low_cpu_mem_usage=False,
                output_loading_info=True,
                enable_part_embedding=enable_part_embedding,
                enable_frame_embedding=enable_frame_embedding,
                enable_static_embedding=enable_static_embedding,
                enable_dynamic_embedding=enable_dynamic_embedding,
                enable_static_embedding_per_block=enable_static_embedding_per_block,
                enable_dynamic_embedding_per_block=enable_dynamic_embedding_per_block,
                enable_instance_type_embedding=enable_instance_type_embedding,
                enable_object_id_embedding=enable_object_id_embedding,
                max_object_ids=max_object_ids,
                            enable_local_cross_attn=enable_local_cross_attn,
                enable_global_cross_attn=enable_global_cross_attn,
                global_attn_block_ids=spatial_global_attn_block_ids,
                spatial_global_attn_block_ids=spatial_global_attn_block_ids,
                temporal_global_attn_block_ids=temporal_global_attn_block_ids,
                explicit_axial_roles=explicit_axial_roles,
                global_attn_block_id_range=None,
                mixing_mode=mixing_mode,
                enable_motion_type_embedding=enable_motion_type_embedding,
            )
        else:
            if args.load_pretrained_model is not None and args.load_pretrained_model_ckpt is None:
                logger.info(
                    "Ignoring `--load_pretrained_model` because `--load_pretrained_model_ckpt` < 0 "
                    "and the path does not point to a loadable weights directory. "
                    "Falling back to config pretrained transformer initialization.\n"
                )
            transformer_init_source = (
                "config_pretrained:"
                f"{configs['model']['pretrained_model_name_or_path']}/transformer"
            )
            logger.info(f"Load pretrained TripoSGDiTModel to initialize PartFrameCrafterDiTModel from [{configs['model']['pretrained_model_name_or_path']}]\n")
            transformer, loading_info = PartFrameCrafterDiTModel.from_pretrained(
                configs["model"]["pretrained_model_name_or_path"],
                subfolder="transformer",
                low_cpu_mem_usage=False, 
                output_loading_info=True, 
                enable_part_embedding=enable_part_embedding,
                enable_frame_embedding=enable_frame_embedding,
                enable_static_embedding=enable_static_embedding,
                enable_dynamic_embedding=enable_dynamic_embedding,
                enable_static_embedding_per_block=enable_static_embedding_per_block,
                enable_dynamic_embedding_per_block=enable_dynamic_embedding_per_block,
                enable_instance_type_embedding=enable_instance_type_embedding,
                enable_object_id_embedding=enable_object_id_embedding,
                max_object_ids=max_object_ids,
                            enable_local_cross_attn=enable_local_cross_attn,
                enable_global_cross_attn=enable_global_cross_attn,
                global_attn_block_ids=spatial_global_attn_block_ids,
                spatial_global_attn_block_ids=spatial_global_attn_block_ids,
                temporal_global_attn_block_ids=temporal_global_attn_block_ids,
                explicit_axial_roles=explicit_axial_roles,
                global_attn_block_id_range=None,
                mixing_mode=mixing_mode,
                enable_motion_type_embedding=enable_motion_type_embedding,
            )
    else:
        transformer_init_source = f"checkpoint_ema:{args.load_pretrained_model}:{args.load_pretrained_model_ckpt:06d}"
        logger.info(f"Load PartFrameCrafterDiTModel EMA checkpoint from [{args.load_pretrained_model}] iteration [{args.load_pretrained_model_ckpt:06d}]\n")
        path = os.path.join(
            args.output_dir,
            args.load_pretrained_model, 
            "checkpoints", 
            f"{args.load_pretrained_model_ckpt:06d}"
        )

        print(f"Loading EMA checkpoint from path: {path}", os.path.exists(path))

        transformer, loading_info = PartFrameCrafterDiTModel.from_pretrained(
            path, 
            subfolder="transformer_ema",
            low_cpu_mem_usage=False, 
            output_loading_info=True, 
            enable_part_embedding=enable_part_embedding,
            enable_frame_embedding=enable_frame_embedding,
            enable_static_embedding=enable_static_embedding,
            enable_dynamic_embedding=enable_dynamic_embedding,
            enable_static_embedding_per_block=enable_static_embedding_per_block,
            enable_dynamic_embedding_per_block=enable_dynamic_embedding_per_block,
            enable_instance_type_embedding=enable_instance_type_embedding,
            enable_object_id_embedding=enable_object_id_embedding,
            max_object_ids=max_object_ids,
            enable_local_cross_attn=enable_local_cross_attn,
            enable_global_cross_attn=enable_global_cross_attn,
            global_attn_block_ids=spatial_global_attn_block_ids,
            spatial_global_attn_block_ids=spatial_global_attn_block_ids,
            temporal_global_attn_block_ids=temporal_global_attn_block_ids,
            explicit_axial_roles=explicit_axial_roles,
            global_attn_block_id_range=None,
            mixing_mode=mixing_mode,
            enable_motion_type_embedding=enable_motion_type_embedding,
        )
    missing_keys = tuple(loading_info.get("missing_keys", ()))
    missing_motion_type = any(
        key.startswith("motion_type_embedding.") or ".motion_type_embedding." in key
        for key in missing_keys
    )
    if enable_motion_type_embedding and missing_motion_type:
        torch.nn.init.normal_(transformer.motion_type_embedding.weight, mean=0.0, std=0.02)
        logger.info(
            "Source checkpoint has no motion-type embedding; explicitly initialized it.\n"
        )
    if not args.from_scratch:
        for v in loading_info.values():
            if v and len(v) > 0:
                logger.info(f"Loading info of PartFrameCrafterDiTModel: {loading_info}\n")
                break
    if accelerator.is_main_process:
        logger.info(
            f"Transformer initialization source: [{transformer_init_source}]\n"
        )

    # Transformer parameters
    transformer.enable_part_embedding = enable_part_embedding
    transformer.enable_frame_embedding = enable_frame_embedding
    transformer.enable_static_embedding = enable_static_embedding
    transformer.enable_dynamic_embedding = enable_dynamic_embedding
    transformer.enable_static_embedding_per_block = enable_static_embedding_per_block
    transformer.enable_dynamic_embedding_per_block = enable_dynamic_embedding_per_block
    transformer.enable_instance_type_embedding = enable_instance_type_embedding
    transformer.enable_motion_type_embedding = enable_motion_type_embedding
    transformer.enable_object_id_embedding = enable_object_id_embedding
    transformer.max_object_ids = max_object_ids
    transformer.enable_local_cross_attn = enable_local_cross_attn
    transformer.enable_global_cross_attn = enable_global_cross_attn
    transformer.spatial_global_attn_block_ids = list(spatial_global_attn_block_ids)
    transformer.temporal_global_attn_block_ids = list(temporal_global_attn_block_ids)
    transformer.mixing_mode = mixing_mode

    representation_alignment_cfg = configs["train"].get("representation_alignment", {})
    if not hasattr(representation_alignment_cfg, "get"):
        representation_alignment_cfg = {}
    representation_alignment_enabled = bool(representation_alignment_cfg.get("enabled", False))
    representation_alignment_modes = set(str(mode) for mode in representation_alignment_cfg.get("modes", ["physics"]))
    representation_alignment_block_ids = [
        int(block_id) for block_id in representation_alignment_cfg.get("block_ids", [9, 15])
    ]
    representation_alignment_direct_weight = float(representation_alignment_cfg.get("direct_weight", 0.0))
    representation_alignment_relational_weight = float(representation_alignment_cfg.get("relational_weight", 0.0))
    representation_alignment_projector_hidden_dim = int(
        representation_alignment_cfg.get("projector_hidden_dim", 1024)
    )
    representation_alignment_sigma_power = float(representation_alignment_cfg.get("sigma_power", 1.0))
    representation_alignment_max_sigma_cfg = representation_alignment_cfg.get("max_sigma", None)
    representation_alignment_max_sigma = (
        None if representation_alignment_max_sigma_cfg is None else float(representation_alignment_max_sigma_cfg)
    )
    representation_alignment_fallback_consecutive = bool(
        representation_alignment_cfg.get("fallback_consecutive", False)
    )
    representation_alignment_skip_first_spatial_parts = int(
        representation_alignment_cfg.get("skip_first_spatial_parts", 0)
    )
    representation_alignment_active = representation_alignment_enabled and (
        representation_alignment_direct_weight > 0.0
        or representation_alignment_relational_weight > 0.0
    )
    representation_alignment_projector = None
    if representation_alignment_active:
        representation_alignment_projector = RepresentationAlignmentProjector(
            block_ids=representation_alignment_block_ids,
            hidden_dim=int(transformer.inner_dim),
            target_dim=int(transformer.config.in_channels),
            projector_hidden_dim=representation_alignment_projector_hidden_dim,
        )
        logger.info(
            "Representation alignment enabled: "
            f"modes={sorted(representation_alignment_modes)}, "
            f"block_ids={representation_alignment_block_ids}, "
            f"direct_weight={representation_alignment_direct_weight}, "
            f"relational_weight={representation_alignment_relational_weight}, "
            f"sigma_power={representation_alignment_sigma_power}, "
            f"max_sigma={representation_alignment_max_sigma}.\n"
        )
    elif accelerator.is_main_process:
        logger.info("Representation alignment disabled.\n")

    representation_alignment_init_path = _checkpoint_aux_head_path(
        args.load_pretrained_model,
        args.load_pretrained_model_ckpt,
        "representation_alignment_projector.pt",
    )
    _load_aux_head_state_if_available(
        representation_alignment_projector,
        representation_alignment_init_path,
        "representation-alignment",
        logger,
    )

    use_ema_for_transformer = bool(args.use_ema)

    noise_scheduler = RectifiedFlowScheduler.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"],
        subfolder="scheduler"
    )

    if use_ema_for_transformer:
        ema_transformer = MyEMAModel(
            transformer.parameters(),
            model_cls=PartFrameCrafterDiTModel,
            model_config=transformer.config,
            **configs["train"]["ema_kwargs"]
        )

    # Freeze VAE and image encoder
    vae.requires_grad_(False)
    image_encoder_dinov2.requires_grad_(False)
    vae.eval()
    image_encoder_dinov2.eval()

    transformer.requires_grad_(True)

    # transformer.enable_xformers_memory_efficient_attention()  # use `tF.scaled_dot_product_attention` instead

    logger.info("Model initialized.\n%s", transformer)

    # Build processor maps and a switch for spatial (3D) vs temporal (4D) global attention
    def _build_attn_processor_map(active_ids: List[int]) -> Dict[str, Any]:
        attn_processor_dict: Dict[str, Any] = {}
        for layer_id in range(transformer.config.num_layers):
            for attn_id in [1, 2]:
                key = f'blocks.{layer_id}.attn{attn_id}.processor'
                if layer_id in (active_ids or []):
                    attn_processor_dict[key] = PartFrameCrafterAttnProcessor()
                else:
                    attn_processor_dict[key] = TripoSGAttnProcessor2_0()
        return attn_processor_dict

    attn_map_spatial = _build_attn_processor_map(spatial_global_attn_block_ids)
    attn_map_temporal = _build_attn_processor_map(temporal_global_attn_block_ids)
    mixed_global_attn_block_ids = sorted(set(spatial_global_attn_block_ids) | set(temporal_global_attn_block_ids))
    attn_map_mixed = _build_attn_processor_map(mixed_global_attn_block_ids)

    def _unwrap_transformer_for_attn() -> PartFrameCrafterDiTModel:
        # Prefer accelerator.unwrap_model (handles DDP/FSDP); otherwise fall back to .module if present.
        try:
            return accelerator.unwrap_model(transformer)
        except Exception:
            return transformer.module if hasattr(transformer, "module") else transformer

    def switch_to_mode(mode: str):
        base_transformer = _unwrap_transformer_for_attn()
        if mode == "3d":
            # set_attn_processor mutates the dict (pops entries); pass a fresh copy
            base_transformer.set_attn_processor(attn_map_spatial.copy())
            base_transformer.global_attn_block_ids = list(spatial_global_attn_block_ids)
        elif mode == "physics":
            base_transformer.set_attn_processor(attn_map_mixed.copy())
            base_transformer.global_attn_block_ids = list(mixed_global_attn_block_ids)
        else:
            base_transformer.set_attn_processor(attn_map_temporal.copy())
            base_transformer.global_attn_block_ids = list(temporal_global_attn_block_ids)

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # Create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                if use_ema_for_transformer:
                    ema_transformer.save_pretrained(os.path.join(output_dir, "transformer_ema"))

                # Save models with explicit subfolders
                for i, model in enumerate(models):
                    unwrapped = accelerator.unwrap_model(model)
                    if isinstance(unwrapped, PartFrameCrafterDiTModel):
                        unwrapped.save_pretrained(os.path.join(output_dir, "transformer"))
                    elif isinstance(unwrapped, RepresentationAlignmentProjector):
                        torch.save(
                            unwrapped.state_dict(),
                            os.path.join(output_dir, "representation_alignment_projector.pt"),
                        )
                    else:
                        save_pretrained = getattr(unwrapped, "save_pretrained", None)
                        if callable(save_pretrained):
                            save_pretrained(os.path.join(output_dir, f"model_{i}"))

                    # Make sure to pop weight so that corresponding model is not saved again
                    if weights:
                        weights.pop()

        def load_model_hook(models, input_dir):
            if use_ema_for_transformer:
                load_model = MyEMAModel.from_pretrained(os.path.join(input_dir, "transformer_ema"), PartFrameCrafterDiTModel)
                ema_transformer.load_state_dict(load_model.state_dict())
                ema_transformer.to(accelerator.device)
                del load_model

            for _ in range(len(models)):
                # Pop models so that they are not loaded again
                model = models.pop()
                unwrapped = accelerator.unwrap_model(model)
                if isinstance(unwrapped, PartFrameCrafterDiTModel):
                    transformer_dir = os.path.join(input_dir, "transformer")
                    if os.path.isdir(transformer_dir):
                        load_model = PartFrameCrafterDiTModel.from_pretrained(
                            input_dir,
                            subfolder="transformer",
                            enable_part_embedding=enable_part_embedding,
                            enable_frame_embedding=enable_frame_embedding,
                            enable_static_embedding=enable_static_embedding,
                            enable_dynamic_embedding=enable_dynamic_embedding,
                            enable_static_embedding_per_block=enable_static_embedding_per_block,
                            enable_dynamic_embedding_per_block=enable_dynamic_embedding_per_block,
                            enable_instance_type_embedding=enable_instance_type_embedding,
                            enable_object_id_embedding=enable_object_id_embedding,
                            max_object_ids=max_object_ids,
                                                                            enable_local_cross_attn=enable_local_cross_attn,
                            enable_global_cross_attn=enable_global_cross_attn,
                            global_attn_block_ids=spatial_global_attn_block_ids,
                            spatial_global_attn_block_ids=spatial_global_attn_block_ids,
                            temporal_global_attn_block_ids=temporal_global_attn_block_ids,
                            explicit_axial_roles=explicit_axial_roles,
                            global_attn_block_id_range=None,
                            mixing_mode=mixing_mode,
                            enable_motion_type_embedding=enable_motion_type_embedding,
                        )
                        model.register_to_config(**load_model.config)
                        model.load_state_dict(load_model.state_dict())
                        del load_model
                elif isinstance(unwrapped, RepresentationAlignmentProjector):
                    aux_path = os.path.join(input_dir, "representation_alignment_projector.pt")
                    if os.path.exists(aux_path):
                        model.load_state_dict(torch.load(aux_path, map_location="cpu"))
                else:
                    # Unknown model; skip
                    pass

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if configs["train"]["grad_checkpoint"]:
        transformer.enable_gradient_checkpointing()

    # Initialize the optimizer and learning rate scheduler
    logger.info("Initializing the optimizer and learning rate scheduler...\n")
    params = [param for param in transformer.parameters() if param.requires_grad]

    if representation_alignment_projector is not None:
        aux_params = [param for param in representation_alignment_projector.parameters() if param.requires_grad]
        if aux_params:
            params.extend(aux_params)

    total_trainable_tensors = len(params)
    if total_trainable_tensors == 0:
        raise RuntimeError(
            "No trainable parameters were found before optimizer creation. "
            "This would make DDP fail because one or more ranks present zero trainable tensors."
        )
    optimizer = get_optimizer(
        params=[{"params": params, "lr": configs["optimizer"]["lr"]}],
        **configs["optimizer"]
    )

    def _summarize_model(module: torch.nn.Module) -> Dict[str, Any]:
        param_tensors = 0
        total_params = 0
        trainable_tensors = 0
        trainable_params = 0
        first_trainable_names = []

        for name, param in module.named_parameters():
            param_tensors += 1
            total_params += param.numel()
            if param.requires_grad:
                trainable_tensors += 1
                trainable_params += param.numel()
                if len(first_trainable_names) < 8:
                    first_trainable_names.append(name)

        return {
            "rank": int(accelerator.process_index),
            "type": type(module).__name__,
            "param_tensors": int(param_tensors),
            "total_params": int(total_params),
            "trainable_tensors": int(trainable_tensors),
            "trainable_params": int(trainable_params),
            "first_trainable_names": first_trainable_names,
        }

    def _summarize_optimizer(optimizer_obj: torch.optim.Optimizer) -> Dict[str, int]:
        opt_param_tensors = 0
        opt_total_params = 0
        for group in optimizer_obj.param_groups:
            opt_param_tensors += len(group["params"])
            opt_total_params += sum(param.numel() for param in group["params"])
        return {
            "opt_param_tensors": int(opt_param_tensors),
            "opt_total_params": int(opt_total_params),
        }

    model_debug = _summarize_model(transformer)
    optimizer_debug = _summarize_optimizer(optimizer)
    print(
        f"[DEBUG before prepare] rank={model_debug['rank']} "
        f"type={model_debug['type']} "
        f"param_tensors={model_debug['param_tensors']} "
        f"total_params={model_debug['total_params']} "
        f"trainable_tensors={model_debug['trainable_tensors']} "
        f"trainable_params={model_debug['trainable_params']}",
        flush=True,
    )
    print(
        f"[DEBUG optimizer] rank={accelerator.process_index} "
        f"opt_param_tensors={optimizer_debug['opt_param_tensors']} "
        f"opt_total_params={optimizer_debug['opt_total_params']}",
        flush=True,
    )

    if model_debug["trainable_tensors"] == 0 or optimizer_debug["opt_param_tensors"] == 0:
        raise RuntimeError(
            "Detected an empty trainable model or optimizer parameter list before accelerator.prepare(). "
            f"Rank {accelerator.process_index} summary: model={model_debug}, optimizer={optimizer_debug}"
        )

    # Derive total steps; prefer existing value in configs if provided
    if "total_steps" not in configs["lr_scheduler"] or int(configs["lr_scheduler"]["total_steps"]) <= 0:
        loader_lengths = [len(train_loader_3d)]
        loader_lengths.extend(len(loader) for loader in train_loaders_4d)
        loader_lengths.extend(len(loader) for loader in train_loaders_physics)
        approx_len = max(1, max(loader_lengths))
        configs["lr_scheduler"]["total_steps"] = configs["train"]["epochs"] * math.ceil(
            approx_len // max(1, accelerator.num_processes) / max(1, args.gradient_accumulation_steps)
        )  # only account updated steps
    configs["lr_scheduler"]["total_steps"] *= accelerator.num_processes  # for lr scheduler setting
    if "num_warmup_steps" in configs["lr_scheduler"]:
        configs["lr_scheduler"]["num_warmup_steps"] *= accelerator.num_processes  # for lr scheduler setting
    lr_scheduler = get_lr_scheduler(optimizer=optimizer, **configs["lr_scheduler"])
    configs["lr_scheduler"]["total_steps"] //= accelerator.num_processes  # reset for multi-gpu
    if "num_warmup_steps" in configs["lr_scheduler"]:
        configs["lr_scheduler"]["num_warmup_steps"] //= accelerator.num_processes  # reset for multi-gpu

    # Prepare everything with `accelerator`.
    print(
        f"[DEBUG entering prepare] rank={accelerator.process_index}",
        flush=True,
    )
    prepare_start_time = time.perf_counter()
    prepare_items = [
        transformer,
        optimizer,
        lr_scheduler,
        train_loader_3d,
        train_loader_4d,
        val_loader_3d,
        val_loader_4d,
        random_val_loader_3d,
        random_val_loader_4d,
    ]
    prepare_items.extend(train_loaders_4d[1:])
    prepare_items.extend(train_loaders_physics)
    if representation_alignment_projector is not None:
        prepare_items.append(representation_alignment_projector)
    prepared_items = accelerator.prepare(*prepare_items)
    (
        transformer,
        optimizer,
        lr_scheduler,
        train_loader_3d,
        train_loader_4d,
        val_loader_3d,
        val_loader_4d,
        random_val_loader_3d,
        random_val_loader_4d,
        *optional_prepared_loaders,
    ) = prepared_items
    if len(train_loaders_4d) > 1:
        extra_4d_count = len(train_loaders_4d) - 1
        train_loaders_4d = [train_loader_4d] + list(optional_prepared_loaders[:extra_4d_count])
        optional_prepared_loaders = optional_prepared_loaders[extra_4d_count:]
    else:
        train_loaders_4d = [train_loader_4d]
    if train_loaders_physics:
        train_loaders_physics = list(optional_prepared_loaders[:len(train_loaders_physics)])
        train_loader_physics = train_loaders_physics[0]
        optional_prepared_loaders = optional_prepared_loaders[len(train_loaders_physics):]
    if representation_alignment_projector is not None:
        representation_alignment_projector = optional_prepared_loaders[0]
    print(
        f"[DEBUG prepare done] rank={accelerator.process_index} "
        f"elapsed={time.perf_counter() - prepare_start_time:.2f}s",
        flush=True,
    )

    if use_ema_for_transformer:
        ema_transformer.to(accelerator.device)

    # For mixed precision training we cast all non-trainable weigths to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Cached physics latent runs can keep the frozen VAE on CPU. The physics
    # dataset supplies latents directly, so no VAE encode is needed per batch.
    offload_vae_for_latent_cache = bool(
        configs["train"].get("offload_vae_for_latent_cache", False)
    )
    if offload_vae_for_latent_cache:
        logger.info("Keeping frozen VAE on CPU for cached-latent training.")
    else:
        vae.to(accelerator.device, dtype=weight_dtype)
    image_encoder_dinov2.to(accelerator.device, dtype=weight_dtype)

    # Training configs after distribution and accumulation setup
    updated_steps_per_epoch = max(1, (configs["lr_scheduler"]["total_steps"] // max(1, int(configs["train"]["epochs"]))))
    total_updated_steps = configs["lr_scheduler"]["total_steps"]
    if args.max_train_steps is None:
        args.max_train_steps = total_updated_steps
    display_total_steps = min(total_updated_steps, int(args.max_train_steps))
    # In mixed setup, allow non-exact divisibility between total steps and epochs
    if accelerator.num_processes > 1 and accelerator.is_main_process:
        print()
    accelerator.wait_for_everyone()
    logger.info(f"Maximum total batch capacity: [{total_batch_size}] geometry banks")
    logger.info(f"Learning rate: [{configs['optimizer']['lr']}]")
    logger.info(f"Gradient Accumulation steps: [{args.gradient_accumulation_steps}]")
    logger.info(f"Total epochs: [{configs['train']['epochs']}]")
    logger.info(f"Total steps: [{total_updated_steps}]")
    logger.info(f"Steps for updating per epoch: [{updated_steps_per_epoch}]")
    logger.info(f"Steps for validation: 3D[{len(val_loader_3d)}], 4D[{len(val_loader_4d)}]\n")

    # (Optional) Load checkpoint
    global_update_step = 0
    if args.resume_from_iter is not None:
        if args.resume_from_iter < 0:
            args.resume_from_iter = int(sorted(os.listdir(ckpt_dir))[-1])
        logger.info(f"Load checkpoint from iteration [{args.resume_from_iter}]\n")
        # Load everything
        if version.parse(torch.__version__) >= version.parse("2.4.0"):
            torch.serialization.add_safe_globals([
                int, list, dict, 
                defaultdict,
                Any,
                DictConfig, ListConfig, Metadata, ContainerMetadata, AnyNode
            ]) # avoid deserialization error when loading optimizer state
        accelerator.load_state(os.path.join(ckpt_dir, f"{args.resume_from_iter:06d}"))  # torch < 2.4.0 here for `weights_only=False`
        global_update_step = int(args.resume_from_iter)

    # Save all experimental parameters and model architecture of this run to a file (args and configs)
    if accelerator.is_main_process:
        exp_params = save_experiment_params(args, configs, exp_dir)
        save_model_architecture(accelerator.unwrap_model(transformer), exp_dir)

    # WandB logger
    tracker = None
    if accelerator.is_main_process:
        tracker = TrainingTracker(wandb, logger, Path(exp_dir) / "metrics.jsonl")
        if args.offline_wandb:
            os.environ["WANDB_MODE"] = "offline"
        tracker.call("init", lambda: wandb.init(
            project=PROJECT_NAME, name=args.tag,
            config=exp_params, dir=exp_dir,
            reinit=True
        ))
        # Wandb artifact for logging experiment information
        # Run/display tags may contain '+' or '/', but W&B artifact names may not.
        artifact_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", args.tag) or "experiment"
        def log_experiment_artifact():
            arti_exp_info = wandb.Artifact(artifact_name, type="exp_info")
            arti_exp_info.add_file(os.path.join(exp_dir, "params.yaml"))
            arti_exp_info.add_file(os.path.join(exp_dir, "model.txt"))
            arti_exp_info.add_file(os.path.join(exp_dir, "log.txt"))  # only save the log before training
            wandb.log_artifact(arti_exp_info)
        tracker.call("experiment artifact", log_experiment_artifact)

    def get_sigmas(timesteps: Tensor, n_dim: int, dtype=torch.float32):
        sigmas = noise_scheduler.sigmas.to(dtype=dtype, device=accelerator.device)
        schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)

        step_indices = [(schedule_timesteps == t).nonzero()[0].item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    # ===== Optional fp32 upcasting for sigma / noisy-latent / target computation =====
    force_fp32 = configs["train"].get("force_fp32", False)

    # ===== Diffusion-Forcing (per-part noise + target-only loss) helpers =====
    df_enabled = configs["train"].get("df_enabled", False)
    df_context_mode = configs["train"].get("df_context_mode", "prefix_k")  # ["prefix_k", "bernoulli_p"]
    df_context_k = int(configs["train"].get("df_context_k", 1))              # used if prefix_k
    df_context_p = float(configs["train"].get("df_context_p", 0.5))          # used if bernoulli_p (prob a token is HISTORY)

    matrix_training_enabled = mixing_mode == "iabt"
    df_modes = resolve_df_modes(configs["train"], matrix_training_enabled=matrix_training_enabled)
    if df_enabled:
        logger.info(f"Diffusion forcing enabled for dataset modes: {sorted(df_modes)}")
    matrix_training_cfg = dict(configs["train"].get("inference_matrix", {}) or {})
    matrix_scheduler = None
    if matrix_training_enabled:
        for feature in ("enable_motion_type_embedding", "enable_instance_type_embedding", "enable_object_id_embedding", "enable_static_embedding_per_block", "enable_dynamic_embedding_per_block"):
            if configs["model"]["transformer"].get(feature, False):
                raise ValueError(f"inference_matrix reuses forward_matrix, which does not support {feature}")
        if configs["train"]["training_objective"] != "-v":
            raise ValueError("inference_matrix uses the deployed RectifiedFlowScheduler and requires training_objective=-v")
        if not configs["train"].get("dual_spatial_full_conditioning", False):
            raise ValueError("inference_matrix requires train.dual_spatial_full_conditioning=true")
        for auxiliary in ("representation_alignment",):
            if (configs["train"].get(auxiliary, {}) or {}).get("enabled", False):
                raise ValueError(f"inference_matrix does not support train.{auxiliary}")
        matrix_scheduler = RectifiedFlowScheduler.from_config(noise_scheduler.config)
        matrix_steps = int(matrix_training_cfg.get("num_inference_steps", 50))
        if matrix_steps < 1:
            raise ValueError("inference_matrix.num_inference_steps must be positive")
        matrix_scheduler.set_timesteps(matrix_steps, device=accelerator.device)
        matrix_active_mix_steps = resolve_mix_cutoff_steps(
            matrix_training_cfg.get("dynamic_mix_cutoff", 10), matrix_steps, legacy_inclusive=True,
        )
        logger.info(f"Inference-matrix training enabled: {matrix_training_cfg}; static scene/initial anchors are teacher-forced")
    gradient_interference_cfg = configs["train"].get("gradient_interference", {}) or {}
    gradient_interference_enabled = bool(gradient_interference_cfg.get("enabled", False))
    gradient_interference_every_n_steps = int(
        gradient_interference_cfg.get("every_n_steps", 10)
    )
    # Alignment gradients stop at the feature taps: avoid downstream/output
    # tensors in the default representation probe. Canonical-only defaults stay.
    default_probe_names = (
        [f"blocks.{block_id}.norm1.weight" for block_id in sorted({0, *representation_alignment_block_ids})]
        if representation_alignment_active else [
            "blocks.0.norm1.weight", "blocks.10.norm1.weight",
            "blocks.20.norm1.weight", "proj_out.weight",
        ]
    )
    gradient_interference_parameter_names = tuple(
        str(name) for name in gradient_interference_cfg.get("parameter_names", default_probe_names)
    )
    if gradient_interference_every_n_steps < 1:
        raise ValueError("train.gradient_interference.every_n_steps must be >= 1")
    gradient_interference_next_update = gradient_interference_every_n_steps
    gradient_interference_probe_params = []
    if gradient_interference_enabled:
        named_trainable = {
            name: parameter
            for name, parameter in _unwrap_transformer_for_attn().named_parameters()
            if parameter.requires_grad
        }
        if not gradient_interference_parameter_names:
            raise ValueError("Gradient-interference parameter_names must not be empty")
        missing_probe_names = [
            name for name in gradient_interference_parameter_names
            if name not in named_trainable
        ]
        if missing_probe_names:
            raise ValueError(
                "Unknown or frozen gradient-interference probe parameters: "
                + ", ".join(missing_probe_names)
            )
        gradient_interference_probe_params = [
            named_trainable[name] for name in gradient_interference_parameter_names
        ]
        logger.info(
            "Gradient-interference probe enabled at most every %d update(s), on the next eligible "
            "final microbatch; rank-local, unscaled loss gradients over %d parameters / %d scalars: %s\n",
            gradient_interference_every_n_steps,
            len(gradient_interference_probe_params),
            sum(parameter.numel() for parameter in gradient_interference_probe_params),
            list(gradient_interference_parameter_names),
        )

    # choose the cleanest timestep (min sigma) for "history" tokens
    _sigmas_all = noise_scheduler.sigmas.to(device=accelerator.device)
    _timesteps_all = noise_scheduler.timesteps.to(device=accelerator.device)
    _clean_idx = torch.argmin(_sigmas_all)
    _clean_timestep = _timesteps_all[_clean_idx]

    def build_df_context_mask(num_parts_vec: torch.Tensor) -> torch.Tensor:
        """Return a boolean mask over the flattened [N] tokens: True = HISTORY (context), False = TARGET.
        num_parts_vec: shape [M], number of parts per object.
        """
        npv = num_parts_vec.to(accelerator.device)
        starts = torch.cat([torch.zeros(1, device=npv.device, dtype=torch.long), torch.cumsum(npv[:-1], dim=0)])
        N = int(npv.sum().item())
        context_mask = torch.zeros(N, device=npv.device, dtype=torch.bool)
        for m in range(npv.shape[0]):
            s, e = int(starts[m].item()), int((starts[m] + npv[m]).item())
            if df_context_mode == "prefix_k":
                k = min(df_context_k, e - s)
                if k > 0:
                    context_mask[s:s+k] = True
            elif df_context_mode == "bernoulli_p":
                context_mask[s:e] = (torch.rand(e - s, device=npv.device) < df_context_p)
            else:
                raise ValueError(f"Unknown df_context_mode: {df_context_mode}")
        # ensure at least one TARGET exists per object
        for m in range(npv.shape[0]):
            s, e = int(starts[m].item()), int((starts[m] + npv[m]).item())
            if context_mask[s:e].all():
                context_mask[e-1] = False
        return context_mask

    def sample_square_occlusion_box(height: int, width: int, ratio_range: tuple[float, float]) -> tuple[int, int, int, int]:
        ratio = random.uniform(ratio_range[0], ratio_range[1])
        side = int(math.floor(min(height, width) * ratio))
        side = max(1, min(side, height, width))
        max_y0 = height - side
        max_x0 = width - side
        y0 = random.randint(0, max_y0) if max_y0 > 0 else 0
        x0 = random.randint(0, max_x0) if max_x0 > 0 else 0
        return y0, y0 + side, x0, x0 + side

    def sample_propagation_span(num_frames: int, ratio_range: tuple[float, float]) -> tuple[int, int]:
        ratio = random.uniform(ratio_range[0], ratio_range[1])
        span = int(math.floor(num_frames * ratio))
        span = max(0, min(span, num_frames))
        if span == 0:
            return 0, 0
        max_start = num_frames - span
        start = random.randint(0, max_start) if max_start > 0 else 0
        return start, start + span

    def apply_advanced_image_masking(images_hw3: torch.Tensor, num_parts_vec: torch.Tensor, mode_key: str) -> torch.Tensor:
        if (not advanced_image_masking_enabled) or mode_key not in advanced_image_masking_mode_cfg:
            return images_hw3
        mode_cfg = advanced_image_masking_mode_cfg[mode_key]
        prob = float(mode_cfg["prob"])
        if prob <= 0.0:
            return images_hw3
        if (not torch.is_tensor(images_hw3)) or images_hw3.ndim != 4 or images_hw3.shape[-1] != 3:
            return images_hw3

        masked_images = images_hw3.clone()
        _, image_h, image_w, _ = masked_images.shape
        mask_size_ratio_range = mode_cfg["mask_size_ratio_range"]
        frame_propagate_ratio_range = mode_cfg["mask_frame_propagate_range"]

        if torch.is_tensor(num_parts_vec):
            num_parts_list = [int(v) for v in num_parts_vec.detach().cpu().tolist()]
        else:
            num_parts_list = [int(v) for v in num_parts_vec]

        start_idx = 0
        for num_parts_item in num_parts_list:
            end_idx = start_idx + num_parts_item
            if num_parts_item <= 0:
                start_idx = end_idx
                continue

            if random.random() < prob:
                y0, y1, x0, x1 = sample_square_occlusion_box(image_h, image_w, mask_size_ratio_range)
                if mode_key == "4d":
                    span_start, span_end = sample_propagation_span(num_parts_item, frame_propagate_ratio_range)
                    if span_end > span_start:
                        frame_slice = slice(start_idx + span_start, start_idx + span_end)
                        # Use each frame's top-left pixel as the fill color for masked regions in 4D mode.
                        bg_colors = masked_images[frame_slice, 0, 0, :].unsqueeze(1).unsqueeze(1)
                        masked_images[frame_slice, y0:y1, x0:x1, :] = bg_colors
                else:
                    masked_images[start_idx:end_idx, y0:y1, x0:x1, :] = 0

            start_idx = end_idx

        return masked_images

    # Start training
    if accelerator.is_main_process:
        print()
    logger.info(f"Start training into {exp_dir}\n")
    logger.logger.propagate = False  # not propagate to the root logger (console)
    progress_bar = tqdm(
        range(display_total_steps),
        initial=global_update_step,
        desc="Training",
        ncols=175,
        disable=not accelerator.is_main_process
    )

    def _transformer_sdpa_context():
        if transformer_sdpa_backend == "auto" or not torch.cuda.is_available():
            return nullcontext()
        return torch.backends.cuda.sdp_kernel(
            enable_flash=transformer_sdpa_backend == "flash",
            enable_mem_efficient=transformer_sdpa_backend == "mem_efficient",
            enable_math=transformer_sdpa_backend == "math",
        )

    flash_attention_profiled = False

    def _profiled_transformer_forward(**forward_kwargs):
        nonlocal flash_attention_profiled
        should_profile = (
            verify_flash_attention_once
            and not flash_attention_profiled
            and torch.cuda.is_available()
            and accelerator.is_main_process
        )
        with _transformer_sdpa_context():
            if not should_profile:
                return transformer(**forward_kwargs)
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as prof:
                output = transformer(**forward_kwargs)
                torch.cuda.synchronize(accelerator.device)
            flash_attention_profiled = True
            event_names = {event.key for event in prof.key_averages()}
            flash_hits = sorted(
                name for name in event_names
                if "scaled_dot_product_flash_attention" in name or "flash_attention" in name
            )
            if flash_hits:
                logger.info("FlashAttention SDPA verified for transformer forward: %s", flash_hits)
            else:
                logger.warning(
                    "FlashAttention SDPA was not observed in the profiled transformer forward. "
                    "backend=%s dtype=%s device=%s",
                    transformer_sdpa_backend,
                    forward_kwargs["hidden_states"].dtype,
                    forward_kwargs["hidden_states"].device,
                )
            return output

    def _discard_pending_update() -> None:
        # `AcceleratedOptimizer.zero_grad()` is a no-op when sync_gradients is False,
        # so force a real clear before resetting the accumulation window.
        previous_sync_gradients = accelerator.sync_gradients
        try:
            accelerator.sync_gradients = True
            optimizer.zero_grad()
        finally:
            accelerator.sync_gradients = previous_sync_gradients
        transformer.zero_grad(set_to_none=True)
        accelerator.step = 0
        accelerator.gradient_state._set_sync_gradients(False)

    # Mixed training iterators
    train_iter_3d = yield_forever(train_loader_3d)
    train_iters_4d = [yield_forever(loader) for loader in train_loaders_4d]
    dataset_4d_source_probs = [spec["prob"] for spec in dataset_4d_specs]
    dataset_4d_source_names = [Path(spec["path"]).stem for spec in dataset_4d_specs]

    def _choose_4d_source_index() -> int:
        return int(random.choices(
            range(len(train_iters_4d)), weights=dataset_4d_source_probs, k=1
        )[0])
    train_iters_physics = [yield_forever(loader) for loader in train_loaders_physics]
    train_iter_physics = train_iters_physics[0] if train_iters_physics else None
    physics_source_probs = [spec["prob"] for spec in physics_dataset_specs]
    physics_source_names = [Path(spec["path"]).stem for spec in physics_dataset_specs]

    def _choose_physics_source_index() -> int:
        if not train_iters_physics:
            return 0
        return int(random.choices(range(len(train_iters_physics)), weights=physics_source_probs, k=1)[0])
    objaverse_train_iter = yield_forever(objaverse_train_loader)
    # Probability to pick 4D at each iter (default 0.5)
    p_4d = float(configs["train"].get("prob_4d", 0.5))
    debug_step_timing = bool(configs["train"].get("debug_step_timing", False))
    gpu_memory_logging = bool(configs["train"].get("gpu_memory_logging", False))
    gpu_memory_log_freq = max(1, int(configs["train"].get("gpu_memory_log_freq", 1)))
    max_nonfinite_retries = int(configs["train"].get("max_nonfinite_retries", 20))
    nonfinite_retry_count = 0
    micro_step = 0
    # Retain the actual losses from every microbatch contributing to an
    # optimizer update.  Without this window, gradient accumulation reports
    # only its final microbatch and silently drops losses from the other modes.
    loss_log_window: dict[str, dict[str, list[torch.Tensor]]] = {}
    batch_log_window: list[torch.Tensor] = []
    if gpu_memory_logging and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(accelerator.device)
    for _ in range(10**12):  # effectively infinite, controlled by max_train_steps

        if global_update_step == args.max_train_steps:
            progress_bar.close()
            logger.logger.propagate = True  # propagate to the root logger (console)
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                tracker.finish()
            accelerator.end_training()
            logger.info("Training finished!\n")
            return

        transformer.train()

        with accelerator.accumulate(transformer):
            micro_step += 1
            timing_start = time.perf_counter()
            last_timing = timing_start
            if debug_step_timing and torch.cuda.is_available() and not gpu_memory_logging:
                torch.cuda.reset_peak_memory_stats(accelerator.device)

            def _debug_timing(stage: str) -> None:
                nonlocal last_timing
                if not debug_step_timing or not accelerator.is_main_process:
                    return
                now = time.perf_counter()
                try:
                    current_mode = mode
                except (NameError, UnboundLocalError):
                    current_mode = "pending"
                memory_suffix = ""
                if torch.cuda.is_available():
                    allocated_gib = torch.cuda.memory_allocated(accelerator.device) / (1024 ** 3)
                    reserved_gib = torch.cuda.memory_reserved(accelerator.device) / (1024 ** 3)
                    peak_gib = torch.cuda.max_memory_allocated(accelerator.device) / (1024 ** 3)
                    memory_suffix = (
                        f" mem_alloc_gib={allocated_gib:.3f}"
                        f" mem_reserved_gib={reserved_gib:.3f}"
                        f" mem_peak_gib={peak_gib:.3f}"
                    )
                logger.info(
                    f"[timing] update={global_update_step:06d} micro={micro_step:06d} "
                    f"stage={stage} mode={current_mode} "
                    f"dt={now - last_timing:.3f}s total={now - timing_start:.3f}s "
                    f"sync={accelerator.sync_gradients}"
                    f"{memory_suffix}"
                )
                last_timing = now

            # Randomly choose a dataset for this iteration.
            _debug_timing("mode_rng")
            chosen_use_physics = bool(train_iters_physics) and random.random() < physics_data_prob
            if chosen_use_physics:
                physics_source_index = _choose_physics_source_index()
                mode_choice = {
                    "use_physics": True,
                    "is_single_object_step": False,
                    "use_4d": False,
                    "mode": "physics",
                    "physics_source_index": physics_source_index,
                    "physics_source_name": physics_source_names[physics_source_index],
                }
            else:
                chosen_single_object = random.random() < single_object_reg_prob and single_object_configs != []
                if chosen_single_object:
                    mode_choice = {
                        "use_physics": False,
                        "is_single_object_step": True,
                        "use_4d": False,
                        "mode": "single",
                    }
                else:
                    chosen_use_4d = random.random() < p_4d
                    dataset_4d_source_index = _choose_4d_source_index() if chosen_use_4d else 0
                    mode_choice = {
                        "use_physics": False,
                        "is_single_object_step": False,
                        "use_4d": chosen_use_4d,
                        "mode": "4d" if chosen_use_4d else "3d",
                        "dataset_4d_source_index": dataset_4d_source_index,
                        "dataset_4d_source_name": dataset_4d_source_names[dataset_4d_source_index],
                    }
            use_physics = bool(mode_choice["use_physics"])
            is_single_object_step = bool(mode_choice["is_single_object_step"])
            use_4d = bool(mode_choice["use_4d"])
            mode = mode_choice["mode"]
            if use_physics:
                physics_source_index = int(mode_choice.get("physics_source_index", 0))
                physics_source_name = str(mode_choice.get("physics_source_name", "physics"))
                _debug_timing(f"batch_wait:physics:{physics_source_name}")
                batch = next(train_iters_physics[physics_source_index])
            else:
                if is_single_object_step:
                    _debug_timing("batch_wait:single")
                    batch = next(objaverse_train_iter)
                else:
                    if use_4d:
                        dataset_4d_source_index = int(mode_choice.get("dataset_4d_source_index", 0))
                        dataset_4d_source_name = str(mode_choice.get("dataset_4d_source_name", "4d"))
                        _debug_timing(f"batch_wait:4d:{dataset_4d_source_name}")
                        batch = next(train_iters_4d[dataset_4d_source_index])
                    else:
                        _debug_timing("batch_wait:3d")
                        batch = next(train_iter_3d)
            switch_to_mode(mode)
            _debug_timing("batch")

            dual_spatial_full_conditioning = bool(
                configs["train"].get("dual_spatial_full_conditioning", False)
            )
            images_hw3 = batch["images"]  # [N, H, W, 3]
            images_hw3 = apply_advanced_image_masking(images_hw3, batch["num_parts"], mode)
            with torch.no_grad():
                preprocess_kwargs = {
                    "images": images_hw3,
                    "return_tensors": "pt",
                }
                if target_image_size is not None:
                    target_size = {"height": target_image_size, "width": target_image_size}
                    preprocess_kwargs["size"] = target_size
                    preprocess_kwargs["crop_size"] = target_size
                    preprocess_kwargs["do_resize"] = True
                    preprocess_kwargs["do_center_crop"] = False
                pixel_values = feature_extractor_dinov2(**preprocess_kwargs).pixel_values
            pixel_values = pixel_values.to(device=accelerator.device, dtype=weight_dtype) # [N, 3, Hf, Wf]
            _debug_timing("preprocess")
            # Original single-image tokens (frozen DINO)
            with torch.no_grad():
                single_tokens = image_encoder_dinov2(pixel_values).last_hidden_state  # [N, T, D]
            _debug_timing("dino")

            # Group indices by objects using num_parts
            num_parts = batch["num_parts"].to(accelerator.device) # [M]
            num_objects = num_parts.shape[0]
            # Default condition: per-part/per-frame image tokens. With object-mask
            # conditioning these are the masked local object crops.
            image_embeds = single_tokens  # [N, Ts, D]
            image_embeds_spatial = None

            should_encode_full_frame = dual_spatial_full_conditioning and mode == "physics"
            if should_encode_full_frame:
                if dual_spatial_full_conditioning and mode == "physics" and ("num_frames" not in batch or "num_spatial_parts" not in batch):
                    raise ValueError(
                        "train.dual_spatial_full_conditioning requires physics spatiotemporal-grid batches"
                    )
                if dual_spatial_full_conditioning and mode == "physics" and "images_full" not in batch:
                    raise ValueError(
                        "full-frame spatial conditioning requires dataset.return_full_frame_conditioning=true"
                    )
                images_full_hw3 = batch["images_full"]
                with torch.no_grad():
                    preprocess_kwargs_full = {
                        "images": images_full_hw3,
                        "return_tensors": "pt",
                    }
                    if target_image_size is not None:
                        target_size = {"height": target_image_size, "width": target_image_size}
                        preprocess_kwargs_full["size"] = target_size
                        preprocess_kwargs_full["crop_size"] = target_size
                        preprocess_kwargs_full["do_resize"] = True
                        preprocess_kwargs_full["do_center_crop"] = False
                    pixel_values_full = feature_extractor_dinov2(**preprocess_kwargs_full).pixel_values
                pixel_values_full = pixel_values_full.to(device=accelerator.device, dtype=weight_dtype)
                with torch.no_grad():
                    image_embeds_spatial = image_encoder_dinov2(pixel_values_full).last_hidden_state

            negative_image_embeds = torch.zeros_like(image_embeds)
            negative_image_embeds_spatial = (
                torch.zeros_like(image_embeds_spatial) if image_embeds_spatial is not None else None
            )

            matrix_training_active = matrix_training_enabled and mode == "physics"
            df_active = df_enabled and mode in df_modes and not matrix_training_active
            rollout_local = image_embeds.detach().clone() if matrix_training_active else None
            rollout_full = image_embeds_spatial.detach().clone() if matrix_training_active and image_embeds_spatial is not None else None
            if configs["train"]["cfg_dropout_prob"] > 0:
                # Drop entire conditions per part/frame so multi-frame objects do not lose all context at once
                dropout_mask = torch.rand(image_embeds.shape[0], device=accelerator.device) < configs["train"]["cfg_dropout_prob"]  # [N]
                if matrix_training_active:
                    # Inference's unconditional branch drops the entire scene.
                    dropout_mask = (torch.rand(num_objects, device=accelerator.device) < configs["train"]["cfg_dropout_prob"]).repeat_interleave(num_parts)
                if dropout_mask.any():
                    image_embeds[dropout_mask] = negative_image_embeds[dropout_mask]
                    if image_embeds_spatial is not None:
                        image_embeds_spatial[dropout_mask] = negative_image_embeds_spatial[dropout_mask]

            if configs["train"]["occlusion_dropout_prob"] > 0:
                dropout_mask = torch.rand_like(image_embeds, device=accelerator.device) < configs["train"]["occlusion_dropout_prob"]
                if dropout_mask.any():
                    image_embeds[dropout_mask] = negative_image_embeds[dropout_mask]
                    if image_embeds_spatial is not None:
                        image_embeds_spatial[dropout_mask] = negative_image_embeds_spatial[dropout_mask]

            part_surfaces = batch.get("part_surfaces")
            if "part_latents" in batch:
                if part_surfaces is not None:
                    raise ValueError("Physics batch unexpectedly contains both surfaces and cached latents")
                latents = batch["part_latents"].to(
                    device=accelerator.device, dtype=weight_dtype
                )
                _debug_timing("latent_cache")
            else:
                if part_surfaces is None:
                    raise ValueError("Physics batch needs part_surfaces or part_latents")
                if offload_vae_for_latent_cache:
                    raise ValueError(
                        "train.offload_vae_for_latent_cache=true requires every physics frame "
                        "to provide cached part_latents"
                    )
                part_surfaces = part_surfaces.to(device=accelerator.device, dtype=weight_dtype)
                with torch.no_grad():
                    latents = vae.encode(
                        part_surfaces,
                        **configs["model"]["vae"]
                    ).latent_dist.sample()
                _debug_timing("vae_encode")

            noise = torch.randn_like(latents)
            # For weighting schemes where we sample timesteps non-uniformly
            # ---- DF-aware per-token timestep sampling ----
            if df_active:
                # total token count N across all objects/parts
                N_tokens = latents.shape[0]
                # independent per-token density sampling
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=configs["train"]["weighting_scheme"],
                    batch_size=N_tokens,
                    logit_mean=configs["train"]["logit_mean"],
                    logit_std=configs["train"]["logit_std"],
                    mode_scale=configs["train"]["mode_scale"],
                )
                indices = (u * noise_scheduler.config.num_train_timesteps).long()
                timesteps = noise_scheduler.timesteps[indices].to(accelerator.device)  # [N]

                # Build history/target split per object and push HISTORY tokens to the clean timestep
                context_mask = build_df_context_mask(num_parts)                        # [N] bool, True = history
                timesteps = timesteps.clone()
                timesteps[context_mask] = _clean_timestep
            else:
                # original: one timestep per object, then repeat for each part
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=configs["train"]["weighting_scheme"],
                    batch_size=num_objects,
                    logit_mean=configs["train"]["logit_mean"],
                    logit_std=configs["train"]["logit_std"],
                    mode_scale=configs["train"]["mode_scale"],
                )
                indices = (u * noise_scheduler.config.num_train_timesteps).long()
                timesteps = noise_scheduler.timesteps[indices].to(accelerator.device) # [M, ]
                # Repeat the timesteps for each part
                timesteps = timesteps.repeat_interleave(num_parts) # [N, ]
                context_mask = None

            # When force_fp32 is enabled, compute sigmas/noisy-latents/target in fp32
            # to avoid fp16 overflow (e.g. 1/sigma → Inf at small sigma values)
            if force_fp32:
                sigmas = get_sigmas(timesteps, len(latents.shape), torch.float32)
                latents = latents.float()
                noise = noise.float()
            else:
                sigmas = get_sigmas(timesteps, len(latents.shape), weight_dtype)
            sigmas = get_sigmas(timesteps, len(latents.shape), torch.float32 if force_fp32 else weight_dtype)
            noisy_latents = (1. - sigmas) * latents + sigmas * noise
            matrix_metadata = None
            if matrix_training_active:
                if "num_frames" not in batch or "num_spatial_parts" not in batch:
                    raise ValueError("inference_matrix requires physics spatiotemporal grid batches")
                noisy_latents, noise, timesteps, sigmas, context_mask, matrix_metadata = prepare_matrix_training(
                    latents, batch["num_frames"], batch["num_spatial_parts"],
                    batch.get("motion_type_ids"), matrix_scheduler, matrix_training_cfg,
                    matrix_active_mix_steps,
                )
                matrix_metadata["rollout_local"] = rollout_local
                matrix_metadata["rollout_full"] = rollout_full
            latent_model_input = noisy_latents.to(weight_dtype)

            # Note: CFG dropout is applied via gating above, so no in-place
            # replacement here. This preserves the autograd path even when
            # the effective contribution is zero.

            # print(f"latent_model_input.shape = {latent_model_input.shape}, "
            #       f"timesteps.shape = {timesteps.shape}, "
            #       f"sigmas.shape = {sigmas.shape}, "
            #       f"timesteps = {timesteps[:10]}, "
            #       f"num_parts = {num_parts}, "
            #       f"surfaces.shape = {part_surfaces.shape}, "
            #       f"images.shape = {images_hw3.shape}, "
            #       f"pixel_values.shape = {pixel_values.shape}, "
            #       f"image_embeds.shape = {image_embeds.shape}"
            # )

            # Compose attention kwargs for 3D/4D
            ones = torch.ones_like(num_parts).to(device=accelerator.device)
            
            attn_kwargs = {"num_parts": num_parts, "num_frames": ones}
            if mode == "physics" and "num_frames" in batch and "num_spatial_parts" in batch:
                attn_kwargs = {
                    "num_frames": batch["num_frames"].to(accelerator.device),
                    "num_parts": batch["num_spatial_parts"].to(accelerator.device),
                    "layout": "frame_major",
                    "mixing_mode": mixing_mode,
                }
            elif use_4d:
                attn_kwargs = {"num_frames": num_parts, "num_parts": ones}
            elif is_single_object_step:
                attn_kwargs = {"num_parts": ones, "num_frames": ones}

            if matrix_metadata is not None:
                attn_kwargs["inference_matrix"] = matrix_metadata


            representation_alignment_step_active = (
                representation_alignment_active
                and representation_alignment_projector is not None
                and mode in representation_alignment_modes
            )

            motion_type_ids = batch.get("motion_type_ids", None)
            if enable_motion_type_embedding:
                # Legacy 3D/4D datasets predate physical motion labels.  Some
                # frame-based samples expose an empty tensor rather than
                # omitting the key, which must not be forwarded as a zero-size
                # conditioning batch.  Give those established modes explicit
                # semantics while requiring physics data to stay fully labeled.
                if motion_type_ids is None or motion_type_ids.numel() == 0:
                    if mode == "physics":
                        raise ValueError(
                            "Physics batch has no motion_type_ids; rigid/static/deformable "
                            "labels are required when motion-type conditioning is enabled"
                        )
                    default_motion_type = 2 if mode == "4d" else 0
                    motion_type_ids = torch.full(
                        (latent_model_input.shape[0],),
                        default_motion_type,
                        device=accelerator.device,
                        dtype=torch.long,
                    )
                else:
                    motion_type_ids = motion_type_ids.to(
                        device=accelerator.device, dtype=torch.long
                    ).reshape(-1)
                    if motion_type_ids.shape[0] != latent_model_input.shape[0]:
                        raise ValueError(
                            f"{mode} batch has {motion_type_ids.shape[0]} motion labels "
                            f"for {latent_model_input.shape[0]} latent banks"
                        )

            transformer_forward_kwargs = {
                "hidden_states": latent_model_input,
                "timestep": timesteps,
                "encoder_hidden_states": image_embeds,
                "attention_kwargs": attn_kwargs,
                "motion_type_ids": motion_type_ids,
                "return_representation_features": representation_alignment_step_active,
                "representation_feature_block_ids": representation_alignment_block_ids if representation_alignment_step_active else None,
            }
            if image_embeds_spatial is not None:
                transformer_forward_kwargs["encoder_hidden_states_temporal"] = image_embeds
                transformer_forward_kwargs["encoder_hidden_states_spatial"] = image_embeds_spatial

            transformer_output = _profiled_transformer_forward(
                **transformer_forward_kwargs,
            )
            model_pred = transformer_output.sample
            _debug_timing("transformer")

            # Keep a copy of the raw model predictions for consistency loss

            representation_alignment_loss = torch.tensor(0.0, device=accelerator.device, dtype=torch.float32)
            representation_alignment_direct_loss = torch.tensor(0.0, device=accelerator.device, dtype=torch.float32)
            representation_alignment_relational_loss = torch.tensor(0.0, device=accelerator.device, dtype=torch.float32)
            representation_alignment_weight_mean = torch.tensor(0.0, device=accelerator.device, dtype=torch.float32)
            representation_alignment_pair_count = torch.tensor(0, device=accelerator.device, dtype=torch.long)
            representation_alignment_block_count = torch.tensor(0, device=accelerator.device, dtype=torch.long)
            if representation_alignment_step_active:
                representation_features = transformer_output.representation_features or {}
                projected_representation_features = representation_alignment_projector(representation_features)
                representation_alignment_loss, representation_alignment_terms = _compute_representation_alignment_loss(
                    projected_features=projected_representation_features,
                    target_latents=latents,
                    num_parts=num_parts,
                    num_frames=batch.get("num_frames"),
                    num_spatial_parts=batch.get("num_spatial_parts"),
                    sigmas=sigmas,
                    direct_weight=representation_alignment_direct_weight,
                    relational_weight=representation_alignment_relational_weight,
                    sigma_power=representation_alignment_sigma_power,
                    max_sigma=representation_alignment_max_sigma,
                    fallback_consecutive=representation_alignment_fallback_consecutive,
                    skip_first_spatial_parts=representation_alignment_skip_first_spatial_parts,
                    return_loss_components=gradient_interference_enabled,
                )
                representation_alignment_direct_loss = representation_alignment_terms["direct"]
                representation_alignment_relational_loss = representation_alignment_terms["relational"]
                representation_alignment_weight_mean = representation_alignment_terms["weight"]
                representation_alignment_pair_count = representation_alignment_terms["pairs"]
                representation_alignment_block_count = representation_alignment_terms["blocks"]
            if configs["train"]["training_objective"] == "x0":  # Section 5 of https://arxiv.org/abs/2206.00364
                model_pred = model_pred.float() * (-sigmas) + noisy_latents  # predicted x_0
                target = latents
            elif configs["train"]["training_objective"] == 'v':  # flow matching
                target = noise - latents
            elif configs["train"]["training_objective"] == '-v':  # reverse flow matching
                # The training objective for TripoSG is the reverse of the flow matching objective. 
                # It uses "different directions", i.e., the negative velocity. 
                # This is probably a mistake in engineering, not very harmful. 
                # In TripoSG's rectified flow scheduler, prev_sample = sample + (sigma - sigma_next) * model_output
                # See TripoSG's scheduler https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/schedulers/scheduling_rectified_flow.py#L296
                # While in diffusers's flow matching scheduler, prev_sample = sample + (sigma_next - sigma) * model_output
                # See https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py#L454
                target = latents - noise
            else:
                raise ValueError(f"Unknown training objective [{configs['train']['training_objective']}]")

            # For these weighting schemes use a uniform timestep sampling, so post-weight the loss
            weighting = compute_loss_weighting_for_sd3(
                configs["train"]["weighting_scheme"],
                sigmas
            )

            diff_loss = weighting * tF.mse_loss(model_pred.float(), target.float(), reduction="none")
            diff_loss = diff_loss.mean(dim=list(range(1, len(diff_loss.shape))))  # [N]

            # Intra-object consecutive consistency loss on raw model predictions
            if context_mask is not None:
                # target-only reduction for diffusion loss
                target_mask = (~context_mask).to(diff_loss.dtype)
                denom = target_mask.sum().clamp_min(1.0)
                base_loss = (diff_loss * target_mask).sum() / denom
            else:
                base_loss = diff_loss.mean()

            gradient_interference_logs = {}
            gradient_interference_step_active = (
                gradient_interference_enabled
                and representation_alignment_step_active
                and accelerator.sync_gradients
                and global_update_step + 1 >= gradient_interference_next_update
            )
            if gradient_interference_step_active:
                weighted_probe_losses = {}
                if representation_alignment_step_active:
                    if representation_alignment_direct_weight > 0.0:
                        weighted_probe_losses["direct"] = representation_alignment_terms["weighted_direct"]
                    if representation_alignment_relational_weight > 0.0:
                        weighted_probe_losses["relational"] = representation_alignment_terms["weighted_relational"]
                probe_metrics = probe_loss_gradients(
                    base_loss, weighted_probe_losses, gradient_interference_probe_params,
                    loss_scale=accelerator.scaler.get_scale() if accelerator.scaler is not None else 1.0,
                )
                gradient_interference_logs = {
                    f"gradient_interference/{key}": value for key, value in probe_metrics.items()
                }
                source = physics_source_name if mode == "physics" else mode
                gradient_interference_logs.update({
                    f"gradient_interference/by_source/{source}/{key}": value
                    for key, value in probe_metrics.items()
                })
                gradient_interference_logs.update({
                    "gradient_interference/sampled_microbatch": 1,
                    "gradient_interference/rank": accelerator.process_index,
                    "gradient_interference/source": source,
                    "gradient_interference/probe_scalars": sum(p.numel() for p in gradient_interference_probe_params),
                })
                gradient_interference_next_update = global_update_step + 1 + gradient_interference_every_n_steps

            loss = base_loss
            if representation_alignment_step_active:
                loss = loss + representation_alignment_loss

            # Ensure optional embedding parameters participate every step to keep DDP reductions consistent.
            base_transformer = _unwrap_transformer_for_attn()
            zero_refs = []
            for attr in (
                "frame_embedding",
                "motion_type_embedding",
                "dynamic_embedding",
                "dynamic_embedding_per_block",
                "static_embedding",
                "static_embedding_per_block",
                "part_embedding",
                "instance_type_embedding",
                "object_id_embedding",
            ):
                module = getattr(base_transformer, attr, None)
                if module is None:
                    continue
                if hasattr(module, "parameters"):
                    zero_refs.extend(param for param in module.parameters() if param.requires_grad)
                elif hasattr(module, "weight") and getattr(module.weight, "requires_grad", False):
                    zero_refs.append(module.weight)
                elif torch.is_tensor(module) and getattr(module, "requires_grad", False):
                    zero_refs.append(module)
            if zero_refs:
                zero_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
                for ref in zero_refs:
                    zero_loss = zero_loss + ref.sum() * 0.0
                loss = loss + zero_loss

            aux_zero_refs = []
            for aux_head in (representation_alignment_projector,):
                if aux_head is None:
                    continue
                aux_zero_refs.extend(param for param in aux_head.parameters() if param.requires_grad)
            if aux_zero_refs:
                aux_zero_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
                for ref in aux_zero_refs:
                    aux_zero_loss = aux_zero_loss + ref.sum() * 0.0
                loss = loss + aux_zero_loss

            # Skip this batch if loss is NaN/Inf on any rank.
            # We clear gradients to avoid carrying partial accumulation forward.
            finite_int = torch.isfinite(loss.detach()).to(device=accelerator.device, dtype=torch.int32)
            if accelerator.num_processes > 1:
                finite_int = accelerator.reduce(finite_int, reduction="min")
            if finite_int.item() == 0:
                nonfinite_retry_count += 1
                _discard_pending_update()
                loss_log_window.clear()
                batch_log_window.clear()
                if nonfinite_retry_count == 1 or nonfinite_retry_count >= max_nonfinite_retries:
                    def _finite_summary(name: str, value: Optional[torch.Tensor]) -> str:
                        if value is None:
                            return f"{name}=None"
                        detached = value.detach().float()
                        finite = torch.isfinite(detached)
                        finite_values = detached[finite]
                        max_abs = (
                            finite_values.abs().amax().item()
                            if finite_values.numel() > 0 else float("nan")
                        )
                        return (
                            f"{name}[shape={tuple(detached.shape)},"
                            f"finite={int(finite.sum().item())}/{detached.numel()},"
                            f"max_abs_finite={max_abs:.6g}]"
                        )

                    base_transformer = _unwrap_transformer_for_attn()
                    logger.error(
                        "Non-finite loss diagnostics: "
                        + "; ".join((
                            _finite_summary("model_pred", model_pred),
                            _finite_summary("base_loss", base_loss),
                            _finite_summary("total_loss", loss),
                        ))
                    )
                if nonfinite_retry_count >= max_nonfinite_retries:
                    raise RuntimeError(
                        f"Non-finite loss persisted for {nonfinite_retry_count} consecutive micro-steps "
                        f"at update [{global_update_step:06d}] in mode [{mode}]. "
                        "Stopping instead of retrying forever. Disable newly added conditioning paths or lower precision-sensitive settings."
                    )
                logger.warning(
                    f"Non-finite loss detected at update [{global_update_step:06d}] in mode [{mode}]; "
                    "discarded accumulated gradients and restarting this optimizer step."
                )
                continue

            nonfinite_retry_count = 0
            mode_loss_window = loss_log_window.setdefault(
                mode, {"loss": [], "loss_base": []}
            )
            mode_loss_window["loss"].append(loss.detach())
            mode_loss_window["loss_base"].append(base_loss.detach())

            # Keep the existing mean-of-microbatch-losses objective: smaller
            # physics batches must not silently reduce the configured physics mix.
            target_count = (~context_mask).sum() if context_mask is not None else latents.new_tensor(latents.shape[0])
            batch_log_window.append(torch.stack((
                target_count.new_tensor(latents.shape[0]), target_count,
                target_count.new_tensor(1),
            )).detach().float())

            # Backpropagate
            accelerator.backward(loss)
            _debug_timing("backward")
            if accelerator.sync_gradients:
                clip_params = [param for group in optimizer.param_groups for param in group["params"]]
                accelerator.clip_grad_norm_(clip_params, args.max_grad_norm)
                _debug_timing("clip")

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            _debug_timing("optim")

        # Checks if the accelerator has performed an optimization step behind the scenes
        if accelerator.sync_gradients:
            # Average every microbatch that contributed to this optimizer
            # update, preserving separate values for every mode encountered.
            batch_totals = accelerator.gather(
                torch.stack(batch_log_window).sum(dim=0).view(1, 3)
            ).mean(dim=0)
            batch_log_window.clear()
            mode_losses_for_log = {}
            all_window_losses = []
            all_window_base_losses = []
            for logged_mode, values in loss_log_window.items():
                local_loss = torch.stack(values["loss"]).mean()
                local_base = torch.stack(values["loss_base"]).mean()
                mode_losses_for_log[logged_mode] = {
                    "loss": accelerator.gather(local_loss).mean().item(),
                    "loss_base": accelerator.gather(local_base).mean().item(),
                }
                all_window_losses.extend(values["loss"])
                all_window_base_losses.extend(values["loss_base"])
            loss = accelerator.gather(torch.stack(all_window_losses).mean()).mean()
            base_loss_for_log = accelerator.gather(
                torch.stack(all_window_base_losses).mean()
            ).mean()
            loss_log_window.clear()

            logs = {
                "loss": loss.item(),
                "loss_base": base_loss_for_log.item(),
                "lr": lr_scheduler.get_last_lr()[0],
                "batch/banks_per_update_per_gpu": batch_totals[0].item(),
                "batch/targets_per_update_per_gpu": batch_totals[1].item(),
                "batch/microbatches_per_update": batch_totals[2].item(),
            }
            logs.update(gradient_interference_logs)
            if representation_alignment_step_active:
                rep_pair_count = accelerator.gather(representation_alignment_pair_count.detach()).sum()
                rep_block_count = accelerator.gather(representation_alignment_block_count.detach()).sum()
                logs.update({
                    "loss_representation_alignment": representation_alignment_loss.item(),
                    "loss_representation_alignment_direct": representation_alignment_direct_loss.item(),
                    "loss_representation_alignment_relational": representation_alignment_relational_loss.item(),
                    "representation_alignment_weight": representation_alignment_weight_mean.item(),
                    "representation_alignment_pairs": int(rep_pair_count.item()),
                    "representation_alignment_blocks": int(rep_block_count.item()),
                })
            if use_ema_for_transformer:
                ema_transformer.step(transformer.parameters())
                logs.update({"ema": ema_transformer.cur_decay_value})

            progress_bar.set_postfix(**logs)
            progress_bar.update(1)
            global_update_step += 1

            msg = (
                f"[{global_update_step:06d} / {display_total_steps:06d}] "
                f"loss: {logs['loss']:.4f}, lr: {logs['lr']:.2e}, mode: {mode}"
            )
            if "loss_base" in logs:
                msg += f", loss_base: {logs['loss_base']:.4f}"
            if 'loss_representation_alignment' in logs:
                msg += (
                    f", loss_repr_align: {logs['loss_representation_alignment']:.4f}"
                    f" (direct: {logs['loss_representation_alignment_direct']:.4f}, "
                    f"rel: {logs['loss_representation_alignment_relational']:.4f}, "
                    f"pairs: {logs['representation_alignment_pairs']})"
                )
            if "gradient_interference/representation/cosine" in logs:
                msg += (
                    f", repr_grad_probe[{logs['gradient_interference/source']}]: ("
                    f"ratio={logs['gradient_interference/representation/norm_ratio']:.4g}, "
                    f"cos={logs['gradient_interference/representation/cosine']:.4f}, "
                    f"valid={logs['gradient_interference/representation/cosine_valid']})"
                )
            if use_ema_for_transformer and 'ema' in logs:
                msg += f", ema: {logs['ema']:.4f}"
            logger.info(msg)

            # Log the training progress
            if (
                global_update_step % configs["train"]["log_freq"] == 0 
                or global_update_step == 1
                or bool(gradient_interference_logs)
                or global_update_step % updated_steps_per_epoch == 0 # last step of an epoch
                or (
                    gpu_memory_logging
                    and global_update_step % gpu_memory_log_freq == 0
                )
            ):  
                if accelerator.is_main_process:
                    to_log = {
                        "training/loss": logs["loss"],
                        "training/loss_base": logs["loss_base"],
                        "training/lr": logs["lr"],
                    }
                    for logged_mode, mode_values in mode_losses_for_log.items():
                        to_log[f"training_{logged_mode}/loss"] = mode_values["loss"]
                        to_log[f"training_{logged_mode}/loss_base"] = mode_values["loss_base"]
                    for key, value in logs.items():
                        if key.startswith(("gradient_interference/", "batch/")):
                            to_log[f"training/{key}"] = value
                    if (
                        gpu_memory_logging
                        and global_update_step % gpu_memory_log_freq == 0
                        and torch.cuda.is_available()
                    ):
                        gib = float(1024 ** 3)
                        allocated = torch.cuda.memory_allocated(accelerator.device)
                        reserved = torch.cuda.memory_reserved(accelerator.device)
                        peak_allocated = torch.cuda.max_memory_allocated(accelerator.device)
                        peak_reserved = torch.cuda.max_memory_reserved(accelerator.device)
                        device_free, device_total = torch.cuda.mem_get_info(accelerator.device)
                        to_log.update({
                            "training/gpu_memory_allocated_gib": allocated / gib,
                            "training/gpu_memory_reserved_gib": reserved / gib,
                            "training/gpu_memory_peak_allocated_gib": peak_allocated / gib,
                            "training/gpu_memory_peak_reserved_gib": peak_reserved / gib,
                            "training/gpu_device_used_gib": (device_total - device_free) / gib,
                            "training/gpu_device_total_gib": device_total / gib,
                        })
                        # With logging enabled, keep the peak window intact over
                        # gradient-accumulation microbatches. The next record
                        # then reports the high-water mark since this sample.
                        torch.cuda.reset_peak_memory_stats(accelerator.device)
                    if "loss_representation_alignment" in logs:
                        to_log.update({
                            "training/loss_representation_alignment": logs["loss_representation_alignment"],
                            "training/loss_representation_alignment_direct": logs["loss_representation_alignment_direct"],
                            "training/loss_representation_alignment_relational": logs["loss_representation_alignment_relational"],
                            "training/representation_alignment_weight": logs["representation_alignment_weight"],
                            "training/representation_alignment_pairs": logs["representation_alignment_pairs"],
                            "training/representation_alignment_blocks": logs["representation_alignment_blocks"],
                        })
                    tracker.log(to_log, step=global_update_step)
                    if use_ema_for_transformer:
                        tracker.log({
                            "training/ema": logs["ema"]
                        }, step=global_update_step)

            # Save checkpoint
            save_freq = configs["train"]["save_freq"]
            save_freq_epoch = configs["train"]["save_freq_epoch"]
            save_final_checkpoint = bool(configs["train"].get("save_final_checkpoint", True))
            save_freq_epoch_steps = save_freq_epoch * updated_steps_per_epoch
            if (
                (save_freq > 0 and global_update_step % save_freq == 0)  # 1. every `save_freq` steps
                or (save_freq_epoch_steps > 0 and global_update_step % save_freq_epoch_steps == 0)  # 2. every `save_freq_epoch` epochs
                or (save_final_checkpoint and global_update_step == total_updated_steps) # 3. final step
                # or global_update_step == 1 # 4. first step
            ): 

                gc.collect()
                if accelerator.distributed_type == accelerate.utils.DistributedType.DEEPSPEED:
                    # DeepSpeed requires saving weights on every device; saving weights only on the main process would cause issues
                    accelerator.save_state(os.path.join(ckpt_dir, f"{global_update_step:06d}"))
                elif accelerator.is_main_process:
                    accelerator.save_state(os.path.join(ckpt_dir, f"{global_update_step:06d}"))
                accelerator.wait_for_everyone()  # ensure all processes have finished saving
                gc.collect()

            # Evaluate on the validation set
            early_eval_freq = configs["train"]["early_eval_freq"]
            early_eval = configs["train"]["early_eval"]
            eval_freq = configs["train"]["eval_freq"]
            eval_freq_epoch = configs["train"]["eval_freq_epoch"]
            eval_freq_epoch_steps = eval_freq_epoch * updated_steps_per_epoch
            if args.max_val_steps > 0 and (
                (early_eval_freq > 0 and global_update_step % early_eval_freq == 0 and global_update_step < early_eval)  # 1. more frequently at the beginning
                or (eval_freq > 0 and global_update_step % eval_freq == 0)  # 2. every `eval_freq` steps
                or (eval_freq_epoch_steps > 0 and global_update_step % eval_freq_epoch_steps == 0)  # 3. every `eval_freq_epoch` epochs
                or global_update_step == total_updated_steps # 4. last step of an epoch
                or (global_update_step == 1 and not args.offline_wandb) # 5. first step
            ):  

                # Use EMA parameters for evaluation
                if use_ema_for_transformer:
                    # Store the Transformer parameters temporarily and load the EMA parameters to perform inference
                    ema_transformer.store(transformer.parameters())
                    ema_transformer.copy_to(transformer.parameters())

                transformer.eval()

                try:
                    log_validation(
                        val_loader_3d, random_val_loader_3d,
                        val_loader_4d, random_val_loader_4d,
                        feature_extractor_dinov2, image_encoder_dinov2,
                        vae, transformer,
                        global_update_step, eval_dir,
                        accelerator, logger,
                        args, configs, tracker
                    )
                except Exception:
                    # Keep training alive even if validation unexpectedly fails on some rank.
                    logger.exception("Validation failed unexpectedly; skipping this validation cycle.")
                    accelerator.wait_for_everyone()
                finally:
                    if use_ema_for_transformer:
                        # Switch back to the original Transformer parameters
                        ema_transformer.restore(transformer.parameters())
                    torch.cuda.empty_cache()
                    gc.collect()

@torch.no_grad()
def log_validation(
    dataloader_3d, random_dataloader_3d,
    dataloader_4d, random_dataloader_4d,
    feature_extractor_dinov2, image_encoder_dinov2,
    vae, transformer, 
    global_step, eval_dir,
    accelerator, logger,  
    args, configs, tracker
):  

    if args.val_only_rank0 and not accelerator.is_main_process:
        accelerator.wait_for_everyone()
        return

    val_noise_scheduler = RectifiedFlowScheduler.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"],
        subfolder="scheduler"
    )
    target_image_size = configs["train"].get("dino_preprocess_size", None)
    target_image_size = int(target_image_size) if target_image_size is not None else None

    # Build both pipelines sharing the same underlying transformer
    unwrapped_transformer = accelerator.unwrap_model(transformer)
    pipeline_3d = PartCrafterPipeline(
        vae=vae,
        transformer=unwrapped_transformer,
        scheduler=val_noise_scheduler,
        feature_extractor_dinov2=feature_extractor_dinov2,
        image_encoder_dinov2=image_encoder_dinov2,
    )
    pipeline_4d = FourDCrafterPipeline(
        vae=vae,
        transformer=unwrapped_transformer,
        scheduler=val_noise_scheduler,
        feature_extractor_dinov2=feature_extractor_dinov2,
        image_encoder_dinov2=image_encoder_dinov2,
    )

    pipeline_3d.set_progress_bar_config(disable=True)
    pipeline_4d.set_progress_bar_config(disable=True)
    # pipeline.enable_xformers_memory_efficient_attention()

    if args.seed >= 0:
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)
    else:
        generator = None
        

    val_progress_bar = tqdm(
        range((len(dataloader_3d) + len(dataloader_4d)) // 2) if args.max_val_steps is None else range(args.max_val_steps),
        desc=f"Validation [{global_step:06d}]",
        ncols=125,
        disable=not accelerator.is_main_process
    )

    medias_dictlist, metrics_dictlist = defaultdict(list), defaultdict(list)

    val_dataloader_3d, random_val_dataloader_3d = yield_forever(dataloader_3d), yield_forever(random_dataloader_3d)
    val_dataloader_4d, random_val_dataloader_4d = yield_forever(dataloader_4d), yield_forever(random_dataloader_4d)
    sample_timeout_sec = float(configs["val"].get("sample_timeout_seconds", 90.0))
    requested_signal_timeout = bool(configs["val"].get("use_signal_sample_timeout", False))
    enable_signal_timeout = (
        requested_signal_timeout
        and sample_timeout_sec > 0
        and hasattr(signal, "setitimer")
        and hasattr(signal, "ITIMER_REAL")
        and os.name != "nt"
    )
    if sample_timeout_sec > 0 and requested_signal_timeout and accelerator.is_main_process:
        if enable_signal_timeout:
            logger.warning(
                "Validation sample timeout is using SIGALRM interruption. "
                "Set val.use_signal_sample_timeout=false to use safe elapsed-time checks."
            )
        else:
            logger.warning(
                "Validation sample timeout requested SIGALRM interruption, but this runtime does not support it. "
                "Falling back to safe elapsed-time checks."
            )

    def _raise_if_sample_timed_out(sample_start_time: float, stage_name: str) -> None:
        if sample_timeout_sec <= 0:
            return
        elapsed = time.perf_counter() - sample_start_time
        if elapsed > sample_timeout_sec:
            raise ValidationSampleTimeout(
                f"Validation sample exceeded {sample_timeout_sec:.1f} seconds during {stage_name} "
                f"(elapsed {elapsed:.2f}s)."
            )

    def _start_sample_timeout() -> Optional[Any]:
        if not enable_signal_timeout:
            return None

        def _timeout_handler(signum, frame):
            raise ValidationSampleTimeout(
                f"Validation sample exceeded {sample_timeout_sec:.1f} seconds."
            )

        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, sample_timeout_sec)
        return previous_handler

    def _clear_sample_timeout(previous_handler: Optional[Any]) -> None:
        if previous_handler is None:
            return
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)

    val_step = 0
    while val_step < args.max_val_steps:
        sample_start_time = time.perf_counter()
        sample_timed_out = False
        sample_skip_reason = ""
        timeout_prev_handler = None
        N: Optional[int] = None
        use_4d = False
        sample_medias_dictlist, sample_metrics_dictlist = defaultdict(list), defaultdict(list)
        parts_chamfer_distances = torch.zeros(1, device=accelerator.device)
        parts_f_scores = torch.zeros(1, device=accelerator.device)

        try:
            timeout_prev_handler = _start_sample_timeout()

            # randomly select between 3D and 4D validation batches
            use_4d = (torch.rand(1).item() < 0.5)
            if val_step < args.max_val_steps // 2:
                # deterministic half
                batch = next(val_dataloader_4d if use_4d else val_dataloader_3d)
            else:
                batch = next(random_val_dataloader_4d if use_4d else random_val_dataloader_3d)

            images = batch["images"]
            if len(images.shape) == 5:
                images = images[0] # (1, N, H, W, 3) -> (N, H, W, 3)
            images = [Image.fromarray(image) for image in images.cpu().numpy()]
            part_surfaces = batch["part_surfaces"].cpu().numpy()
            if len(part_surfaces.shape) == 4:
                part_surfaces = part_surfaces[0] # (1, N, P, 6) -> (N, P, 6)

            N = len(images)
            preprocess_kwargs = {
                "images": images,
                "return_tensors": "pt",
            }
            if target_image_size is not None:
                target_size = {"height": target_image_size, "width": target_image_size}
                preprocess_kwargs["size"] = target_size
                preprocess_kwargs["crop_size"] = target_size
                preprocess_kwargs["do_resize"] = True
                preprocess_kwargs["do_center_crop"] = False
            pixel_values = feature_extractor_dinov2(**preprocess_kwargs).pixel_values
            if target_image_size is not None and pixel_values.shape[-2:] != (target_image_size, target_image_size):
                pixel_values = tF.interpolate(
                    pixel_values,
                    size=(target_image_size, target_image_size),
                    mode="bilinear",
                    align_corners=False,
                )
            _raise_if_sample_timed_out(sample_start_time, "input preprocessing")

            val_progress_bar.set_postfix(
                {"num_parts": N}
            )

            # Build attention maps for switching inside validation
            spatial_ids = configs["model"]["transformer"].get("spatial_global_attn_block_ids", configs["model"]["transformer"].get("global_attn_block_ids", []))
            spatial_ids = list(spatial_ids) if spatial_ids is not None else []
            temporal_ids = configs["model"]["transformer"].get("temporal_global_attn_block_ids", configs["model"]["transformer"].get("global_attn_block_ids", []))
            temporal_ids = list(temporal_ids) if temporal_ids is not None else []
            def _build_attn_processor_map_local(model, active_ids):
                d = {}
                for layer_id in range(model.config.num_layers):
                    for attn_id in [1, 2]:
                        key = f'blocks.{layer_id}.attn{attn_id}.processor'
                        d[key] = PartFrameCrafterAttnProcessor() if layer_id in (active_ids or []) else TripoSGAttnProcessor2_0()
                return d

            with torch.autocast("cuda", torch.float16):
                for guidance_scale in sorted(args.val_guidance_scales):
                    _raise_if_sample_timed_out(sample_start_time, f"guidance_scale={guidance_scale:.1f} setup")

                    # Switch attention processors and ids for this mode
                    if use_4d:
                        unwrapped_transformer.set_attn_processor(_build_attn_processor_map_local(unwrapped_transformer, temporal_ids))
                        unwrapped_transformer.global_attn_block_ids = list(temporal_ids)
                        pred_part_meshes = pipeline_4d(
                            pixel_values,
                            num_inference_steps=configs['val']['num_inference_steps'],
                            num_tokens=configs['model']['vae']['num_tokens'],
                            guidance_scale=guidance_scale, 
                            attention_kwargs={"num_frames": N, "num_parts": 1},
                            generator=generator,
                            max_num_expanded_coords=configs['val']['max_num_expanded_coords'],
                            use_flash_decoder=configs['val']['use_flash_decoder'],
                        ).meshes
                    else:
                        unwrapped_transformer.set_attn_processor(_build_attn_processor_map_local(unwrapped_transformer, spatial_ids))
                        unwrapped_transformer.global_attn_block_ids = list(spatial_ids)
                        pred_part_meshes = pipeline_3d(
                            pixel_values,
                            num_inference_steps=configs['val']['num_inference_steps'],
                            num_tokens=configs['model']['vae']['num_tokens'],
                            guidance_scale=guidance_scale, 
                            attention_kwargs={"num_parts": N, "num_frames": 1},
                            generator=generator,
                            max_num_expanded_coords=configs['val']['max_num_expanded_coords'],
                            use_flash_decoder=configs['val']['use_flash_decoder'],
                        ).meshes
                    _raise_if_sample_timed_out(sample_start_time, f"guidance_scale={guidance_scale:.1f} generation")

                    # Save the generated meshes
                    if accelerator.is_main_process:
                        mode_str = "4d" if use_4d else "3d"
                        local_eval_dir = os.path.join(eval_dir, f"{global_step:06d}", mode_str, f"guidance_scale_{guidance_scale:.1f}")
                        os.makedirs(local_eval_dir, exist_ok=True)
                        rendered_images_list, rendered_normals_list = [], []
                        # 1. save the gt image
                        images[0].save(os.path.join(local_eval_dir, f"{val_step:04d}.png"))
                        # 2. save the generated part meshes
                        for n in range(N):
                            if pred_part_meshes[n] is None:
                                # If the generated mesh is None (decoing error), use a dummy mesh
                                pred_part_meshes[n] = trimesh.Trimesh(vertices=[[0, 0, 0]], faces=[[0, 0, 0]])
                            pred_part_meshes[n].export(os.path.join(local_eval_dir, f"{val_step:04d}_{n:02d}.glb"))

                        # 3. render the generated mesh and save the rendered images
                        pred_mesh = get_colored_mesh_composition(pred_part_meshes)
                        rendered_images: List[Image.Image] = render_views_around_mesh(
                            pred_mesh, 
                            num_views=configs['val']['rendering']['num_views'],
                            radius=configs['val']['rendering']['radius'],
                        )
                        rendered_normals: List[Image.Image] = render_normal_views_around_mesh(
                            pred_mesh,
                            num_views=configs['val']['rendering']['num_views'],
                            radius=configs['val']['rendering']['radius'],
                        )
                        export_renderings(
                            rendered_images,
                            os.path.join(local_eval_dir, f"{val_step:04d}.gif"),
                            fps=configs['val']['rendering']['fps']
                        )
                        export_renderings(
                            rendered_normals,
                            os.path.join(local_eval_dir, f"{val_step:04d}_normals.gif"),
                            fps=configs['val']['rendering']['fps']
                        )
                        rendered_images_list.append(rendered_images)
                        rendered_normals_list.append(rendered_normals)
                        # Build a paired GIF cycling each condition image with the rotating render
                        paired_frames = []
                        for cond_img in images:
                            for frame in rendered_images:
                                w = cond_img.width + frame.width
                                h = max(cond_img.height, frame.height)
                                canvas = Image.new("RGB", (w, h), (255, 255, 255))
                                canvas.paste(cond_img, (0, 0))
                                canvas.paste(frame, (cond_img.width, 0))
                                paired_frames.append(canvas)
                        export_renderings(
                            paired_frames,
                            os.path.join(local_eval_dir, f"{val_step:04d}_paired.gif"),
                            fps=configs['val']['rendering']['fps']
                        )
                        _raise_if_sample_timed_out(sample_start_time, f"guidance_scale={guidance_scale:.1f} rendering")

                        sample_medias_dictlist[f"guidance_scale_{guidance_scale:.1f}/gt_image"] += [images[0]] # List[Image.Image] TODO: support batch size > 1
                        sample_medias_dictlist[f"guidance_scale_{guidance_scale:.1f}/pred_rendered_images"] += rendered_images_list # List[List[Image.Image]]
                        sample_medias_dictlist[f"guidance_scale_{guidance_scale:.1f}/pred_rendered_normals"] += rendered_normals_list # List[List[Image.Image]]

                    ################################ Compute generation metrics ################################

                    parts_chamfer_distances, parts_f_scores = [], []

                    for n in range(N):
                        # gt_part_surface = part_surfaces[n]
                        # pred_part_mesh = pred_part_meshes[n]
                        # if pred_part_mesh is None:
                        #     # If the generated mesh is None (decoing error), use a dummy mesh
                        #     pred_part_mesh = trimesh.Trimesh(vertices=[[0, 0, 0]], faces=[[0, 0, 0]])
                        # part_cd, part_f = compute_cd_and_f_score_in_training(
                        #     gt_part_surface, pred_part_mesh,
                        #     num_samples=configs['val']['metric']['cd_num_samples'],
                        #     threshold=configs['val']['metric']['f1_score_threshold'],
                        #     metric=configs['val']['metric']['cd_metric']
                        # )
                        # # avoid nan
                        # part_cd = configs['val']['metric']['default_cd'] if np.isnan(part_cd) else part_cd
                        # part_f = configs['val']['metric']['default_f1'] if np.isnan(part_f) else part_f
                        # parts_chamfer_distances.append(part_cd)
                        # parts_f_scores.append(part_f)

                        # TODO: Fix this
                        # Disable chamfer distance and F1 score for now
                        parts_chamfer_distances.append(0.0)
                        parts_f_scores.append(0.0)

                    parts_chamfer_distances = torch.tensor(parts_chamfer_distances, device=accelerator.device)
                    parts_f_scores = torch.tensor(parts_f_scores, device=accelerator.device)

                    sample_metrics_dictlist[f"parts_chamfer_distance_cfg{guidance_scale:.1f}"].append(parts_chamfer_distances.mean())
                    sample_metrics_dictlist[f"parts_f_score_cfg{guidance_scale:.1f}"].append(parts_f_scores.mean())
                    _raise_if_sample_timed_out(sample_start_time, f"guidance_scale={guidance_scale:.1f} metrics")
        except ValidationSampleTimeout as e:
            sample_timed_out = True
            sample_skip_reason = str(e)
        except Exception:
            sample_timed_out = True
            sample_skip_reason = "validation sample failed unexpectedly"
            logger.exception(
                f"Validation [{val_step:02d}/{args.max_val_steps:02d}] failed unexpectedly. Skipping sample."
            )
        finally:
            _clear_sample_timeout(timeout_prev_handler)

        sample_elapsed = time.perf_counter() - sample_start_time
        if sample_timeout_sec > 0 and (sample_elapsed > sample_timeout_sec) and (not sample_timed_out):
            sample_timed_out = True
            sample_skip_reason = f"sample exceeded {sample_timeout_sec:.1f}s"

        if sample_timed_out:
            if accelerator.is_main_process:
                skipped_dir = os.path.join(eval_dir, f"{global_step:06d}", "skipped")
                os.makedirs(skipped_dir, exist_ok=True)
                dummy_mesh = trimesh.Trimesh(vertices=[[0, 0, 0]], faces=[[0, 0, 0]])
                mode_str = "4d" if use_4d else "3d"
                dummy_mesh.export(os.path.join(skipped_dir, f"{val_step:04d}_{mode_str}.glb"))
            logger.warning(
                f"Validation [{val_step:02d}/{args.max_val_steps:02d}] skipped: "
                f"{sample_skip_reason or 'timed out'} (elapsed {sample_elapsed:.2f}s)."
            )
            val_progress_bar.set_postfix({"num_parts": N if N is not None else 0, "skipped": 1})
            val_step += 1
            val_progress_bar.update(1)
            continue

        for key, value in sample_medias_dictlist.items():
            medias_dictlist[key] += value
        for key, value in sample_metrics_dictlist.items():
            metrics_dictlist[key] += value

        # Only log the last (biggest) cfg metrics in the progress bar
        val_logs = {
            "parts_chamfer_distance": parts_chamfer_distances.mean().item(),
            "parts_f_score": parts_f_scores.mean().item(),
        }
        val_progress_bar.set_postfix(**val_logs)
        logger.info(
            f"Validation [{val_step:02d}/{args.max_val_steps:02d}] " +
            f"parts_chamfer_distance: {val_logs['parts_chamfer_distance']:.4f}, parts_f_score: {val_logs['parts_f_score']:.4f}"
        )
        logger.info(
            f"parts_chamfer_distances: {[f'{x:.4f}' for x in parts_chamfer_distances.tolist()]}"
        )
        logger.info(
            f"parts_f_scores: {[f'{x:.4f}' for x in parts_f_scores.tolist()]}"
        )
        val_step += 1
        val_progress_bar.update(1)

    val_progress_bar.close()

    if accelerator.is_main_process:
        try:
            for key, value in medias_dictlist.items():
                if len(value) == 0:
                    continue
                # Ensure nested directory exists for keys like "3d/guidance_scale_7.0/gt_image"
                nested_dir = os.path.join(eval_dir, f"{global_step:06d}", os.path.dirname(key))
                os.makedirs(nested_dir, exist_ok=True)
                if isinstance(value[0], Image.Image): # assuming gt_image
                    image_grid = make_grid_for_images_or_videos(
                        value, 
                        nrow=configs['val']['nrow'],
                        return_type='pil', 
                    )
                    image_grid.save(os.path.join(eval_dir, f"{global_step:06d}", f"{key}.png"))
                    tracker.log_media(f"validation/{key}", lambda: wandb.Image(image_grid), step=global_step)
                else: # assuming pred_rendered_images or pred_rendered_normals
                    image_grids = make_grid_for_images_or_videos(
                        value, 
                        nrow=configs['val']['nrow'],
                        return_type='ndarray',
                    )
                    tracker.log_media(
                        f"validation/{key}",
                        lambda: wandb.Video(image_grids, fps=configs['val']['rendering']['fps'], format="gif"),
                        step=global_step,
                    )
                    image_grids = [Image.fromarray(image_grid.transpose(1, 2, 0)) for image_grid in image_grids]
                    export_renderings(
                        image_grids, 
                        os.path.join(eval_dir, f"{global_step:06d}", f"{key}.gif"), 
                        fps=configs['val']['rendering']['fps']
                    )

            for k, v in metrics_dictlist.items():
                tracker.log({f"validation/{k}": torch.tensor(v).mean().item()}, step=global_step)
        except Exception:
            logger.exception("Validation media/metrics logging failed; continuing training.")

    accelerator.wait_for_everyone()

if __name__ == "__main__":
    main()
