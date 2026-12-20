#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

usage() {
  echo "Usage: $0 {ST1|ST+DF|ST+DF+RA|IA} --checkpoint PATH [extra train overrides...]" >&2
  echo "Legacy aliases: fgst, fgst_df, fgst_df_repa, iabt." >&2
  echo "The checkpoint is the starting transformer EMA directory for this run." >&2
}

variant="${1:-}"
if [[ -z "$variant" ]]; then usage; exit 2; fi
shift

case "$variant" in
  ST1|st1|fgst) variant=st1 ;;
  'ST+DF'|'st+df'|fgst_df) variant=st_df ;;
  'ST+DF+RA'|'st+df+ra'|fgst_df_repa) variant=st_df_ra ;;
  IA|ia|iabt) variant=ia ;;
  *) usage; exit 2 ;;
esac

extra_args=()
while (($#)); do
  case "$1" in
    --checkpoint)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      PRETRAINED_MODEL_PATH="$2"
      shift 2
      ;;
    *)
      extra_args+=("$1")
      shift
      ;;
  esac
done

: "${PRETRAINED_MODEL_PATH:?Specify the starting checkpoint with --checkpoint PATH or PRETRAINED_MODEL_PATH.}"
export PRETRAINED_MODEL_PATH

DATASET_JSON_ROOT="${DATASET_JSON_ROOT:-$REPO/dataset_json}"
DEFORMINGTHINGS_MANIFEST="${DEFORMINGTHINGS_MANIFEST:-$DATASET_JSON_ROOT/deformingthings.json}"
THREE_D_FRONT_MANIFEST="${THREE_D_FRONT_MANIFEST:-$DATASET_JSON_ROOT/3dfront_augmented_geometry_shell.json}"
OBJAVERSE_MANIFEST="${OBJAVERSE_MANIFEST:-$DATASET_JSON_ROOT/objaverse.json}"
TRAIN_STEPS="${TRAIN_STEPS:-10000}"
export PRETRAINED_MODEL_CKPT="${PRETRAINED_MODEL_CKPT:--1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAX_GPUS="${MAX_GPUS:-1}"
export BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-24}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
export NUM_WORKERS="${NUM_WORKERS:-0}"
export WANDB_START_METHOD="${WANDB_START_METHOD:-thread}"
export TRAIN_STEPS
case "$variant" in
  st1) default_tag=deform_from_base_lr1e5 ;;
  st_df) default_tag=deform_base10k_df_refine10k ;;
  st_df_ra) default_tag=deform_base10k_df_tripo_refine10k ;;
  ia) default_tag=deform_base10k_matrix_teacher_refine10k ;;
esac
export TAG="${TAG:-$default_tag}"

common_args=(
  --seed "${TRAIN_SEED:-123}"
  --max_train_steps "$TRAIN_STEPS"
  optimizer.lr=1e-5
  lr_scheduler.total_steps="$TRAIN_STEPS"
  train.physics_data_prob=0.35
  "train.physics_dataset_jsons=[$DATASET_JSON_ROOT/physics_interaction_support_100_seqnorm_static_clean_rigid_yup.json,$DATASET_JSON_ROOT/physics_cuboids_75_seqnorm_static_masks_clean_rigid_yup.json,$DATASET_JSON_ROOT/physics_train_100_static_seqnorm_32768_clean_rigid_yup.json,$DATASET_JSON_ROOT/physics_kubric_gso_300_v2_focused_masks_clean_rigid_yup.json,$DATASET_JSON_ROOT/physics_partial_visibility_100_seqnorm_static_clean_rigid_yup.json,$DATASET_JSON_ROOT/humoto.json]"
  train.physics_dataset_probs='[0.18,0.17,0.17,0.18,0.15,0.15]'
  train.physics_dataset_spatiotemporal_grid='[true,true,true,true,true,true]'
  train.physics_dataset_num_spatial_parts='[null,null,null,null,null,null]'
  train.physics_dataset_min_num_frames='[8,8,8,8,8,4]'
  train.physics_dataset_max_num_frames='[8,8,8,8,8,4]'
  train.physics_dataset_surface_num_points='[32768,32768,32768,65536,32768,204800]'
  train.physics_dataset_include_object_name_prefixes='[[rigid_,ball_,cylinder_,ramp],[rigid_],[rigid_,ball_,cylinder_,occluder_box,wall],[asset_,occluder_box,table],[rigid_,ball_,occluder_box],[]]'
  train.physics_dataset_exclude_object_names='[[floor],[floor],[floor],[floor],[floor],[]]'
  train.physics_dataset_use_object_mask_conditioning='[true,true,true,true,true,false]'
  train.physics_dataset_return_full_frame_conditioning='[true,true,true,true,true,true]'
  train.physics_dataset_object_mask_conditioning_source='[visible,visible,visible,visible,visible,visible]'
  train.physics_dataset_object_mask_conditioning_static_mode='[mask,mask,mask,mask,mask,mask]'
  train.dual_spatial_full_conditioning=true
  train.save_freq=2000
  train.eval_freq=1000
  train.early_eval=0
  train.gradient_interference.enabled=false
  dataset_physics.training_ratio=1.0
  dataset_physics.max_num_parts=24
  dataset_physics.temporal_stride_choices='[1]'
  "dataset.config=[$DEFORMINGTHINGS_MANIFEST]"
  "dataset_3d.config=[$THREE_D_FRONT_MANIFEST]"
  "dataset_4d.config=[$DEFORMINGTHINGS_MANIFEST]"
  "dataset_objaverse.config=[$OBJAVERSE_MANIFEST]"
)

variant_args=()
case "$variant" in
  st1)
    variant_args+=(
      model.transformer.mixing_mode=fgst
      train.df_enabled=false
      train.representation_alignment.enabled=false
    )
    ;;
  st_df)
    variant_args+=(
      model.transformer.mixing_mode=fgst
      train.df_enabled=true
      train.df_context_mode=bernoulli_p
      train.df_context_p=0.5
      train.representation_alignment.enabled=false
    )
    ;;
  st_df_ra)
    variant_args+=(
      model.transformer.mixing_mode=fgst
      train.df_enabled=true
      train.df_context_mode=bernoulli_p
      train.df_context_p=0.5
      train.representation_alignment.enabled=true
      train.representation_alignment.modes='[physics]'
      train.representation_alignment.block_ids='[9,15]'
      train.representation_alignment.direct_weight=0.002
      train.representation_alignment.relational_weight=0.01
      train.representation_alignment.sigma_power=1.0
      train.representation_alignment.max_sigma=null
      train.gradient_interference.enabled=true
      train.gradient_interference.every_n_steps=50
    )
    ;;
  ia)
    variant_args+=(
      model.transformer.mixing_mode=iabt
      train.df_enabled=false
      train.representation_alignment.enabled=false
      train.inference_matrix.block_size=4
      train.inference_matrix.max_memory_frames=8
      train.inference_matrix.num_inference_steps=50
      train.inference_matrix.dynamic_mix_cutoff=10
      train.inference_matrix.initial_history=true
      train.inference_matrix.history_source="${HISTORY_SOURCE:-teacher}"
      train.inference_matrix.guidance_scale=7.0
    )
    ;;
esac

exec bash sh/train.sh 4 "${common_args[@]}" "${variant_args[@]}" "${extra_args[@]}"
