#!/usr/bin/env bash
# Optional inference-matched dynamic-stage experiment; see docs/inference_matrix_training.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export WANDB_START_METHOD="${WANDB_START_METHOD:-thread}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export MAX_GPUS="${MAX_GPUS:-1}"
export BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-24}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
export NUM_WORKERS="${NUM_WORKERS:-0}"
HISTORY_SOURCE="${HISTORY_SOURCE:-teacher}"
export TAG="${TAG:-interaction_balanced35_inference_matrix_${HISTORY_SOURCE}_b4_m8_lr1e5}"
export PRETRAINED_MODEL_PATH="${PRETRAINED_MODEL_PATH:-/data/mseizde/com4d/COM4D/pretrained_weights/COM4D/transformer_ema}"

exec bash sh/train.sh 4 \
  --seed 123 \
  --max_train_steps 10000 \
  optimizer.lr=1e-5 \
  lr_scheduler.total_steps=10000 \
  model.transformer.mixing_mode=inference_matrix \
  model.transformer.enable_object_memory=false \
  model.transformer.enable_object_pose_prediction=false \
  train.inference_matrix.block_size=4 \
  train.inference_matrix.max_memory_frames=8 \
  train.inference_matrix.num_inference_steps=50 \
  train.inference_matrix.dynamic_mix_cutoff=10 \
  train.inference_matrix.initial_history=true \
  train.inference_matrix.history_source="$HISTORY_SOURCE" \
  train.inference_matrix.guidance_scale=7.0 \
  train.dual_spatial_full_conditioning=true \
  train.temporal_geometry_auxiliary.enabled=false \
  train.rigid_canonical_fusion.enabled=false \
  train.object_pose.translation_weight=0.0 \
  train.object_pose.rotation_weight=0.0 \
  train.object_pose.smoothness_weight=0.0 \
  train.physics_data_prob=0.35 \
  train.physics_dataset_jsons='[/data/mseizde/com4d/COM4D/dataset_json/physics_interaction_support_100_seqnorm_static_clean_rigid_yup.json,/data/mseizde/com4d/COM4D/dataset_json/physics_cuboids_75_seqnorm_static_masks_clean_rigid_yup.json,/data/mseizde/com4d/COM4D/dataset_json/physics_train_100_static_seqnorm_32768_clean_rigid_yup.json,/data/mseizde/com4d/COM4D/dataset_json/physics_kubric_gso_300_v2_focused_masks_clean_rigid_yup.json,/data/mseizde/com4d/COM4D/dataset_json/physics_partial_visibility_100_seqnorm_static_clean_rigid_yup.json,/data/mseizde/com4d/COM4D/dataset_json/humoto.json]' \
  train.physics_dataset_probs='[0.18,0.17,0.17,0.18,0.15,0.15]' \
  train.physics_dataset_spatiotemporal_grid='[true,true,true,true,true,true]' \
  train.physics_dataset_num_spatial_parts='[null,null,null,null,null,null]' \
  train.physics_dataset_min_num_frames='[8,8,8,8,8,4]' \
  train.physics_dataset_max_num_frames='[8,8,8,8,8,4]' \
  train.physics_dataset_surface_num_points='[32768,32768,32768,65536,32768,204800]' \
  train.physics_dataset_include_object_name_prefixes='[[rigid_,ball_,cylinder_],[rigid_],[rigid_,ball_,cylinder_],[asset_],[rigid_,ball_,occluder_box],[]]' \
  train.physics_dataset_exclude_object_names='[[floor],[floor],[floor],[floor],[floor],[]]' \
  train.physics_dataset_use_object_mask_conditioning='[true,true,true,true,true,false]' \
  train.physics_dataset_return_full_frame_conditioning='[true,true,true,true,true,true]' \
  train.physics_dataset_object_mask_conditioning_source='[visible,visible,visible,visible,visible,visible]' \
  train.physics_dataset_object_mask_conditioning_static_mode='[full_frame,full_frame,full_frame,full_frame,full_frame,mask]' \
  train.physics_dataset_static_object_velocity_epsilon='[1e-5,1e-5,1e-5,1e-5,1e-5,null]' \
  train.save_freq=2000 \
  train.gradient_interference.enabled=false \
  train.eval_freq=1000 \
  train.early_eval=0 \
  dataset_physics.training_ratio=1.0 \
  dataset_physics.max_num_parts=24 \
  dataset_physics.temporal_stride_choices='[1]' \
  "$@"
