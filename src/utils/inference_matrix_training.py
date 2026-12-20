"""Training against the dynamic pipeline's actual matrix denoiser.

Frame-major dataset tensors remain intact for the existing loss code. Only the
sampled current block receives a loss; the matrix forward never sees future frames.
"""

import torch


def block_context(frame_count, block_start, block_size, max_memory_frames, initial_history=True):
    """Mirror _run_dynamic_stage's history trimming, including its initial anchor."""
    current = list(range(block_start, min(block_start + block_size, frame_count)))
    history = list(range(max(0, block_start - block_size), block_start))
    initial = bool(initial_history and block_start == 0)
    budget = max_memory_frames + int(initial)
    overflow = len(current) + len(history) + int(initial) - budget
    if overflow > 0:
        history = history[min(overflow, len(history)):]
    if len(current) + len(history) + int(initial) > budget and initial:
        initial = False
        overflow = len(current) + len(history) - max_memory_frames
        if overflow > 0:
            history = history[min(overflow, len(history)):]
    return ([0] if initial else []) + history + current, len(history) + int(initial)


def prepare_matrix_training(clean, num_frames, num_objects, motion_types, scheduler, config, active_mix_steps):
    """Sample inference blocks/steps and construct shared-noise flow targets."""
    block_size = int(config.get("block_size", 4))
    memory = int(config.get("max_memory_frames", 8))
    if block_size < 1 or memory < 1:
        raise ValueError("inference_matrix block_size and max_memory_frames must be positive")
    source = config.get("history_source", "teacher")
    if source not in {"teacher", "generated"}:
        raise ValueError("inference_matrix history_source must be teacher or generated")
    if motion_types is None or motion_types.numel() != clean.shape[0]:
        raise ValueError("inference_matrix requires one motion_type_ids label per latent bank")
    motion_types = motion_types.to(clean.device)
    if len(num_frames) != len(num_objects):
        raise ValueError("inference_matrix frame/object counts must have equal lengths")
    noisy, noises, times, sigmas, masks, plans = [], [], [], [], [], []
    offset = 0
    for frames_t, objects_t in zip(num_frames, num_objects):
        frames, objects = int(frames_t), int(objects_t)
        count = frames * objects
        if frames < 1 or objects < 1:
            raise ValueError("inference_matrix requires nonempty grids")
        grid = clean[offset:offset + count].reshape(frames, objects, *clean.shape[1:])
        roles = motion_types[offset:offset + count].reshape(frames, objects)
        if not torch.equal(roles, roles[:1].expand_as(roles)):
            raise ValueError("inference_matrix requires stable object motion types across a clip")
        static = roles[0] == 0
        if static.all():
            raise ValueError("inference_matrix dynamic training requires at least one dynamic object per clip")
        order = torch.cat((torch.where(static)[0], torch.where(~static)[0]))
        block_start = int(torch.randint((frames + block_size - 1) // block_size, ()).item()) * block_size
        selected, history_count = block_context(
            frames, block_start, block_size, memory, config.get("initial_history", True),
        )
        step = int(torch.randint(len(scheduler.timesteps), ()).item())
        sigma = scheduler.sigmas[step].to(device=clean.device, dtype=clean.dtype)
        time = scheduler.timesteps[step].to(clean.device)
        # Inference initializes every frame of an object with the same noise.
        noise = torch.randn_like(grid[0]).unsqueeze(0).expand_as(grid)
        x = (1 - sigma) * grid + sigma * noise
        x = torch.where(static[None, :, None, None], grid[:1].expand_as(grid), x)
        target = torch.zeros((frames, objects), device=clean.device, dtype=torch.bool)
        target[block_start:min(block_start + block_size, frames), ~static] = True
        noisy.append(x.reshape_as(clean[offset:offset + count]))
        noises.append(noise.reshape_as(clean[offset:offset + count]))
        times.append(time.expand(count))
        sigmas.append(sigma.expand(count, 1, 1))
        masks.append(~target.flatten())
        plans.append(dict(
            offset=offset, frames=frames, objects=objects, order=order,
            static_count=int(static.sum()), start=block_start, selected=selected,
            history_count=history_count, cutoff=step >= active_mix_steps,
            clean=grid.detach(), noise=noise[0].detach(),
        ))
        offset += count
    if offset != len(clean):
        raise ValueError("inference_matrix metadata does not cover the latent batch")
    metadata = dict(plans=plans, config=dict(config), scheduler=scheduler, active_mix_steps=active_mix_steps)
    return torch.cat(noisy), torch.cat(noises), torch.cat(times), torch.cat(sigmas), torch.cat(masks), metadata


def _conditions(local, full, static_count, cutoff):
    temporal = torch.cat((full[:static_count], local[static_count:]), dim=0)
    spatial = temporal if cutoff else full
    return temporal, spatial


def _generated_prefix(model, plan, local, full, metadata):
    """Detached CFG/scheduler rollout of prior blocks using the same matrix forward."""
    cfg = metadata["config"]
    block_size = int(cfg.get("block_size", 4))
    static_count = plan["static_count"]
    clean = plan["clean"][:, plan["order"]].transpose(0, 1).to(local.dtype)
    noise = plan["noise"][plan["order"]].to(local.dtype)
    values = noise[:, None].expand_as(clean).clone()
    values[:static_count] = clean[:static_count, :1]
    guidance = float(cfg.get("guidance_scale", 7.0))
    with torch.no_grad():
        for start in range(0, plan["start"], block_size):
            selected, history_count = block_context(
                plan["frames"], start, block_size, int(cfg.get("max_memory_frames", 8)),
                cfg.get("initial_history", True),
            )
            scheduler = metadata["scheduler"].__class__.from_config(metadata["scheduler"].config)
            scheduler.set_timesteps(int(cfg.get("num_inference_steps", 50)), device=values.device)
            current = selected[history_count:]
            for step, t in enumerate(scheduler.timesteps):
                matrix = values[:, selected].clone()
                if start == 0 and history_count:
                    matrix[:, 0] = clean[:, 0]
                cutoff = step >= metadata["active_mix_steps"]
                temporal, spatial = _conditions(local[:, selected], full[:, selected], static_count, cutoff)
                prediction = model.forward_matrix(
                    matrix, t.reshape(1), temporal, spatial,
                    static_count=static_count, cutoff=cutoff, return_dict=False,
                )[0]
                if guidance > 1:
                    uncond = model.forward_matrix(
                        matrix, t.reshape(1), torch.zeros_like(temporal), torch.zeros_like(spatial),
                        static_count=static_count, cutoff=cutoff, return_dict=False,
                    )[0]
                    prediction = uncond + guidance * (prediction - uncond)
                updated = scheduler.step(
                    prediction[static_count:].flatten(0, 1), t,
                    matrix[static_count:].flatten(0, 1), return_dict=False,
                )[0].reshape_as(matrix[static_count:])
                values[static_count:, current] = updated[:, history_count:].to(values.dtype)
    return values.detach()


def matrix_training_forward(model, hidden_states, timestep, local_condition, full_condition, metadata):
    # A no-grad rollout followed by a grad-enabled forward in the same outer
    # autocast scope must not reuse detached cached parameter casts. Disabling
    # the cache also makes repeated checkpointed block calls recompute the same
    # graph under mixed precision.
    with torch.autocast(
        hidden_states.device.type,
        enabled=torch.is_autocast_enabled(hidden_states.device.type),
        cache_enabled=False,
    ):
        return _matrix_training_forward(model, hidden_states, timestep, local_condition, full_condition, metadata)


def _matrix_training_forward(model, hidden_states, timestep, local_condition, full_condition, metadata):
    if full_condition is None:
        raise ValueError("inference_matrix requires full-frame spatial conditioning")
    output = torch.zeros_like(hidden_states)
    # forward_matrix installs its inference attention processors. Restore the
    # previous processors so subsequent factorized batches keep their behavior.
    processors = dict(model.attn_processors)
    try:
        for plan in metadata["plans"]:
            offset, frames, objects = plan["offset"], plan["frames"], plan["objects"]
            count, order = frames * objects, plan["order"]
            def matrix(tensor):
                return tensor[offset:offset + count].reshape(frames, objects, *tensor.shape[1:])[:, order].transpose(0, 1)
            local, full = matrix(local_condition), matrix(full_condition)
            clean = plan["clean"][:, order].transpose(0, 1).to(hidden_states.dtype)
            selected, h = plan["selected"], plan["history_count"]
            if model.enable_frame_embedding and len(selected) > model.frame_embedding.num_embeddings:
                raise ValueError(
                    f"inference_matrix needs {len(selected)} frame embeddings (history + current), "
                    f"but the model has {model.frame_embedding.num_embeddings}; reduce block_size/"
                    "max_memory_frames or increase model.transformer.max_num_frames"
                )
            states = matrix(hidden_states)[:, selected].clone()
            if metadata["config"].get("history_source", "teacher") == "generated" and plan["start"] > 0 and h:
                # Rollouts use observed conditions, before CFG training dropout.
                rollout_local = matrix(metadata["rollout_local"])
                rollout_full = matrix(metadata["rollout_full"])
                history = _generated_prefix(model, plan, rollout_local, rollout_full, metadata)
            else:
                history = clean
            states[:, :h] = history[:, selected[:h]].to(states.dtype)
            # Static VAE samples can differ across frames even for identical
            # geometry; inference reuses one scene-stage latent bank throughout.
            states[:plan["static_count"]] = clean[:plan["static_count"], :1]
            temporal, spatial = _conditions(local[:, selected], full[:, selected], plan["static_count"], plan["cutoff"])
            prediction = model.forward_matrix(
                states, timestep[offset:offset + 1], temporal, spatial,
                static_count=plan["static_count"], cutoff=plan["cutoff"], return_dict=False,
            )[0]
            # Restore original dataset object order and scatter only current frames.
            prediction = prediction[:, h:][torch.argsort(order)].transpose(0, 1)
            indices = offset + torch.tensor(selected[h:], device=output.device)[:, None] * objects + torch.arange(objects, device=output.device)
            output = output.index_copy(0, indices.flatten(), prediction.flatten(0, 1).to(output.dtype))
    finally:
        model.set_attn_processor(processors)
    return output
