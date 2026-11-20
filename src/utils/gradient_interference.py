"""Sampled, rank-local loss-gradient diagnostics; never mutate parameter .grad."""

import math

import torch


def gradient_pair_statistics(reference, auxiliary, *, min_norm=1e-12):
    """Treat unused parameters as zero, but mark zero/nonfinite cosines invalid."""
    ref_sq = aux_sq = dot = 0.0
    shared_scalars = 0
    for ref, aux in zip(reference, auxiliary):
        if ref is not None:
            ref = ref.detach().double()
            ref_sq += ref.square().sum().item()
        if aux is not None:
            aux = aux.detach().double()
            aux_sq += aux.square().sum().item()
        if ref is not None and aux is not None:
            dot += (ref * aux).sum().item()
            shared_scalars += ref.numel()
    ref_norm, aux_norm = math.sqrt(ref_sq), math.sqrt(aux_sq)
    finite = all(math.isfinite(value) for value in (ref_norm, aux_norm, dot))
    valid = finite and ref_norm > min_norm and aux_norm > min_norm
    return {
        "base_norm": ref_norm,
        "weighted_aux_norm": aux_norm,
        "norm_ratio": aux_norm / ref_norm if finite and ref_norm > min_norm else math.nan,
        "dot": dot,
        "cosine": max(-1.0, min(1.0, dot / (ref_norm * aux_norm))) if valid else math.nan,
        "cosine_valid": int(valid),
        "shared_scalars": shared_scalars,
    }


def probe_loss_gradients(base_loss, weighted_losses, parameters, *, loss_scale=1.0):
    """Compare weighted auxiliaries with base loss on the supplied transformer tensors.

    Direct and relational gradients are summed for the representation probe,
    avoiding an extra backward traversal. Graphs are retained for training's
    subsequent backward. No projector parameters should be supplied.
    """
    parameters = tuple(parameters)
    if not parameters:
        raise ValueError("Gradient-interference probe needs at least one parameter")
    if not math.isfinite(loss_scale) or loss_scale <= 0:
        raise ValueError("Gradient-interference loss_scale must be finite and positive")

    def gradients(loss):
        if not loss.requires_grad:
            return (None,) * len(parameters)
        return tuple(
            grad.detach().float() / loss_scale if grad is not None else None
            for grad in torch.autograd.grad(
                loss * loss_scale, parameters, retain_graph=True, allow_unused=True,
            )
        )

    base = gradients(base_loss)
    auxiliaries = {name: gradients(loss) for name, loss in weighted_losses.items()}
    components = [auxiliaries[name] for name in ("direct", "relational") if name in auxiliaries]
    if components:
        combined = []
        for parts in zip(*components):
            present = [part for part in parts if part is not None]
            # Sum in float32 to avoid losing cancellation/overflow in FP16 probes.
            combined.append(sum(part.float() for part in present) if present else None)
        auxiliaries["representation"] = tuple(combined)

    logs = {}
    for name, grads in auxiliaries.items():
        logs.update({f"{name}/{key}": value for key, value in gradient_pair_statistics(base, grads).items()})
    if "direct" in auxiliaries and "relational" in auxiliaries:
        logs.update({
            f"direct_vs_relational/{key}": value
            for key, value in gradient_pair_statistics(auxiliaries["direct"], auxiliaries["relational"]).items()
        })
    return logs
