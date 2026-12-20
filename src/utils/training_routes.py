"""Resolve dataset routes for diffusion forcing without changing legacy runs."""


def resolve_df_modes(train_config, *, matrix_training_enabled):
    """Default to 4D with matrix training, or all legacy routes otherwise.

    Explicit overlap with the matrix physics route is an error rather than a
    silently ignored DF request. Disabled DF has no active routes.
    """
    if not train_config.get("df_enabled", False):
        return set()
    modes = train_config.get("df_modes")
    valid_modes = {"3d", "4d", "physics", "single"}
    if modes is None:
        modes = ["4d"] if matrix_training_enabled else sorted(valid_modes)
    if isinstance(modes, str):
        raise ValueError("train.df_modes must be a list, e.g. [4d] or [3d,4d]")
    try:
        modes = set(modes)
    except TypeError as exc:
        raise ValueError("train.df_modes must be a list of dataset mode names") from exc
    if not modes or not modes <= valid_modes:
        raise ValueError("train.df_modes must be a nonempty subset of [3d,4d,physics,single]")
    if matrix_training_enabled and "physics" in modes:
        raise ValueError(
            "inference_matrix owns physics batches; remove physics from train.df_modes "
            "(use [4d] or [3d,4d])"
        )
    return modes
