import jax
from jax import numpy as jnp


def layernorm(
    x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = 1e-5
) -> jnp.ndarray:
    """
    Layer normalization.
    Args:
        x: Input tensor
        gamma: Scale parameter
        beta: Shift parameter
        eps: Epsilon for numerical stability
    Returns:
        Normalized tensor
    """
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / jnp.sqrt(variance + eps) + beta


def apply_dropout_mask(
    x: jnp.ndarray,
    inputs,
    slot_suffix: str = ":dropout_mask",
) -> jnp.ndarray:
    """Apply an externally clamped inverted-dropout mask if present.

    Dropout masks are represented as source nodes so the same mask is
    held fixed throughout a PC inference solve. When no mask is
    connected (no key ending in ``slot_suffix``), returns ``x``
    unchanged.
    """
    mask_key = next((k for k in inputs if k.endswith(slot_suffix)), None)
    if mask_key is None:
        return x
    return x * inputs[mask_key]


def create_dropout_clamps(structure, batch_size, rng_key, training):
    """Sample node-named masks once per batch, fixed throughout inference.

    Tasks named ``dropout_*`` identify mask sources. Training uses inverted
    Bernoulli dropout; evaluation uses ones. Task-specific ``dropout_rates``
    override the graph's common ``dropout_rate`` when present.
    """
    tasks = sorted(k for k in structure.task_map if k.startswith("dropout_"))
    if not tasks:
        return {}
    rates = structure.config.get("dropout_rates", {})
    default_rate = structure.config.get("dropout_rate", 0.0)
    clamps = {}
    for task, key in zip(tasks, jax.random.split(rng_key, len(tasks))):
        rate = float(rates.get(task, default_rate))
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"dropout_rate for {task} must be in [0, 1), got {rate}")
        node = structure.task_map[task]
        shape = (batch_size, *structure.nodes[node].node_info.shape)
        if training and rate > 0.0:
            mask = jax.random.bernoulli(key, 1.0 - rate, shape)
            clamps[node] = mask.astype(jnp.float32) / (1.0 - rate)
        else:
            clamps[node] = jnp.ones(shape, dtype=jnp.float32)
    return clamps


def validate_ln_eps(name: str, value: float) -> float:
    """Validate that a LayerNorm epsilon is a positive float.

    Returns the value cast to float.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not jnp.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive float, got {value!r}")
    return float(value)
