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


def validate_ln_eps(name: str, value: float) -> float:
    """Validate that a LayerNorm epsilon is a positive float.

    Returns the value cast to float.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not jnp.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive float, got {value!r}")
    return float(value)
