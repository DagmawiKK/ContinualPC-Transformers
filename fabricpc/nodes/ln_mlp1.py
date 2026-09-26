"""Pre-LN MLP expansion (first half of the encoder MLP block).

    MLP(LN(z)): LN → W_ff1 → GELU → Dropout

Expands from ``embed_dim`` to ``ff_dim``. The second dense layer and
residual add live in ``Mlp2ResidualNode``.
"""

from typing import Dict

import jax
import jax.numpy as jnp

from fabricpc.nodes.base import NodeBase, SlotSpec
from fabricpc.core.types import NodeParams
from fabricpc.core.initializers import (
    initialize,
    NormalInitializer,
    KaimingInitializer,
)
from fabricpc.core.activations import GeluActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.utils.helpers import layernorm, apply_dropout_mask, validate_ln_eps


class LnMlp1Node(NodeBase):
    """Pre-LN GELU expansion: ``Dropout(GELU(LN(z) W_ff1 + b_ff1))``.

    Input shape excluding batch: ``(L, embed_dim)``.
    Output shape excluding batch: ``(L, ff_dim)``.
    """

    DEFAULT_ENERGY = GaussianEnergy
    DEFAULT_ACTIVATION = GeluActivation

    def __init__(
        self,
        shape,
        name,
        embed_dim,
        ff_dim,
        activation=None,
        dropout_rate=0.0,
        ln_eps=1e-5,
        weight_init=None,
        latent_init=None,
        energy=None,
        **kwargs,
    ):
        super().__init__(
            shape=shape,
            name=name,
            embed_dim=embed_dim,
            ff_dim=ff_dim,
            activation=activation or GeluActivation(),
            dropout_rate=dropout_rate,
            ln_eps=validate_ln_eps("ln_eps", ln_eps),
            weight_init=weight_init or KaimingInitializer(),
            latent_init=latent_init or NormalInitializer(),
            energy=energy or GaussianEnergy(),
            **kwargs,
        )

    @staticmethod
    def get_slots() -> Dict[str, SlotSpec]:
        return {
            "in": SlotSpec("in", False),
            "dropout_mask": SlotSpec("dropout_mask", False, is_variance_scalable=False),
        }

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config):
        embed_dim, ff_dim = config["embed_dim"], config["ff_dim"]
        keys = jax.random.split(key, 2)

        weights = {
            "ln_gamma": jnp.ones((embed_dim,)),
            "W_ff1": initialize(keys[0], (embed_dim, ff_dim), weight_init),
        }
        biases = {"ln_beta": jnp.zeros((embed_dim,)), "b_ff1": jnp.zeros((ff_dim,))}
        return NodeParams(weights, biases)

    @staticmethod
    def forward(params, inputs, state, node_info):
        x = inputs[next(k for k in inputs if k.endswith(":in"))]
        cfg = node_info.node_config
        x_norm = layernorm(
            x,
            params.weights["ln_gamma"],
            params.biases["ln_beta"],
            eps=cfg.get("ln_eps", 1e-5),
        )
        h = jnp.dot(x_norm, params.weights["W_ff1"]) + params.biases["b_ff1"]

        act_obj = node_info.activation
        z_mu = apply_dropout_mask(type(act_obj).forward(h, act_obj.config), inputs)

        error = state.z_latent - z_mu
        state = state._replace(pre_activation=h, z_mu=z_mu, error=error)
        state = node_info.node_class.energy_functional(state, node_info)
        return jnp.sum(state.energy), state
