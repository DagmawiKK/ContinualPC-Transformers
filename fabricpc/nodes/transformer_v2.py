"""
Transformer components for JAX predictive coding networks.

Decomposed transformer pipeline — each stage is a separate PC node:

  tokens → Embedding → MhaResidual(+) → LnMlp1 → Mlp2Residual(+) → VocabProjection → logits
                        │ (skip)   ↑              │ (skip)    ↑
                        └──────────┘              └───────────┘
"""

from typing import Dict, Any, Tuple
import jax
import jax.numpy as jnp

from fabricpc.nodes.base import NodeBase, SlotSpec
from fabricpc.core.types import NodeParams, NodeState, NodeInfo
from fabricpc.core.initializers import (
    InitializerBase,
    initialize,
    NormalInitializer,
    XavierInitializer,
)
from fabricpc.core.activations import (
    IdentityActivation,
    SoftmaxActivation,
)
from fabricpc.core.energy import CrossEntropyEnergy, GaussianEnergy
from fabricpc.nodes.mha_residual import MhaResidualNode as MhaResidualNode
from fabricpc.nodes.ln_mlp1 import LnMlp1Node as LnMlp1Node
from fabricpc.nodes.mlp2_residual import Mlp2ResidualNode as Mlp2ResidualNode

# ==============================================================================
# EMBEDDING NODE
# ==============================================================================


class EmbeddingNode(NodeBase):
    DEFAULT_ENERGY = GaussianEnergy
    DEFAULT_ACTIVATION = IdentityActivation

    def __init__(
        self,
        shape,
        name,
        vocab_size,
        embed_dim,
        weight_init=NormalInitializer(std=0.02),
        latent_init=NormalInitializer(),
        energy=GaussianEnergy(),
        **kwargs,
    ):
        super().__init__(
            shape=shape,
            name=name,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            weight_init=weight_init,
            latent_init=latent_init,
            energy=energy,
            **kwargs,
        )

    @staticmethod
    def get_slots() -> Dict[str, SlotSpec]:
        # Discrete token indices, not a continuous signal — keep muPC scaling off.
        return {
            "in": SlotSpec(name="in", is_multi_input=False, is_variance_scalable=False)
        }

    @staticmethod
    def initialize_params(
        key: jax.Array,
        node_shape: Tuple[int, ...],
        input_shapes: Dict[str, Tuple[int, ...]],
        weight_init: InitializerBase,
        config: Dict[str, Any],
    ) -> NodeParams:
        vocab_size = config["vocab_size"]
        embed_dim = config["embed_dim"]

        weights = {"embeddings": initialize(key, (vocab_size, embed_dim), weight_init)}
        return NodeParams(weights=weights, biases={})

    @staticmethod
    def predict(
        params: NodeParams,
        inputs: Dict[str, jnp.ndarray],
        state: NodeState,
        node_info: NodeInfo,
    ) -> Tuple[jnp.ndarray, None]:
        edge_key = list(inputs.keys())[0]
        indices = inputs[edge_key]

        if indices.ndim == 3 and indices.shape[-1] == 1:
            indices = jnp.squeeze(indices, axis=-1)

        # Token indices must reach this node as an integer dtype.
        # Source-node clamps now propagate dtype through state init, so callers
        # should clamp with int (e.g. jnp.int32), not float.
        z_mu = params.weights["embeddings"][indices]
        return z_mu, None

    @staticmethod
    def forward_and_latent_grads(params, inputs, state, node_info, is_clamped=False):
        new_state = node_info.node_class.forward(params, inputs, state, node_info)
        # Discrete indices: no gradient flows back through the input edge.
        input_grads = {
            edge_key: jnp.zeros_like(inp) for edge_key, inp in inputs.items()
        }
        # Self-grad anchors z_latent to the lookup z_mu. Computed explicitly
        # because this override skips the base autodiff path.
        energy_obj = node_info.energy
        self_grad = type(energy_obj).grad_latent(
            new_state.z_latent, new_state.z_mu, energy_obj.config
        )
        return new_state, input_grads, self_grad


# ==============================================================================
# VOCAB PROJECTION NODE
# ==============================================================================


class VocabProjectionNode(NodeBase):
    DEFAULT_ENERGY = CrossEntropyEnergy
    DEFAULT_ACTIVATION = SoftmaxActivation

    def __init__(
        self,
        shape,
        name,
        vocab_size,
        embed_dim,
        activation=SoftmaxActivation(),
        weight_init=XavierInitializer(),
        latent_init=NormalInitializer(),
        energy=CrossEntropyEnergy(),
        **kwargs,
    ):
        super().__init__(
            shape=shape,
            name=name,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            activation=activation,
            weight_init=weight_init,
            latent_init=latent_init,
            energy=energy,
            **kwargs,
        )

    @staticmethod
    def get_slots():
        return {"in": SlotSpec("in", False)}

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config):
        vocab, dim = config["vocab_size"], config["embed_dim"]
        weights = {"W_out": initialize(key, (dim, vocab), weight_init)}
        return NodeParams(weights, {"b_out": jnp.zeros((vocab,))})

    @staticmethod
    def predict(params, inputs, state, node_info):
        x = inputs[list(inputs.keys())[0]]
        logits = jnp.dot(x, params.weights["W_out"]) + params.biases["b_out"]

        act_obj = node_info.activation
        z_mu = type(act_obj).forward(logits, act_obj.config)
        return z_mu, None
