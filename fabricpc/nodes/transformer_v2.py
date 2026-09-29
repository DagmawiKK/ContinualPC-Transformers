"""
Transformer components for JAX predictive coding networks.

Decomposed transformer pipeline — each stage is a separate PC node:

  tokens → Embedding → MhaResidual(+) → LnMlp1 → Mlp2Residual(+) → VocabProjection → logits
                        │ (skip)   ↑              │ (skip)    ↑
                        └──────────┘              └───────────┘
"""

from typing import Dict, Any, Tuple, Optional
import jax
import jax.numpy as jnp

from fabricpc.nodes.base import NodeBase, SlotSpec
from fabricpc.core.types import NodeParams, NodeState, NodeInfo
from fabricpc.core.initializers import (
    InitializerBase,
    initialize,
    NormalInitializer,
    OnesInitializer,
    XavierInitializer,
    KaimingInitializer,
)
from fabricpc.graph_initialization import FeedforwardStateInit
from fabricpc.nodes.mha_residual import MhaResidualNode
from fabricpc.nodes.ln_mlp1 import LnMlp1Node
from fabricpc.nodes.mlp2_residual import Mlp2ResidualNode

# Builder Imports
from fabricpc.nodes.linear import Linear
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.core.activations import (
    GeluActivation,
    IdentityActivation,
    SoftmaxActivation,
)
from fabricpc.core.energy import CrossEntropyEnergy, GaussianEnergy
from fabricpc.core.inference import InferenceBase
from fabricpc.core.mupc import MuPCConfig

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
        weight_init=None,
        latent_init=None,
        energy=None,
        **kwargs,
    ):
        super().__init__(
            shape=shape,
            name=name,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            weight_init=weight_init or NormalInitializer(std=0.02),
            latent_init=latent_init or NormalInitializer(),
            energy=energy or GaussianEnergy(),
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
        weight_init: Optional[InitializerBase],
        config: Dict[str, Any],
    ) -> NodeParams:
        vocab_size = config["vocab_size"]
        embed_dim = config["embed_dim"]

        weights = {"embeddings": initialize(key, (vocab_size, embed_dim), weight_init)}
        return NodeParams(weights=weights, biases={})

    @staticmethod
    def forward(
        params: NodeParams,
        inputs: Dict[str, jnp.ndarray],
        state: NodeState,
        node_info: NodeInfo,
    ) -> Tuple[jax.Array, NodeState]:
        edge_key = list(inputs.keys())[0]
        indices = inputs[edge_key]

        if indices.ndim == 3 and indices.shape[-1] == 1:
            indices = jnp.squeeze(indices, axis=-1)

        # Token indices must reach this node as an integer dtype.
        # Source-node clamps now propagate dtype through state init, so callers
        # should clamp with int (e.g. jnp.int32), not float.
        z_mu = params.weights["embeddings"][indices]

        error = state.z_latent - z_mu
        state = state._replace(z_mu=z_mu, error=error)

        state = node_info.node_class.energy_functional(state, node_info)
        return jnp.sum(state.energy), state

    @staticmethod
    def forward_and_latent_grads(params, inputs, state, node_info, is_clamped=False):
        _, new_state = node_info.node_class.forward(params, inputs, state, node_info)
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
        activation=None,
        weight_init=None,
        latent_init=None,
        energy=None,
        **kwargs,
    ):
        super().__init__(
            shape=shape,
            name=name,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            activation=activation or SoftmaxActivation(),
            weight_init=weight_init or XavierInitializer(),
            latent_init=latent_init or NormalInitializer(),
            energy=energy or CrossEntropyEnergy(),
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
    def forward(params, inputs, state, node_info):
        x = inputs[list(inputs.keys())[0]]
        logits = jnp.dot(x, params.weights["W_out"]) + params.biases["b_out"]

        act_obj = node_info.activation
        z_mu = type(act_obj).forward(logits, act_obj.config)

        error = state.z_latent - z_mu
        state = state._replace(z_mu=z_mu, error=error)
        state = node_info.node_class.energy_functional(state, node_info)
        return jnp.sum(state.energy), state


# ==============================================================================
# MODEL BUILDER
# ==============================================================================


def create_deep_transformer(
    depth: int,
    embed_dim: int,
    num_heads: int,
    mlp_dim: int,
    seq_len: int,
    vocab_size: int,
    inference: InferenceBase,
    weight_init: Optional[Dict[str, Any]] = None,
    dropout_rate: float = 0.0,
):
    """
    Creates a deep transformer graph using the new class-based builder API.

    Note on initialization: the embedding and output-projection nodes
    deliberately OVERRIDE their class-default initializers. The embedding uses
    unit-normal (std=1.0) instead of the node default std=0.02, and the output
    projection uses Normal(std=sqrt(1/embed_dim)) instead of the node default
    Xavier. Both choices keep activations and logits at O(1) variance given that
    muPC scaling is disabled on these two nodes (embedding = discrete lookup,
    output = include_output=False). Changing these without accounting for the
    muPC interaction can cause embedding variance collapse or softmax saturation.
    """
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")

    if weight_init is None:
        # Transformer block weights default to std=0.02 (GPT-style); embedding
        # and output projection set their own init below (see those nodes)
        w_init_obj = NormalInitializer(std=0.02)
    else:
        init_type = weight_init.get("type", "normal")
        if init_type == "normal":
            w_init_obj = NormalInitializer(std=weight_init.get("std", 0.05))
        elif init_type == "xavier":
            w_init_obj = XavierInitializer()
        else:
            w_init_obj = KaimingInitializer()

    nodes = []
    edges = []
    dropout_tasks = {}

    input_node = Linear(
        shape=(seq_len,), activation=IdentityActivation(), name="input_ids"
    )
    nodes.append(input_node)

    # Embedding init: unit-normal (std=1.0), NOT the small std=0.02 used for
    # dense layers. EmbeddingNode is a table lookup with muPC scaling disabled
    # (discrete token indices, not a continuous signal). A Linear+one-hot+muPC
    # path would collapse embedding variance to ~1/vocab_size because muPC
    # assumes dense input with fan_in active features. Unit-normal keeps each
    # token's embedding at O(1) variance going into the first attention block.
    embed_node = EmbeddingNode(
        name="embed",
        shape=(seq_len, embed_dim),
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        weight_init=NormalInitializer(std=1.0),
    )
    nodes.append(embed_node)
    edges.append(Edge(source=input_node, target=embed_node.slot("in")))

    previous_residual = embed_node

    def add_dropout_mask(name: str, target_node) -> None:
        if dropout_rate <= 0.0:
            return
        mask_node = Linear(
            shape=(seq_len, embed_dim),
            activation=IdentityActivation(),
            name=name,
            use_bias=False,
            latent_init=OnesInitializer(),
        )
        nodes.append(mask_node)
        edges.append(Edge(source=mask_node, target=target_node.slot("dropout_mask")))
        dropout_tasks[name] = mask_node

    for i in range(depth):
        mha = MhaResidualNode(
            name=f"L{i}_mha",
            shape=(seq_len, embed_dim),
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            weight_init=w_init_obj,
        )
        nodes.append(mha)
        edges.append(Edge(source=previous_residual, target=mha.slot("in")))
        edges.append(Edge(source=previous_residual, target=mha.slot("skip")))
        add_dropout_mask(f"dropout_L{i}_mha", mha)

        mlp1 = LnMlp1Node(
            name=f"L{i}_mlp1",
            shape=(seq_len, mlp_dim),
            embed_dim=embed_dim,
            ff_dim=mlp_dim,
            activation=GeluActivation(),
            weight_init=w_init_obj,
        )
        nodes.append(mlp1)
        edges.append(Edge(source=mha, target=mlp1.slot("in")))

        mlp2 = Mlp2ResidualNode(
            name=f"L{i}_mlp2",
            shape=(seq_len, embed_dim),
            embed_dim=embed_dim,
            ff_dim=mlp_dim,
            dropout_rate=dropout_rate,
            weight_init=w_init_obj,
        )
        nodes.append(mlp2)
        edges.append(Edge(source=mlp1, target=mlp2.slot("in")))
        edges.append(Edge(source=mha, target=mlp2.slot("residual")))
        add_dropout_mask(f"dropout_L{i}_mlp2", mlp2)

        previous_residual = mlp2

    # Output projection init: std = sqrt(1/embed_dim). This keeps pre-softmax
    # logits at O(1) variance regardless of model width — each logit is a dot
    # product over embed_dim features, so scaling by 1/sqrt(embed_dim) prevents
    # logit magnitudes from growing with width. Large initial logits would
    # saturate the softmax and produce near-zero CE gradients at the start of
    # training. muPC is disabled on the output (include_output=False), so this
    # explicit init is what controls output-layer variance.
    logits = VocabProjectionNode(
        name="logits",
        shape=(seq_len, vocab_size),
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        weight_init=NormalInitializer(std=float(jnp.sqrt(1.0 / embed_dim))),
    )
    nodes.append(logits)
    edges.append(Edge(source=previous_residual, target=logits.slot("in")))

    structure = graph(
        nodes=nodes,
        edges=edges,
        task_map=TaskMap(x=input_node, y=logits, **dropout_tasks),
        inference=inference,
        scaling=MuPCConfig(include_output=False),
        graph_state_initializer=FeedforwardStateInit(),
    )
    return structure._replace(
        config={**structure.config, "dropout_rate": float(dropout_rate)}
    )   