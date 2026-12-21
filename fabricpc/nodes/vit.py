"""Vision Transformer classifier assembled as a FabricPC graph.

Builds the PC-ViT stem, Pre-LN encoder, CLS readout, and classifier head.
CLS is owned by ``LearnedPositionEmbeddingNode``; encoder attention is
non-causal and uses absolute positions from the stem. The head uses
``N(0, 1/sqrt(D))`` rather than zero initialization so PC has a top-down force.
``ln_eps`` is applied to every LayerNorm.

When enabled, dropout uses one clamped mask per attention output, MLP1 output,
and MLP2 projection. Masks are supplied through ``task_map`` using
``create_dropout_clamps``; they are not sampled here. Unclamped masks retain
their ``OnesInitializer`` latents, making evaluation identity-dropout by
default.
"""

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from fabricpc.core.activations import (
    GeluActivation,
    IdentityActivation,
    SoftmaxActivation,
)
from fabricpc.core.energy import (
    CrossEntropyEnergy,
    EnergyFunctional,
    GaussianEnergy,
)
from fabricpc.core.inference import InferenceBase
from fabricpc.core.initializers import (
    KaimingInitializer,
    NormalInitializer,
    OnesInitializer,
    XavierInitializer,
)
from fabricpc.core.mupc import MuPCConfig
from fabricpc.core.topology import Edge
from fabricpc.core.types import GraphStructure
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import FeedforwardStateInit
from fabricpc.nodes.class_token_readout import ClassTokenReadoutNode
from fabricpc.nodes.identity import IdentityNode
from fabricpc.nodes.learned_position_embedding import LearnedPositionEmbeddingNode
from fabricpc.nodes.linear import Linear
from fabricpc.nodes.ln_mlp1 import LnMlp1Node
from fabricpc.nodes.mha_residual import MhaResidualNode
from fabricpc.nodes.mlp2_residual import Mlp2ResidualNode
from fabricpc.nodes.patch_embed import PatchEmbeddingNode


class WeightedCrossEntropyEnergy(CrossEntropyEnergy):
    """Cross-entropy energy scaled by a positive ``weight``.

    The stem and encoder use ``GaussianEnergy(precision=π)``. The head is
    categorical, so π does not scale it. ``weight`` (the builder's
    ``output_precision``) multiplies both the head energy and ``dE/dz`` so
    the discriminative term can be raised against the internal Gaussian
    energies without touching the shared energy module.

    ``E = weight * (-sum z log μ)`` and ``dE/dz = weight * (-log μ)``.
    """

    def __init__(self, eps: float = 1e-7, axis: int = -1, weight: float = 1.0):
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or weight <= 0
        ):
            raise ValueError(f"weight must be a positive float, got {weight!r}")
        # CrossEntropyEnergy.__init__ only forwards eps/axis. Store weight on
        # EnergyFunctional's immutable config so the static methods can read a
        # plain Python float (not a traced value).
        EnergyFunctional.__init__(self, eps=eps, axis=axis, weight=float(weight))

    @staticmethod
    def energy(z_latent, z_mu, config: Dict[str, Any] = None):
        weight = config.get("weight", 1.0) if config else 1.0
        return weight * CrossEntropyEnergy.energy(z_latent, z_mu, config)

    @staticmethod
    def grad_latent(z_latent, z_mu, config: Dict[str, Any] = None):
        weight = config.get("weight", 1.0) if config else 1.0
        return weight * CrossEntropyEnergy.grad_latent(z_latent, z_mu, config)


class LogitsCrossEntropyEnergy(WeightedCrossEntropyEnergy):
    """Weighted categorical energy on raw logits, including extreme mistakes."""

    @staticmethod
    def grad_latent(z_latent, z_mu, config=None):
        cfg = config or {}
        return -cfg.get("weight", 1.0) * jax.nn.log_softmax(
            z_mu, axis=cfg.get("axis", -1)
        )

    @staticmethod
    def energy(z_latent, z_mu, config=None):
        costs = LogitsCrossEntropyEnergy.grad_latent(z_latent, z_mu, config)
        return jnp.sum(z_latent * costs, axis=tuple(range(1, costs.ndim)))


# MODEL BUILDER

_DEFAULT_BLOCK_STD = 0.02

_BLOCK_INITIALIZERS = ("normal", "xavier", "kaiming")


def _block_weight_initializer(weight_init: Optional[Dict[str, Any]]):
    """GPT-style Normal(0.02) for encoder blocks unless the caller overrides.

    Unknown ``type`` values raise instead of falling back to Kaiming: a typo
    like ``{"type": "xavier_uniform"}`` would otherwise silently pick a
    different initializer than the caller asked for. ``{"type": "normal"}``
    without ``std`` uses the same ``0.02`` as ``weight_init=None``.
    """
    if weight_init is None:
        return NormalInitializer(std=_DEFAULT_BLOCK_STD)
    if not isinstance(weight_init, dict):
        raise ValueError(
            f"weight_init must be a dict or None, got {type(weight_init).__name__}"
        )
    init_type = weight_init.get("type", "normal")
    if init_type not in _BLOCK_INITIALIZERS:
        raise ValueError(
            f"weight_init type must be one of {_BLOCK_INITIALIZERS}, "
            f"got {init_type!r}"
        )
    if init_type == "normal":
        return NormalInitializer(std=weight_init.get("std", _DEFAULT_BLOCK_STD))
    if init_type == "xavier":
        return XavierInitializer()
    return KaimingInitializer()


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def create_vit_classifier(
    image_shape: Tuple[int, int, int],
    patch_size: int,
    num_classes: int,
    depth: int,
    embed_dim: int,
    num_heads: int,
    mlp_dim: int,
    inference: InferenceBase,
    *,
    num_prefix_tokens: int = 1,
    dropout_rate: float = 0.0,
    ln_eps: float = 1e-6,
    gaussian_precision: float = 1.0,
    output_precision: float = 1.0,
    use_mupc: bool = True,
    weight_init: Optional[Dict[str, Any]] = None,
    head_init_std: Optional[float] = None,
    logits_head: bool = False,
    mean_parameter_gradients: bool = False,
) -> GraphStructure:
    """Build a PC-ViT image classifier graph.

    Args:
        image_shape: ``(H, W, C)`` in NHWC layout, e.g. ``(224, 224, 3)``.
        patch_size: Square patch side length P. ``H`` and ``W`` must be
            divisible by P.
        num_classes: Number of classifier logits K.
        depth: Number of Pre-LN encoder blocks L.
        embed_dim: Token width D.
        num_heads: Attention heads. Must divide ``embed_dim``.
        mlp_dim: MLP hidden width ``D_mlp``.
        inference: Inference algorithm for the assembled graph.
        num_prefix_tokens: CLS-like prefix tokens K (default 1). Prepend is
            internal to ``LearnedPositionEmbeddingNode``. ``K = 0`` is allowed
            (no CLS); ``ClassTokenReadoutNode`` still reads sequence index 0,
            which is then the first patch token. ``K >= 1`` is the ViT
            classifier (Eq. 4).
        dropout_rate: Inverted-dropout rate applied at all three ViT drop
            sites: attention output, post-GELU MLP1, and MLP2 projection.
            Masks are not sampled here — see module docstring.
        ln_eps: LayerNorm epsilon for every LayerNorm in the graph — the two
            encoder norms and the readout (Flax ViT default ``1e-6``).
        gaussian_precision: Shared Gaussian energy precision π for stem,
            encoder, and CLS-readout nodes (``E = (π/2)||z-μ||²``). The
            classification head keeps CrossEntropy and is not scaled by π.
        weight_init: Optional dict ``{"type": "normal"|"xavier"|"kaiming",
            "std": ...}`` for encoder-block dense weights. Default
            ``Normal(0.02)``; ``std`` applies to ``"normal"`` only. An
            unrecognised ``type`` raises rather than silently substituting.
        logits_head: Return logits and compute weighted CE with log-softmax.
            The default retains probability outputs for existing callers.
        mean_parameter_gradients: Average PC parameter gradients over examples
            before optimizer updates. Latent inference stays per example.
        head_init_std: Std of the classification head. Default ``1/sqrt(D)``.
            Must be positive so top-down PC force is non-zero.
        output_precision: Positive multiplier on the head's cross-entropy
            energy and latent gradient (``WeightedCrossEntropyEnergy``).
            Gaussian ``gaussian_precision`` does not scale the head.
        use_mupc: When True, apply ``MuPCConfig(include_output=False)`` as in
            the language-model builder. When False, pass ``scaling=None``
            because LayerNorm already stabilises the residual stream and muPC
            can starve the top-down error at depth.

    Returns:
        ``GraphStructure`` with ``task_map`` ``x=image_input``,
        ``y=classifier_head``, plus dropout mask tasks when
        ``dropout_rate > 0``. ``graph()`` stores the ``inference`` object on
        ``structure.config["inference"]``; this function adds architecture
        fields (image size, depth, ``ln_eps``, ``gaussian_precision``, …).
    """
    if not isinstance(image_shape, tuple) or len(image_shape) != 3:
        raise ValueError(f"image_shape must be a (H, W, C) tuple, got {image_shape!r}")
    height, width, channels = image_shape
    for name, value in (
        ("image_shape[0]", height),
        ("image_shape[1]", width),
        ("image_shape[2]", channels),
        ("patch_size", patch_size),
        ("num_classes", num_classes),
        ("depth", depth),
        ("embed_dim", embed_dim),
        ("num_heads", num_heads),
        ("mlp_dim", mlp_dim),
    ):
        _validate_positive_int(name, value)
    if (
        isinstance(num_prefix_tokens, bool)
        or not isinstance(num_prefix_tokens, int)
        or num_prefix_tokens < 0
    ):
        raise ValueError(
            "num_prefix_tokens must be a non-negative integer, "
            f"got {num_prefix_tokens!r}"
        )
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"image size ({height}, {width}) is not evenly divisible by "
            f"patch_size={patch_size}"
        )
    if embed_dim % num_heads != 0:
        raise ValueError(
            f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}"
        )
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")
    if not isinstance(ln_eps, (int, float)) or isinstance(ln_eps, bool) or ln_eps <= 0:
        raise ValueError(f"ln_eps must be a positive float, got {ln_eps!r}")
    if (
        not isinstance(gaussian_precision, (int, float))
        or isinstance(gaussian_precision, bool)
        or gaussian_precision <= 0
    ):
        raise ValueError(
            f"gaussian_precision must be a positive float, got {gaussian_precision!r}"
        )
    if (
        not isinstance(output_precision, (int, float))
        or isinstance(output_precision, bool)
        or output_precision <= 0
    ):
        raise ValueError(
            f"output_precision must be a positive float, got {output_precision!r}"
        )
    gauss = GaussianEnergy(precision=float(gaussian_precision))

    num_patches = (height * width) // (patch_size**2)
    seq_len = num_patches + num_prefix_tokens
    grid_size = (height // patch_size, width // patch_size)

    if head_init_std is None:
        head_std = float(jnp.sqrt(1.0 / embed_dim))
    else:
        if (
            isinstance(head_init_std, bool)
            or not isinstance(head_init_std, (int, float))
            or head_init_std <= 0.0
        ):
            raise ValueError(
                "head_init_std must be a positive float "
                f"(zero init is not PC-safe), got {head_init_std!r}"
            )
        head_std = float(head_init_std)

    w_init_obj = _block_weight_initializer(weight_init)

    nodes = []
    edges = []
    dropout_tasks = {}

    image_input = IdentityNode(
        shape=(height, width, channels),
        name="image_input",
        energy=gauss,
    )
    nodes.append(image_input)

    patch_embed = PatchEmbeddingNode(
        shape=(num_patches, embed_dim),
        name="patch_embed",
        patch_size=patch_size,
        grid_size=grid_size,
        embed_dim=embed_dim,
        in_channels=channels,
        energy=gauss,
    )
    nodes.append(patch_embed)
    edges.append(Edge(source=image_input, target=patch_embed.slot("in")))

    # CLS prepend is inside this node: input (N, D) → output (N+K, D).
    pos_embed = LearnedPositionEmbeddingNode(
        shape=(seq_len, embed_dim),
        name="pos_embed",
        grid_size=grid_size,
        num_prefix_tokens=num_prefix_tokens,
        energy=gauss,
    )
    nodes.append(pos_embed)
    edges.append(Edge(source=patch_embed, target=pos_embed.slot("in")))

    def add_dropout_mask(name: str, target_node, width: Optional[int] = None) -> None:
        """Attach a clamped inverted-dropout mask source.

        ``width`` is the feature width of the tensor being dropped: ``embed_dim``
        for the attention and MLP2 outputs, ``mlp_dim`` for the post-GELU MLP1
        output. A mask of the wrong width would broadcast or fail at multiply.
        """
        if dropout_rate <= 0.0:
            return
        mask_node = Linear(
            shape=(seq_len, embed_dim if width is None else width),
            activation=IdentityActivation(),
            name=name,
            use_bias=False,
            latent_init=OnesInitializer(),
        )
        nodes.append(mask_node)
        edges.append(Edge(source=mask_node, target=target_node.slot("dropout_mask")))
        dropout_tasks[name] = mask_node

    previous_residual = pos_embed
    for i in range(depth):
        mha = MhaResidualNode(
            name=f"L{i}_mha",
            shape=(seq_len, embed_dim),
            embed_dim=embed_dim,
            num_heads=num_heads,
            is_causal=False,
            use_rope=False,
            dropout_rate=dropout_rate,
            ln_eps=ln_eps,
            weight_init=w_init_obj,
            energy=gauss,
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
            dropout_rate=dropout_rate,
            ln_eps=ln_eps,
            weight_init=w_init_obj,
            energy=gauss,
        )
        nodes.append(mlp1)
        edges.append(Edge(source=mha, target=mlp1.slot("in")))
        add_dropout_mask(f"dropout_L{i}_mlp1", mlp1, width=mlp_dim)

        mlp2 = Mlp2ResidualNode(
            name=f"L{i}_mlp2",
            shape=(seq_len, embed_dim),
            embed_dim=embed_dim,
            ff_dim=mlp_dim,
            dropout_rate=dropout_rate,
            weight_init=w_init_obj,
            energy=gauss,
        )
        nodes.append(mlp2)
        edges.append(Edge(source=mlp1, target=mlp2.slot("in")))
        edges.append(Edge(source=mha, target=mlp2.slot("residual")))
        add_dropout_mask(f"dropout_L{i}_mlp2", mlp2)

        previous_residual = mlp2

    readout = ClassTokenReadoutNode(
        shape=(embed_dim,),
        name="cls_readout",
        embed_dim=embed_dim,
        cls_index=0,
        ln_eps=ln_eps,
        energy=gauss,
    )
    nodes.append(readout)
    edges.append(Edge(source=previous_residual, target=readout.slot("in")))

    # PC-safe head: N(0, 1/sqrt(D)).
    head = Linear(
        shape=(num_classes,),
        name="classifier_head",
        activation=IdentityActivation() if logits_head else SoftmaxActivation(),
        energy=(
            LogitsCrossEntropyEnergy if logits_head else WeightedCrossEntropyEnergy
        )(weight=float(output_precision)),
        weight_init=NormalInitializer(std=head_std),
    )
    nodes.append(head)
    edges.append(Edge(source=readout, target=head.slot("in")))

    structure = graph(
        nodes=nodes,
        edges=edges,
        task_map=TaskMap(x=image_input, y=head, **dropout_tasks),
        inference=inference,
        # muPC variance scaling is optional for the ViT: the graph already has
        # LayerNorms at every block, and the signal-propagation probe showed
        # muPC crushes the residual stream to ~1/sqrt(fan_in*L) and starves the
        # top-down error before it reaches early blocks. ``use_mupc=False``
        # passes scaling=None (all scale_* ops become identity pass-throughs).
        scaling=MuPCConfig(include_output=False) if use_mupc else None,
        graph_state_initializer=FeedforwardStateInit(),
    )
    return structure._replace(
        config={
            **structure.config,
            "dropout_rate": float(dropout_rate),
            "image_shape": (height, width, channels),
            "patch_size": patch_size,
            "num_classes": num_classes,
            "depth": depth,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "mlp_dim": mlp_dim,
            "num_prefix_tokens": num_prefix_tokens,
            "ln_eps": float(ln_eps),
            "gaussian_precision": float(gaussian_precision),
            "output_precision": float(output_precision),
            "logits_head": logits_head,
            "mean_parameter_gradients": mean_parameter_gradients,
            "use_mupc": bool(use_mupc),
            "num_patches": num_patches,
            "seq_len": seq_len,
            "grid_size": grid_size,
            "head_init_std": head_std,
        }
    )
