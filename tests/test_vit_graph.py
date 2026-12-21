"""Tests for create_vit_classifier graph assembly.

Run with:
    pytest tests/test_vit_graph.py -v
"""

import math
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.inference import InferenceSGD
from fabricpc.core.mupc import _count_skip_connections_depth
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import (
    FeedforwardStateInit,
    initialize_graph_state,
)
from fabricpc.nodes import create_vit_classifier
from fabricpc.nodes.vit import _block_weight_initializer
from fabricpc.nodes.ln_mlp1 import LnMlp1Node
from fabricpc.nodes.mha_residual import MhaResidualNode
from fabricpc.nodes.mlp2_residual import Mlp2ResidualNode
from fabricpc.training import create_dropout_clamps


def _inference():
    return InferenceSGD(eta_infer=0.1, infer_steps=2)


def _tiny_vit(**kwargs):
    defaults = dict(
        image_shape=(32, 32, 3),
        patch_size=4,
        num_classes=10,
        depth=2,
        embed_dim=64,
        num_heads=2,
        mlp_dim=128,
        inference=_inference(),
    )
    defaults.update(kwargs)
    return create_vit_classifier(**defaults)


def _vit_base(**kwargs):
    defaults = dict(
        image_shape=(224, 224, 3),
        patch_size=16,
        num_classes=1000,
        depth=12,
        embed_dim=768,
        num_heads=12,
        mlp_dim=3072,
        inference=_inference(),
    )
    defaults.update(kwargs)
    return create_vit_classifier(**defaults)


def _has_edge(structure, source, target, slot):
    key = f"{source}->{target}:{slot}"
    return key in structure.edges


def _order_index(structure, name):
    return structure.node_order.index(name)


class TestVitGraphConstruction:
    def test_vit_base_construction(self):
        structure = _vit_base()
        assert structure.nodes["image_input"].shape == (224, 224, 3)
        assert structure.nodes["patch_embed"].shape == (196, 768)
        assert structure.nodes["pos_embed"].shape == (197, 768)
        assert structure.nodes["cls_readout"].shape == (768,)
        assert structure.nodes["classifier_head"].shape == (1000,)
        assert structure.config["seq_len"] == 197
        assert structure.config["grid_size"] == (14, 14)
        assert structure.config["depth"] == 12
        assert "L11_mlp2" in structure.nodes
        assert "L12_mha" not in structure.nodes

    def test_vit_tiny_construction(self):
        structure = _tiny_vit()
        assert structure.nodes["patch_embed"].shape == (64, 64)
        assert structure.nodes["pos_embed"].shape == (65, 64)
        assert structure.config["num_patches"] == 64
        assert structure.config["seq_len"] == 65
        assert structure.config["grid_size"] == (8, 8)
        assert structure.task_map["x"] == "image_input"
        assert structure.task_map["y"] == "classifier_head"


class TestVitGraphTopology:
    def test_node_count(self):
        depth = 2
        structure = _tiny_vit(depth=depth)
        # image + patch + pos + 3L encoder + readout + head
        assert len(structure.nodes) == 5 + 3 * depth

        dropped = _tiny_vit(depth=depth, dropout_rate=0.1)
        # plus 3 dropout sources per block (MHA, post-GELU MLP1, MLP2)
        assert len(dropped.nodes) == 5 + 3 * depth + 3 * depth

    def test_edge_connectivity(self):
        depth = 2
        structure = _tiny_vit(depth=depth)
        assert _has_edge(structure, "image_input", "patch_embed", "in")
        assert _has_edge(structure, "patch_embed", "pos_embed", "in")
        previous = "pos_embed"
        for i in range(depth):
            mha = f"L{i}_mha"
            mlp1 = f"L{i}_mlp1"
            mlp2 = f"L{i}_mlp2"
            assert _has_edge(structure, previous, mha, "in")
            assert _has_edge(structure, previous, mha, "skip")
            assert _has_edge(structure, mha, mlp1, "in")
            assert _has_edge(structure, mlp1, mlp2, "in")
            assert _has_edge(structure, mha, mlp2, "residual")
            previous = mlp2
        assert _has_edge(structure, f"L{depth - 1}_mlp2", "cls_readout", "in")
        assert _has_edge(structure, "cls_readout", "classifier_head", "in")
        # 2 stem + 5 per block + readout + head
        assert len(structure.edges) == 4 + 5 * depth

    def test_node_order(self):
        depth = 2
        structure = _tiny_vit(depth=depth)
        assert _order_index(structure, "image_input") < _order_index(
            structure, "patch_embed"
        )
        assert _order_index(structure, "patch_embed") < _order_index(
            structure, "pos_embed"
        )
        assert _order_index(structure, "pos_embed") < _order_index(structure, "L0_mha")
        for i in range(depth):
            assert _order_index(structure, f"L{i}_mha") < _order_index(
                structure, f"L{i}_mlp1"
            )
            assert _order_index(structure, f"L{i}_mlp1") < _order_index(
                structure, f"L{i}_mlp2"
            )
            if i + 1 < depth:
                assert _order_index(structure, f"L{i}_mlp2") < _order_index(
                    structure, f"L{i + 1}_mha"
                )
        assert _order_index(structure, f"L{depth - 1}_mlp2") < _order_index(
            structure, "cls_readout"
        )
        assert _order_index(structure, "cls_readout") < _order_index(
            structure, "classifier_head"
        )


class TestVitGraphForward:
    def test_forward_shapes(self, rng_key):
        structure = _tiny_vit()
        params = initialize_params(structure, rng_key)
        batch = 2
        h, w, c = structure.config["image_shape"]
        x = jax.random.normal(rng_key, (batch, h, w, c))
        y = jnp.zeros((batch, structure.config["num_classes"]))
        state = initialize_graph_state(
            structure,
            batch_size=batch,
            rng_key=rng_key,
            clamps={"image_input": x, "classifier_head": y},
            state_init=FeedforwardStateInit(),
            params=params,
        )

        seq_len = structure.config["seq_len"]
        d = structure.config["embed_dim"]
        mlp_dim = structure.config["mlp_dim"]
        n_patches = structure.config["num_patches"]

        assert state.nodes["image_input"].z_latent.shape == (batch, h, w, c)
        assert state.nodes["patch_embed"].z_mu.shape == (batch, n_patches, d)
        assert state.nodes["pos_embed"].z_mu.shape == (batch, seq_len, d)
        for i in range(structure.config["depth"]):
            assert state.nodes[f"L{i}_mha"].z_mu.shape == (batch, seq_len, d)
            assert state.nodes[f"L{i}_mlp1"].z_mu.shape == (batch, seq_len, mlp_dim)
            assert state.nodes[f"L{i}_mlp2"].z_mu.shape == (batch, seq_len, d)
        assert state.nodes["cls_readout"].z_mu.shape == (batch, d)
        head_mu = state.nodes["classifier_head"].z_mu
        assert head_mu.shape == (batch, structure.config["num_classes"])
        assert jnp.all(jnp.isfinite(head_mu))
        assert jnp.allclose(jnp.sum(head_mu, axis=-1), 1.0, atol=1e-5)


class TestVitGraphDepthAndPrefix:
    def test_deep_stack_forward_chains_residuals(self, rng_key):
        """A 6-block stack must propagate finite values end to end.

        Depth 2 cannot catch a mis-chained ``previous_residual`` that only shows
        up after several blocks, so exercise a longer stack at small width.
        """
        depth = 6
        structure = create_vit_classifier(
            image_shape=(8, 8, 1),
            patch_size=4,
            num_classes=3,
            depth=depth,
            embed_dim=8,
            num_heads=2,
            mlp_dim=16,
            inference=_inference(),
        )
        # Each block must consume the previous block's mlp2, not an earlier one.
        assert _has_edge(structure, "pos_embed", "L0_mha", "in")
        for i in range(1, depth):
            assert _has_edge(structure, f"L{i - 1}_mlp2", f"L{i}_mha", "in")
            assert _has_edge(structure, f"L{i - 1}_mlp2", f"L{i}_mha", "skip")
            assert not _has_edge(structure, "pos_embed", f"L{i}_mha", "in")

        params = initialize_params(structure, rng_key)
        x = jax.random.normal(rng_key, (2, 8, 8, 1))
        state = initialize_graph_state(
            structure,
            batch_size=2,
            rng_key=rng_key,
            clamps={"image_input": x, "classifier_head": jnp.zeros((2, 3))},
            state_init=FeedforwardStateInit(),
            params=params,
        )
        for i in range(depth):
            for kind in ("mha", "mlp1", "mlp2"):
                z = state.nodes[f"L{i}_{kind}"].z_mu
                assert jnp.all(jnp.isfinite(z)), f"L{i}_{kind}"
        head = state.nodes["classifier_head"].z_mu
        assert jnp.all(jnp.isfinite(head))
        assert jnp.allclose(jnp.sum(head, axis=-1), 1.0, atol=1e-5)

    def test_vit_base_block_shapes_across_all_blocks(self):
        """Full ViT-B/16 geometry: every one of the 12 blocks is shaped right."""
        structure = _vit_base()
        for i in range(12):
            assert structure.nodes[f"L{i}_mha"].shape == (197, 768)
            assert structure.nodes[f"L{i}_mlp1"].shape == (197, 3072)
            assert structure.nodes[f"L{i}_mlp2"].shape == (197, 768)
        assert len(structure.nodes) == 5 + 3 * 12
        assert len(structure.edges) == 4 + 5 * 12

    @pytest.mark.parametrize("num_prefix_tokens", [1, 2, 4])
    def test_multiple_prefix_tokens_extend_the_sequence(self, num_prefix_tokens):
        structure = _tiny_vit(num_prefix_tokens=num_prefix_tokens)
        n_patches = structure.config["num_patches"]
        expected = n_patches + num_prefix_tokens
        assert structure.config["seq_len"] == expected
        assert structure.nodes["pos_embed"].shape == (expected, 64)
        pos_cfg = structure.nodes["pos_embed"].node_info.node_config
        assert pos_cfg["num_prefix_tokens"] == num_prefix_tokens
        for i in range(structure.config["depth"]):
            assert structure.nodes[f"L{i}_mha"].shape == (expected, 64)
        # Readout always takes index 0, the first prefix token.
        assert structure.nodes["cls_readout"].node_info.node_config["cls_index"] == 0

    def test_multiple_prefix_tokens_run_forward(self, rng_key):
        structure = create_vit_classifier(
            image_shape=(8, 8, 1),
            patch_size=4,
            num_classes=3,
            depth=1,
            embed_dim=8,
            num_heads=2,
            mlp_dim=16,
            inference=_inference(),
            num_prefix_tokens=2,
        )
        params = initialize_params(structure, rng_key)
        x = jax.random.normal(rng_key, (2, 8, 8, 1))
        state = initialize_graph_state(
            structure,
            batch_size=2,
            rng_key=rng_key,
            clamps={"image_input": x, "classifier_head": jnp.zeros((2, 3))},
            state_init=FeedforwardStateInit(),
            params=params,
        )
        assert state.nodes["pos_embed"].z_mu.shape == (2, 4 + 2, 8)
        assert jnp.all(jnp.isfinite(state.nodes["classifier_head"].z_mu))


class TestVitGraphViTConfig:
    def test_encoder_uses_standalone_vit_nodes(self):
        structure = _tiny_vit()
        for i in range(structure.config["depth"]):
            assert structure.nodes[f"L{i}_mha"].node_info.node_class is MhaResidualNode
            assert structure.nodes[f"L{i}_mlp1"].node_info.node_class is LnMlp1Node
            assert (
                structure.nodes[f"L{i}_mlp2"].node_info.node_class is Mlp2ResidualNode
            )

    def test_bidirectional_attention(self):
        """Encoder attention is bidirectional and does not use RoPE."""
        structure = _tiny_vit()
        for i in range(structure.config["depth"]):
            cfg = structure.nodes[f"L{i}_mha"].node_info.node_config
            assert cfg["is_causal"] is False
            assert cfg["use_rope"] is False

    def test_no_rope(self):
        structure = _tiny_vit()
        for i in range(structure.config["depth"]):
            cfg = structure.nodes[f"L{i}_mha"].node_info.node_config
            assert cfg["use_rope"] is False

    def test_readout_ln_eps(self):
        structure = _tiny_vit(ln_eps=1e-6)
        assert structure.nodes["cls_readout"].node_info.node_config["ln_eps"] == 1e-6

    def test_head_not_zero_init(self, rng_key):
        structure = _tiny_vit()
        params = initialize_params(structure, rng_key)
        weights = params.nodes["classifier_head"].weights
        assert weights
        for w in weights.values():
            assert jnp.any(w != 0)
            assert not jnp.allclose(w, 0)
        expected_std = 1.0 / math.sqrt(structure.config["embed_dim"])
        stacked = jnp.concatenate([w.reshape(-1) for w in weights.values()])
        assert jnp.isclose(jnp.std(stacked), expected_std, rtol=0.35)
        assert structure.config["head_init_std"] == pytest.approx(expected_std)

    def test_explicit_head_init_std(self, rng_key):
        structure = _tiny_vit(head_init_std=0.05)
        assert structure.config["head_init_std"] == pytest.approx(0.05)
        params = initialize_params(structure, rng_key)
        stacked = jnp.concatenate(
            [w.reshape(-1) for w in params.nodes["classifier_head"].weights.values()]
        )
        assert jnp.isclose(jnp.std(stacked), 0.05, rtol=0.4)


class TestVitGraphWeightInit:
    @pytest.mark.parametrize(
        "spec,expected",
        [
            (None, "NormalInitializer"),
            ({"type": "normal"}, "NormalInitializer"),
            ({"type": "normal", "std": 0.01}, "NormalInitializer"),
            ({"type": "xavier"}, "XavierInitializer"),
            ({"type": "kaiming"}, "KaimingInitializer"),
        ],
    )
    def test_supported_initializer_types(self, spec, expected):
        assert type(_block_weight_initializer(spec)).__name__ == expected

    def test_normal_default_std_matches_the_none_default(self):
        """weight_init=None and {"type": "normal"} must mean the same thing."""
        implicit = _block_weight_initializer(None)
        explicit = _block_weight_initializer({"type": "normal"})
        assert implicit.config["std"] == explicit.config["std"] == 0.02

    @pytest.mark.parametrize(
        "bad_type", ["xavier_uniform", "he_normal", "lecun", "typo", "Normal", ""]
    )
    def test_unknown_initializer_type_raises(self, bad_type):
        """A typo must not silently fall back to a different initializer."""
        with pytest.raises(ValueError, match="weight_init type must be one of"):
            _tiny_vit(weight_init={"type": bad_type})

    def test_non_dict_weight_init_raises(self):
        with pytest.raises(ValueError, match="weight_init must be a dict or None"):
            _tiny_vit(weight_init="normal")

    def test_initializer_reaches_encoder_blocks(self, rng_key):
        structure = _tiny_vit(weight_init={"type": "normal", "std": 0.001})
        params = initialize_params(structure, rng_key)
        # ln_gamma/ln_beta are fixed ones/zeros; check a projection weight.
        w = params.nodes["L0_mha"].weights["W_q"]
        assert float(jnp.std(w)) < 0.01


class TestVitGraphMuPC:
    def test_mupc_scaling(self):
        s1 = _tiny_vit(depth=1)
        s2 = _tiny_vit(depth=2)
        L1 = _count_skip_connections_depth(s1.nodes, s1.edges, s1.node_order)
        L2 = _count_skip_connections_depth(s2.nodes, s2.edges, s2.node_order)
        assert L1 == 2
        assert L2 == 4

        mha_in = "pos_embed->L0_mha:in"
        a1 = s1.nodes["L0_mha"].node_info.scaling_config.forward_scale[mha_in]
        a2 = s2.nodes["L0_mha"].node_info.scaling_config.forward_scale[mha_in]
        assert a2 < a1
        assert math.isclose(a2 / a1, math.sqrt(L1 / L2), rel_tol=1e-6)

        pos_in = "patch_embed->pos_embed:in"
        pos_scaling = s1.nodes["pos_embed"].node_info.scaling_config
        assert pos_in not in pos_scaling.forward_scale

        assert s1.nodes["classifier_head"].node_info.scaling_config is None


class TestVitGraphDropout:
    def test_dropout_mask_wiring(self):
        depth = 2
        structure = _tiny_vit(depth=depth, dropout_rate=0.1)
        # All three ViT drop sites: attention out, post-GELU MLP1, MLP2 proj.
        for i in range(depth):
            for kind in ("mha", "mlp1", "mlp2"):
                assert _has_edge(
                    structure, f"dropout_L{i}_{kind}", f"L{i}_{kind}", "dropout_mask"
                )
                assert f"dropout_L{i}_{kind}" in structure.task_map

        masks = create_dropout_clamps(
            structure, batch_size=2, rng_key=jax.random.PRNGKey(0), training=True
        )
        seq_len = structure.config["seq_len"]
        embed_dim = structure.config["embed_dim"]
        mlp_dim = structure.config["mlp_dim"]
        keep_scaled = 1.0 / (1.0 - 0.1)
        assert set(masks) == {
            f"dropout_L{i}_{kind}"
            for i in range(depth)
            for kind in ("mha", "mlp1", "mlp2")
        }
        for name, mask in masks.items():
            # The post-GELU mask is ff_dim wide; the other two are embed_dim.
            width = mlp_dim if name.endswith("_mlp1") else embed_dim
            assert mask.shape == (2, seq_len, width), name
            assert jnp.all((mask == 0.0) | jnp.isclose(mask, keep_scaled))

    def test_mask_nodes_are_identity_sources_with_no_bias(self):
        structure = _tiny_vit(depth=1, dropout_rate=0.1)
        from fabricpc.core.activations import IdentityActivation

        for name in ("dropout_L0_mha", "dropout_L0_mlp1", "dropout_L0_mlp2"):
            node = structure.nodes[name]
            info = node.node_info
            assert isinstance(info.activation, IdentityActivation)
            assert info.node_config.get("use_bias") is False
            # A mask source has no predecessors; its value comes from a clamp.
            assert info.in_degree == 0

    def test_unclamped_masks_default_to_ones_so_eval_is_dropout_free(self, rng_key):
        """evaluate_pcn clamps only x, so mask sources must fall back to ones.

        This is what makes evaluation correct without any mask plumbing, and it
        is why the mask nodes use OnesInitializer rather than the default normal
        latent init.
        """
        structure = _tiny_vit(depth=1, dropout_rate=0.5)
        params = initialize_params(structure, rng_key)
        h, w, c = structure.config["image_shape"]
        x = jax.random.normal(rng_key, (2, h, w, c))
        state = initialize_graph_state(
            structure,
            batch_size=2,
            rng_key=rng_key,
            clamps={"image_input": x},  # deliberately no mask clamps
            state_init=FeedforwardStateInit(),
            params=params,
        )
        for name in ("dropout_L0_mha", "dropout_L0_mlp1", "dropout_L0_mlp2"):
            assert jnp.all(state.nodes[name].z_latent == 1.0), name

    def test_eval_masks_are_all_ones(self):
        structure = _tiny_vit(depth=1, dropout_rate=0.5)
        masks = create_dropout_clamps(
            structure, batch_size=2, rng_key=jax.random.PRNGKey(0), training=False
        )
        assert masks
        for mask in masks.values():
            assert jnp.all(mask == 1.0)

    def test_masks_supplied_in_the_batch_reach_the_graph(self, rng_key):
        """The training path clamps every task_map key, so batch masks apply.

        Runs the shared gradient path with an all-ones mask and then with an
        all-zeros mask; a zeroed mask removes both residual-branch contributions,
        so the resulting energy must differ. This exercises the real clamping
        code rather than asserting on its source text.
        """
        from fabricpc.training.train import get_graph_param_gradient

        structure = _tiny_vit(depth=1, dropout_rate=0.5)
        params = initialize_params(structure, rng_key)
        h, w, c = structure.config["image_shape"]
        seq_len = structure.config["seq_len"]
        embed_dim = structure.config["embed_dim"]
        mlp_dim = structure.config["mlp_dim"]
        batch = {
            "x": jax.random.normal(rng_key, (2, h, w, c)),
            "y": jnp.zeros((2, structure.config["num_classes"])),
        }

        def energy_with(scale):
            full = dict(batch)
            full["dropout_L0_mha"] = jnp.full((2, seq_len, embed_dim), scale)
            full["dropout_L0_mlp1"] = jnp.full((2, seq_len, mlp_dim), scale)
            full["dropout_L0_mlp2"] = jnp.full((2, seq_len, embed_dim), scale)
            _, energy, state = get_graph_param_gradient(
                params, full, structure, rng_key
            )
            return float(energy), state

        kept, kept_state = energy_with(1.0)
        zeroed, zeroed_state = energy_with(0.0)

        assert jnp.all(zeroed_state.nodes["dropout_L0_mha"].z_latent == 0.0)
        assert jnp.all(kept_state.nodes["dropout_L0_mha"].z_latent == 1.0)
        assert kept != zeroed


class TestVitGraphValidation:
    def test_image_must_be_divisible_by_patch(self):
        with pytest.raises(ValueError, match="not evenly divisible"):
            _tiny_vit(image_shape=(30, 32, 3))

    def test_embed_dim_must_divide_heads(self):
        with pytest.raises(ValueError, match="divisible by num_heads"):
            _tiny_vit(embed_dim=64, num_heads=3)

    def test_dropout_rate_range(self):
        with pytest.raises(ValueError, match="dropout_rate must be in"):
            _tiny_vit(dropout_rate=1.0)

    def test_zero_head_init_rejected(self):
        with pytest.raises(ValueError, match="PC-safe"):
            _tiny_vit(head_init_std=0.0)

    def test_negative_head_init_rejected(self):
        with pytest.raises(ValueError, match="PC-safe"):
            _tiny_vit(head_init_std=-0.1)

    def test_depth_zero_rejected(self):
        """A classifier needs L >= 1 encoder blocks (Eqs. 2–3)."""
        with pytest.raises(ValueError, match="depth must be a positive integer"):
            _tiny_vit(depth=0)

    def test_num_prefix_tokens_zero_uses_first_patch(self):
        """K=0: no CLS; readout still takes sequence index 0 (first patch)."""
        structure = _tiny_vit(num_prefix_tokens=0)
        n_patches = structure.config["num_patches"]
        assert structure.config["seq_len"] == n_patches
        assert structure.nodes["pos_embed"].shape == (n_patches, 64)
        assert structure.nodes["cls_readout"].shape == (64,)
        assert structure.nodes["cls_readout"].node_info.node_config["cls_index"] == 0

    def test_config_includes_architecture_and_inference(self):
        inference = _inference()
        structure = _tiny_vit(inference=inference)
        cfg = structure.config
        for key in (
            "image_shape",
            "patch_size",
            "num_classes",
            "depth",
            "embed_dim",
            "num_heads",
            "mlp_dim",
            "num_prefix_tokens",
            "ln_eps",
            "gaussian_precision",
            "num_patches",
            "seq_len",
            "grid_size",
            "head_init_std",
            "dropout_rate",
            "inference",
            "graph_state_initializer",
        ):
            assert key in cfg, key
        assert cfg["inference"] is inference
        assert cfg["image_shape"] == (32, 32, 3)
        assert cfg["dropout_rate"] == 0.0

    def test_gaussian_precision_rejected_if_non_positive(self):
        with pytest.raises(ValueError, match="gaussian_precision"):
            _tiny_vit(gaussian_precision=0.0)


class TestVitGaussianPrecision:
    def test_precision_on_gaussian_nodes_not_head(self):
        structure = _tiny_vit(gaussian_precision=2.5)
        assert structure.config["gaussian_precision"] == pytest.approx(2.5)
        for name in (
            "image_input",
            "patch_embed",
            "pos_embed",
            "L0_mha",
            "L0_mlp1",
            "L0_mlp2",
            "cls_readout",
        ):
            energy = structure.nodes[name].node_info.energy
            assert float(energy.config["precision"]) == pytest.approx(2.5)
        head_energy = structure.nodes["classifier_head"].node_info.energy
        from fabricpc.core.energy import CrossEntropyEnergy

        assert isinstance(head_energy, CrossEntropyEnergy)


def test_logits_energy_and_bp_agree_on_extreme_errors():
    from types import SimpleNamespace
    from fabricpc.training.train_backprop import _supervised_loss

    graph = _tiny_vit(logits_head=True, output_precision=0.25)
    name = graph.task_map["y"]
    head = graph.nodes[name].node_info.energy
    logits = jnp.array([[1000.0, -1000.0], [0.0, 0.0]])
    labels = jnp.array([[0.0, 1.0], [1.0, 0.0]])

    def bp(z):
        state = SimpleNamespace(nodes={name: SimpleNamespace(z_mu=z)})
        return _supervised_loss(state, labels, graph, "cross_entropy")

    def pc(z):
        return head.energy(labels, z, head.config).mean()

    np.testing.assert_allclose(pc(logits), 0.25 * (2000 + np.log(2)) / 2)
    np.testing.assert_allclose(bp(logits), pc(logits))
    for loss in (pc, bp):
        np.testing.assert_allclose(
            jax.grad(loss)(logits), 0.25 * (jax.nn.softmax(logits) - labels) / 2
        )
    np.testing.assert_allclose(
        head.grad_latent(labels, logits, head.config),
        jax.grad(lambda y: head.energy(y, logits, head.config).sum())(labels),
    )


def test_local_head_gradient_uses_only_inferred_parent_and_batch_mean():
    from fabricpc.training.train import get_graph_param_gradient

    graph = _tiny_vit(
        image_shape=(4, 4, 1),
        patch_size=2,
        depth=1,
        embed_dim=4,
        mlp_dim=8,
        num_classes=2,
        use_mupc=False,
        logits_head=True,
        output_precision=0.25,
        mean_parameter_gradients=True,
        inference=InferenceSGD(eta_infer=0.01, infer_steps=1),
    )
    key = jax.random.PRNGKey(7)
    params = initialize_params(graph, key)
    batch = {"x": jnp.ones((2, 4, 4, 1)), "y": jnp.eye(2)}
    grads, _, state = get_graph_param_gradient(params, batch, graph, key)
    name = graph.task_map["y"]
    head = params.nodes[name]
    edge, weights = next(iter(head.weights.items()))
    parent = state.nodes["cls_readout"].z_latent
    logits = parent @ weights + head.biases.get("b", 0.0)
    delta = 0.25 * (jax.nn.softmax(logits) - batch["y"]) / 2
    np.testing.assert_allclose(
        grads.nodes[name].weights[edge], parent.T @ delta, atol=1e-6
    )
    # One synchronous round cannot carry label information back to the stem.
    for partial in jax.tree.leaves(grads.nodes["patch_embed"]):
        np.testing.assert_allclose(partial, 0, atol=1e-6)


def test_factor_partials_against_directional_finite_differences():
    """Hold neighboring states fixed and check each ViT factor separately."""
    from fabricpc.core.inference import gather_inputs
    from fabricpc.training.train_backprop import compute_forward_pass

    graph = _tiny_vit(
        image_shape=(4, 4, 1),
        patch_size=2,
        depth=1,
        embed_dim=4,
        mlp_dim=8,
        num_classes=2,
        use_mupc=False,
        logits_head=True,
    )
    key = jax.random.PRNGKey(1)
    params = initialize_params(graph, key)
    state = compute_forward_pass(params, graph, {"x": jnp.ones((1, 4, 4, 1))}, key)
    rng = np.random.default_rng(9)

    def random_like(x):
        return jnp.asarray(rng.normal(size=x.shape), dtype=x.dtype)

    for name, node in graph.nodes.items():
        info = node.node_info
        if not info.in_degree:
            continue
        cls = info.node_class
        p = params.nodes[name]
        inputs = jax.tree.map(random_like, gather_inputs(info, graph, state))
        target = state.nodes[name]
        latent = random_like(target.z_latent) if info.out_degree else jnp.eye(2)[:1]
        target = target._replace(z_latent=latent)
        _, dx, dz = cls.forward_and_latent_grads(p, inputs, target, info, True)
        _, dp = cls.forward_and_weight_grads(p, inputs, target, info)

        def energy(p, x, z):
            return cls.forward(p, x, target._replace(z_latent=z), info)[0]

        args = [p, inputs, latent]
        for index, grad in enumerate((dp, dx, dz)):
            direction = jax.tree.map(random_like, grad)
            analytic = sum(jax.tree.leaves(jax.tree.map(jnp.vdot, grad, direction)))

            def perturbed(step):
                values = args.copy()
                values[index] = jax.tree.map(
                    lambda x, d: x + step * d, args[index], direction
                )
                return energy(*values)

            numeric = (perturbed(1e-3) - perturbed(-1e-3)) / 2e-3
            np.testing.assert_allclose(
                analytic,
                numeric,
                rtol=0.01,
                atol=0.004,
                err_msg=f"{name} argument {index}",
            )
