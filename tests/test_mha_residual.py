import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import pytest

from conftest import forward_energy

from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import NormalInitializer, XavierInitializer
from fabricpc.core.types import NodeInfo, NodeState
from fabricpc.nodes.mha_residual import MhaResidualNode as NewMHA
from fabricpc.nodes.transformer_v2 import MhaResidualNode as OldMHA

B, L, D, H = 2, 16, 64, 4
PERTURB_POS = 5


def _make_state(key, batch_size=B, node_shape=(L, D)):
    z_latent = jax.random.normal(key, (batch_size, *node_shape))
    zeros = jnp.zeros_like(z_latent)
    return NodeState(
        z_latent=z_latent,
        z_mu=zeros,
        error=zeros,
        energy=jnp.zeros(batch_size),
        latent_grad=zeros,
    )


def _make_node_info(node_cls, config, node_shape=(L, D), in_edges=None):
    if in_edges is None:
        in_edges = ("src->mha:in", "src->mha:skip")
    return NodeInfo(
        name="mha",
        shape=node_shape,
        node_type=node_cls.__name__,
        node_class=node_cls,
        node_config=config,
        activation=IdentityActivation(),
        energy=GaussianEnergy(),
        latent_init=NormalInitializer(),
        weight_init=XavierInitializer(),
        slots={},
        in_degree=len(in_edges),
        out_degree=0,
        in_edges=in_edges,
        out_edges=(),
    )


def _init_params(node_cls, key, config, node_shape=(L, D)):
    return node_cls.initialize_params(
        key=key,
        node_shape=node_shape,
        input_shapes={},
        weight_init=XavierInitializer(),
        config=config,
    )


def _forward(node_cls, params, inputs, state, config, node_shape=(L, D)):
    node_info = _make_node_info(
        node_cls, config, node_shape=node_shape, in_edges=tuple(inputs.keys())
    )
    return forward_energy(node_cls, params, inputs, state, node_info)


def _assert_identical(a, b):
    assert jnp.allclose(a, b, atol=0, rtol=0)


class TestLanguageModelEquivalence:
    def test_matches_transformer_v2_mha_residual(self):
        """Defaults are bit-identical to transformer_v2.MhaResidualNode."""
        old = OldMHA(shape=(L, D), name="test", embed_dim=D, num_heads=H)
        new = NewMHA(shape=(L, D), name="test", embed_dim=D, num_heads=H)
        assert new._extra_config["is_causal"] is True
        assert new._extra_config["use_rope"] is True
        assert new._extra_config["ln_eps"] == 1e-5
        assert old._extra_config["ln_eps"] == 1e-5

        key = jax.random.PRNGKey(42)
        k_p, k_x, k_z = jax.random.split(key, 3)
        old_cfg = dict(old._extra_config)
        new_cfg = dict(new._extra_config)

        old_params = _init_params(OldMHA, k_p, old_cfg)
        new_params = _init_params(NewMHA, k_p, new_cfg)
        for name in old_params.weights:
            _assert_identical(old_params.weights[name], new_params.weights[name])
        for name in old_params.biases:
            _assert_identical(old_params.biases[name], new_params.biases[name])

        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mha:in": x, "src->mha:skip": x}

        energy_old, state_old = _forward(OldMHA, old_params, inputs, state, old_cfg)
        energy_new, state_new = _forward(NewMHA, new_params, inputs, state, new_cfg)

        _assert_identical(state_old.z_mu, state_new.z_mu)
        _assert_identical(state_old.energy, state_new.energy)
        _assert_identical(energy_old, energy_new)


class TestVisionEquivalence:
    def test_vit_configuration_is_deterministic(self):
        """Two builds with vision settings produce the same forward."""
        old = NewMHA(
            shape=(L, D),
            name="t",
            embed_dim=D,
            num_heads=H,
            is_causal=False,
            use_rope=False,
            ln_eps=1e-6,
        )
        new = NewMHA(
            shape=(L, D),
            name="t",
            embed_dim=D,
            num_heads=H,
            is_causal=False,
            use_rope=False,
            ln_eps=1e-6,
        )
        assert old._extra_config["ln_eps"] == 1e-6
        assert new._extra_config["ln_eps"] == 1e-6
        assert new._extra_config["is_causal"] is False
        assert new._extra_config["use_rope"] is False

        key = jax.random.PRNGKey(42)
        k_p, k_x, k_z = jax.random.split(key, 3)
        old_cfg = dict(old._extra_config)
        new_cfg = dict(new._extra_config)

        old_params = _init_params(NewMHA, k_p, old_cfg)
        new_params = _init_params(NewMHA, k_p, new_cfg)
        for name in old_params.weights:
            _assert_identical(old_params.weights[name], new_params.weights[name])
        for name in old_params.biases:
            _assert_identical(old_params.biases[name], new_params.biases[name])

        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mha:in": x, "src->mha:skip": x}

        energy_old, state_old = _forward(NewMHA, old_params, inputs, state, old_cfg)
        energy_new, state_new = _forward(NewMHA, new_params, inputs, state, new_cfg)

        _assert_identical(state_old.z_mu, state_new.z_mu)
        _assert_identical(state_old.energy, state_new.energy)
        _assert_identical(energy_old, energy_new)


class TestCausalMask:
    def test_token_0_unchanged_when_token_5_perturbed(self):
        node = NewMHA(shape=(L, D), name="mha", embed_dim=D, num_heads=H)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(7)
        k_p, k_x, k_z, k_d = jax.random.split(key, 4)
        params = _init_params(NewMHA, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        delta = jax.random.normal(k_d, (D,))
        x_pert = x.at[:, PERTURB_POS, :].add(delta)
        state = _make_state(k_z)

        _, base = _forward(
            NewMHA, params, {"src->mha:in": x, "src->mha:skip": x}, state, cfg
        )
        _, pert = _forward(
            NewMHA,
            params,
            {"src->mha:in": x_pert, "src->mha:skip": x_pert},
            state,
            cfg,
        )

        _assert_identical(base.z_mu[:, 0, :], pert.z_mu[:, 0, :])
        assert not jnp.allclose(
            base.z_mu[:, PERTURB_POS, :], pert.z_mu[:, PERTURB_POS, :], atol=1e-5
        )


class TestBidirectional:
    def test_perturbing_one_token_changes_all_outputs(self):
        node = NewMHA(
            shape=(L, D),
            name="mha",
            embed_dim=D,
            num_heads=H,
            is_causal=False,
            use_rope=False,
            ln_eps=1e-6,
        )
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(2)
        k_p, k_x, k_z, k_d = jax.random.split(key, 4)
        params = _init_params(NewMHA, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        delta = jax.random.normal(k_d, (D,))
        x_pert = x.at[:, PERTURB_POS, :].add(delta)
        state = _make_state(k_z)

        _, out = _forward(
            NewMHA, params, {"src->mha:in": x, "src->mha:skip": x}, state, cfg
        )
        _, out_pert = _forward(
            NewMHA,
            params,
            {"src->mha:in": x_pert, "src->mha:skip": x_pert},
            state,
            cfg,
        )

        per_token = jnp.max(jnp.abs(out.z_mu - out_pert.z_mu), axis=-1)
        assert per_token.shape == (B, L)
        assert bool(jnp.all(per_token > 1e-5))


class TestRope:
    def test_rope_changes_output(self):
        with_rope = NewMHA(shape=(L, D), name="mha", embed_dim=D, num_heads=H)
        without = NewMHA(
            shape=(L, D),
            name="mha",
            embed_dim=D,
            num_heads=H,
            use_rope=False,
        )
        key = jax.random.PRNGKey(3)
        k_p, k_x, k_z = jax.random.split(key, 3)
        cfg_rope = dict(with_rope._extra_config)
        cfg_plain = dict(without._extra_config)
        params = _init_params(NewMHA, k_p, cfg_rope)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mha:in": x, "src->mha:skip": x}

        _, state_rope = _forward(NewMHA, params, inputs, state, cfg_rope)
        _, state_plain = _forward(NewMHA, params, inputs, state, cfg_plain)
        assert not jnp.allclose(state_rope.z_mu, state_plain.z_mu, atol=1e-6)


class TestSlots:
    def test_get_slots_names_and_flags(self):
        slots = NewMHA.get_slots()
        assert set(slots) == {"in", "skip", "dropout_mask"}
        assert len(slots) == 3
        assert slots["in"].is_multi_input is False
        assert slots["in"].is_variance_scalable is True
        assert slots["in"].is_skip_connection is False
        assert slots["skip"].is_skip_connection is True
        assert slots["skip"].is_variance_scalable is False
        assert slots["skip"].is_multi_input is False
        assert slots["dropout_mask"].is_variance_scalable is False
        assert slots["dropout_mask"].is_multi_input is False
        assert slots["dropout_mask"].is_skip_connection is False


class TestParamCount:
    def test_weight_and_bias_keys_and_shapes(self):
        node = NewMHA(shape=(L, D), name="mha", embed_dim=D, num_heads=H)
        params = _init_params(NewMHA, jax.random.PRNGKey(3), dict(node._extra_config))
        assert set(params.weights) == {"ln_gamma", "W_q", "W_k", "W_v", "W_o"}
        assert set(params.biases) == {"ln_beta", "b_q", "b_k", "b_v", "b_o"}
        assert params.weights["ln_gamma"].shape == (D,)
        assert params.biases["ln_beta"].shape == (D,)
        for name in ("W_q", "W_k", "W_v", "W_o"):
            assert params.weights[name].shape == (D, D)
        for name in ("b_q", "b_k", "b_v", "b_o"):
            assert params.biases[name].shape == (D,)
        n_params = sum(a.size for a in params.weights.values()) + sum(
            a.size for a in params.biases.values()
        )
        assert n_params == 4 * D * D + 6 * D


class TestDropoutMask:
    def test_forward_applies_dropout_mask(self):
        node = NewMHA(shape=(L, D), name="mha", embed_dim=D, num_heads=H)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(4)
        k_p, k_x, k_z, k_m = jax.random.split(key, 4)
        params = _init_params(NewMHA, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        keep = 0.5
        mask = jax.random.bernoulli(k_m, keep, (B, L, D)).astype(x.dtype) / keep

        _, without = _forward(
            NewMHA, params, {"src->mha:in": x, "src->mha:skip": x}, state, cfg
        )
        _, with_mask = _forward(
            NewMHA,
            params,
            {
                "src->mha:in": x,
                "src->mha:skip": x,
                "src->mha:dropout_mask": mask,
            },
            state,
            cfg,
        )
        assert not jnp.allclose(without.z_mu, with_mask.z_mu)
        # skip + (mha * mask) vs reconstructing mha as (skip + mha) - skip
        # differs by a float32 rounding ulp.
        expected = x + (without.z_mu - x) * mask
        assert jnp.allclose(with_mask.z_mu, expected, atol=1e-5)


class TestLnEps:
    @pytest.mark.parametrize("bad", [True, False, 0, 0.0, -1e-5, "1e-5", None])
    def test_rejects_non_positive_eps(self, bad):
        with pytest.raises(ValueError, match="ln_eps must be a positive float"):
            NewMHA(
                shape=(L, D),
                name="mha",
                embed_dim=D,
                num_heads=H,
                ln_eps=bad,
            )
