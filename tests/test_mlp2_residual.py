import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp

from conftest import forward_energy

from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import NormalInitializer, XavierInitializer
from fabricpc.core.types import NodeInfo, NodeParams, NodeState
from fabricpc.nodes.mlp2_residual import Mlp2ResidualNode as NewMLP2
from fabricpc.nodes.transformer_v2 import Mlp2ResidualNode as OldMLP2

B, L, D, FF = 2, 16, 64, 128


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


def _make_node_info(node_cls, config, in_edges):
    return NodeInfo(
        name="mlp2",
        shape=(L, D),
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


def _init_params(node_cls, key, config):
    return node_cls.initialize_params(
        key=key,
        node_shape=(L, D),
        input_shapes={},
        weight_init=XavierInitializer(),
        config=config,
    )


def _forward(node_cls, params, inputs, state, config):
    node_info = _make_node_info(node_cls, config, in_edges=tuple(inputs.keys()))
    return forward_energy(node_cls, params, inputs, state, node_info)


def _assert_identical(a, b):
    assert jnp.allclose(a, b, atol=0, rtol=0)


def _compare(old_cls, new_node, old_node, inputs, state, key_params):
    old_cfg = dict(old_node._extra_config)
    new_cfg = dict(new_node._extra_config)
    old_params = _init_params(old_cls, key_params, old_cfg)
    new_params = _init_params(NewMLP2, key_params, new_cfg)
    _assert_identical(old_params.weights["W_ff2"], new_params.weights["W_ff2"])
    _assert_identical(old_params.biases["b_ff2"], new_params.biases["b_ff2"])

    energy_old, state_old = _forward(old_cls, old_params, inputs, state, old_cfg)
    energy_new, state_new = _forward(NewMLP2, new_params, inputs, state, new_cfg)
    _assert_identical(state_old.z_mu, state_new.z_mu)
    _assert_identical(state_old.energy, state_new.energy)
    _assert_identical(energy_old, energy_new)


class TestLanguageModelEquivalence:
    def test_matches_transformer_v2(self):
        old = OldMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        new = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        key = jax.random.PRNGKey(42)
        k_p, k_in, k_res, k_z, k_m = jax.random.split(key, 5)
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)
        mask = jax.random.bernoulli(k_m, 0.5, (B, L, D)).astype(mlp1.dtype) / 0.5
        plain = {"mlp1->mlp2:in": mlp1, "mha->mlp2:residual": residual}
        masked = {**plain, "src->mlp2:dropout_mask": mask}

        _compare(OldMLP2, new, old, plain, state, k_p)
        _compare(OldMLP2, new, old, masked, state, k_p)


class TestVisionEquivalence:
    def test_matches_vit_mlp2(self):
        old = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        new = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        key = jax.random.PRNGKey(42)
        k_p, k_in, k_res, k_z, k_m = jax.random.split(key, 5)
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)
        mask = jax.random.bernoulli(k_m, 0.5, (B, L, D)).astype(mlp1.dtype) / 0.5
        plain = {"mlp1->mlp2:in": mlp1, "mha->mlp2:residual": residual}
        masked = {**plain, "src->mlp2:dropout_mask": mask}

        _compare(NewMLP2, new, old, plain, state, k_p)
        _compare(NewMLP2, new, old, masked, state, k_p)


class TestResidual:
    def test_zero_projection_passes_residual_through(self):
        node = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        key = jax.random.PRNGKey(2)
        k_in, k_res, k_z = jax.random.split(key, 3)
        params = NodeParams(
            weights={"W_ff2": jnp.zeros((FF, D))},
            biases={"b_ff2": jnp.zeros((D,))},
        )
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(
            NewMLP2,
            params,
            {"mlp1->mlp2:in": mlp1, "mha->mlp2:residual": residual},
            state,
            dict(node._extra_config),
        )
        _assert_identical(new_state.z_mu, residual)


class TestDropout:
    def test_zero_mask_equals_residual_only(self):
        node = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(4)
        k_p, k_in, k_res, k_z = jax.random.split(key, 4)
        params = _init_params(NewMLP2, k_p, cfg)
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)
        inputs = {
            "mlp1->mlp2:in": mlp1,
            "mha->mlp2:residual": residual,
            "src->mlp2:dropout_mask": jnp.zeros((B, L, D)),
        }

        _, new_state = _forward(NewMLP2, params, inputs, state, cfg)
        _assert_identical(new_state.z_mu, residual)


class TestShape:
    def test_output_shape_matches_residual(self):
        node = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(1)
        k_p, k_in, k_res, k_z = jax.random.split(key, 4)
        params = _init_params(NewMLP2, k_p, cfg)
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(
            NewMLP2,
            params,
            {"mlp1->mlp2:in": mlp1, "mha->mlp2:residual": residual},
            state,
            cfg,
        )
        assert mlp1.shape == (B, L, FF)
        assert residual.shape == (B, L, D)
        assert new_state.z_mu.shape == (B, L, D)
        assert new_state.error.shape == (B, L, D)
        assert new_state.energy.shape == (B,)


class TestSlots:
    def test_get_slots_names_and_flags(self):
        slots = NewMLP2.get_slots()
        assert set(slots) == {"in", "residual", "dropout_mask"}
        assert len(slots) == 3
        assert slots["in"].is_multi_input is False
        assert slots["residual"].is_skip_connection is True
        assert slots["residual"].is_variance_scalable is False
        assert slots["residual"].is_multi_input is False
        assert slots["dropout_mask"].is_variance_scalable is False
        assert slots["dropout_mask"].is_multi_input is False


class TestParamCount:
    def test_weight_and_bias_shapes(self):
        node = NewMLP2(shape=(L, D), name="t", embed_dim=D, ff_dim=FF)
        params = _init_params(NewMLP2, jax.random.PRNGKey(3), dict(node._extra_config))
        assert set(params.weights) == {"W_ff2"}
        assert set(params.biases) == {"b_ff2"}
        assert params.weights["W_ff2"].shape == (FF, D)
        assert params.biases["b_ff2"].shape == (D,)
        n_params = params.weights["W_ff2"].size + params.biases["b_ff2"].size
        assert n_params == FF * D + D
