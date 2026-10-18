import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import pytest

from conftest import forward_energy

from fabricpc.core.activations import GeluActivation, IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import KaimingInitializer, NormalInitializer
from fabricpc.core.types import NodeInfo, NodeState
from fabricpc.nodes.ln_mlp1 import LnMlp1Node as NewMLP1
from fabricpc.nodes.transformer_v2 import LnMlp1Node as OldMLP1
from fabricpc.utils.helpers import layernorm

B, L, D, FF = 2, 16, 64, 128


def _make_state(key, batch_size=B, node_shape=(L, FF)):
    z_latent = jax.random.normal(key, (batch_size, *node_shape))
    zeros = jnp.zeros_like(z_latent)
    return NodeState(
        z_latent=z_latent,
        z_mu=zeros,
        error=zeros,
        energy=jnp.zeros(batch_size),
        latent_grad=zeros,
    )


def _make_node_info(node_cls, config, activation=None, in_edges=None):
    if in_edges is None:
        in_edges = ("src->mlp1:in",)
    return NodeInfo(
        name="mlp1",
        shape=(L, FF),
        node_type=node_cls.__name__,
        node_class=node_cls,
        node_config=config,
        activation=activation or GeluActivation(),
        energy=GaussianEnergy(),
        latent_init=NormalInitializer(),
        weight_init=KaimingInitializer(),
        slots={},
        in_degree=len(in_edges),
        out_degree=0,
        in_edges=in_edges,
        out_edges=(),
    )


def _init_params(node_cls, key, config):
    return node_cls.initialize_params(
        key=key,
        node_shape=(L, FF),
        input_shapes={},
        weight_init=KaimingInitializer(),
        config=config,
    )


def _forward(node_cls, params, inputs, state, config, activation=None):
    node_info = _make_node_info(
        node_cls,
        config,
        activation=activation,
        in_edges=tuple(inputs.keys()),
    )
    return forward_energy(node_cls, params, inputs, state, node_info)


def _predict_aux(params, inputs, state, config):
    info = _make_node_info(NewMLP1, config, in_edges=tuple(inputs))
    return NewMLP1.predict(params, inputs, state, info)[1]


def _pre_gelu(x, params, eps):
    x_norm = layernorm(x, params.weights["ln_gamma"], params.biases["ln_beta"], eps=eps)
    return jnp.dot(x_norm, params.weights["W_ff1"]) + params.biases["b_ff1"]


def _assert_identical(a, b):
    assert jnp.allclose(a, b, atol=0, rtol=0)


class TestLanguageModelEquivalence:
    def test_matches_transformer_v2_without_dropout(self):
        """Only the ``in`` slot is connected, matching the LM graph."""
        old = OldMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF)
        new = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF)
        assert new._extra_config["ln_eps"] == 1e-5
        assert old._extra_config["ln_eps"] == 1e-5
        assert set(OldMLP1.get_slots()) == {"in", "dropout_mask"}
        assert set(NewMLP1.get_slots()) == {"in", "dropout_mask"}

        key = jax.random.PRNGKey(42)
        k_p, k_x, k_z = jax.random.split(key, 3)
        old_cfg = dict(old._extra_config)
        new_cfg = dict(new._extra_config)
        old_params = _init_params(OldMLP1, k_p, old_cfg)
        new_params = _init_params(NewMLP1, k_p, new_cfg)
        for name in old_params.weights:
            _assert_identical(old_params.weights[name], new_params.weights[name])
        for name in old_params.biases:
            _assert_identical(old_params.biases[name], new_params.biases[name])

        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mlp1:in": x}

        energy_old, state_old = _forward(OldMLP1, old_params, inputs, state, old_cfg)
        energy_new, state_new = _forward(NewMLP1, new_params, inputs, state, new_cfg)

        _assert_identical(state_old.z_mu, state_new.z_mu)
        _assert_identical(state_old.energy, state_new.energy)
        _assert_identical(energy_old, energy_new)


class TestVisionEquivalence:
    def test_matches_vit_mlp1_with_dropout_mask(self):
        old = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF, ln_eps=1e-6)
        new = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF, ln_eps=1e-6)
        assert old._extra_config["ln_eps"] == 1e-6
        assert new._extra_config["ln_eps"] == 1e-6

        key = jax.random.PRNGKey(42)
        k_p, k_x, k_z, k_m = jax.random.split(key, 4)
        old_cfg = dict(old._extra_config)
        new_cfg = dict(new._extra_config)
        old_params = _init_params(NewMLP1, k_p, old_cfg)
        new_params = _init_params(NewMLP1, k_p, new_cfg)
        for name in old_params.weights:
            _assert_identical(old_params.weights[name], new_params.weights[name])
        for name in old_params.biases:
            _assert_identical(old_params.biases[name], new_params.biases[name])

        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        keep = 0.5
        mask = jax.random.bernoulli(k_m, keep, (B, L, FF)).astype(x.dtype) / keep
        inputs = {"src->mlp1:in": x, "src->mlp1:dropout_mask": mask}

        energy_old, state_old = _forward(NewMLP1, old_params, inputs, state, old_cfg)
        energy_new, state_new = _forward(NewMLP1, new_params, inputs, state, new_cfg)

        _assert_identical(state_old.z_mu, state_new.z_mu)
        _assert_identical(state_old.energy, state_new.energy)
        _assert_identical(
            _predict_aux(old_params, inputs, state, old_cfg),
            _predict_aux(new_params, inputs, state, new_cfg),
        )
        _assert_identical(energy_old, energy_new)


class TestShape:
    def test_expands_embed_dim_to_ff_dim(self):
        node = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(1)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(NewMLP1, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(NewMLP1, params, {"src->mlp1:in": x}, state, cfg)

        assert x.shape == (B, L, D)
        assert new_state.z_mu.shape == (B, L, FF)
        assert _predict_aux(params, {"src->mlp1:in": x}, state, cfg).shape == (B, L, FF)
        assert new_state.error.shape == (B, L, FF)


class TestGelu:
    def test_output_differs_from_linear_only(self):
        node = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(2)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(NewMLP1, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mlp1:in": x}

        _, gelu_state = _forward(NewMLP1, params, inputs, state, cfg)
        _, linear_state = _forward(
            NewMLP1, params, inputs, state, cfg, activation=IdentityActivation()
        )

        assert not jnp.allclose(gelu_state.z_mu, linear_state.z_mu, atol=1e-6)
        _assert_identical(
            gelu_state.z_mu,
            jax.nn.gelu(_predict_aux(params, {"src->mlp1:in": x}, state, cfg)),
        )
        _assert_identical(
            linear_state.z_mu, _predict_aux(params, {"src->mlp1:in": x}, state, cfg)
        )


class TestDropout:
    def test_zero_mask_zeros_output_and_ones_mask_is_noop(self):
        node = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(4)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(NewMLP1, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)

        _, plain = _forward(NewMLP1, params, {"src->mlp1:in": x}, state, cfg)
        _, zeros = _forward(
            NewMLP1,
            params,
            {"src->mlp1:in": x, "src->mlp1:dropout_mask": jnp.zeros((B, L, FF))},
            state,
            cfg,
        )
        _, ones = _forward(
            NewMLP1,
            params,
            {"src->mlp1:in": x, "src->mlp1:dropout_mask": jnp.ones((B, L, FF))},
            state,
            cfg,
        )

        _assert_identical(zeros.z_mu, jnp.zeros_like(zeros.z_mu))
        _assert_identical(ones.z_mu, plain.z_mu)
        assert not jnp.allclose(
            _predict_aux(params, {"src->mlp1:in": x}, state, cfg),
            jnp.zeros_like(_predict_aux(params, {"src->mlp1:in": x}, state, cfg)),
        )


class TestPredictionAux:
    def test_exposes_h_before_gelu(self):
        node = NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF, ln_eps=1e-6)
        cfg = dict(node._extra_config)
        key = jax.random.PRNGKey(6)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(NewMLP1, k_p, cfg)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        mask = jnp.zeros((B, L, FF))

        h = _pre_gelu(x, params, eps=1e-6)
        _, new_state = _forward(
            NewMLP1,
            params,
            {"src->mlp1:in": x, "src->mlp1:dropout_mask": mask},
            state,
            cfg,
        )

        _assert_identical(_predict_aux(params, {"src->mlp1:in": x}, state, cfg), h)
        _assert_identical(new_state.z_mu, jnp.zeros_like(h))
        assert not jnp.allclose(
            _predict_aux(params, {"src->mlp1:in": x}, state, cfg), new_state.z_mu
        )


class TestLnEps:
    @pytest.mark.parametrize("bad", [True, False, 0, 0.0, -1e-5, "1e-5", None])
    def test_rejects_non_positive_eps(self, bad):
        with pytest.raises(ValueError, match="ln_eps must be a positive float"):
            NewMLP1(shape=(L, FF), name="t", embed_dim=D, ff_dim=FF, ln_eps=bad)
