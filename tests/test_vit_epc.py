"""Tiny label-clamped ViT ePC checks; no optimizer updates or training."""

import jax
import jax.numpy as jnp
import pytest

from fabricpc.core import EPCInference, run_inference
from fabricpc.core.energy import graph_energy
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training import build_clamps, pc_weight_gradients
from fabricpc.utils.helpers import create_dropout_clamps


def _setup(use_mupc, dropout_rate=0.0):
    structure = create_vit_classifier(
        image_shape=(8, 8, 1),
        patch_size=4,
        num_classes=3,
        depth=2,
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
        inference=EPCInference(eta_infer=1e-4, infer_steps=1),
        use_mupc=use_mupc,
        dropout_rate=dropout_rate,
    )
    key = jax.random.PRNGKey(9)
    params = initialize_params(structure, key)
    batch = {
        "x": jax.random.normal(key, (2, 8, 8, 1)),
        "y": jax.nn.one_hot(jnp.array([0, 2]), 3),
    }
    clamps = build_clamps(batch, structure, clamp_target=True)
    clamps.update(create_dropout_clamps(structure, 2, key, training=True))
    state = initialize_graph_state(structure, 2, key, clamps=clamps, params=params)
    return structure, params, clamps, state


@pytest.mark.parametrize("use_mupc", [False, True])
def test_zero_error_derived_forward_matches_vit_initialization(use_mupc):
    structure, params, clamps, state = _setup(use_mupc)
    derived = EPCInference.derive_states(params, state, clamps, structure)
    for name in structure.nodes:
        assert jnp.allclose(derived.nodes[name].z_mu, state.nodes[name].z_mu, atol=1e-6)
        assert jnp.allclose(
            derived.nodes[name].z_latent, state.nodes[name].z_latent, atol=1e-6
        )


@pytest.mark.parametrize("use_mupc", [False, True])
def test_one_epc_step_reaches_every_vit_stage_and_keeps_clamps(use_mupc):
    structure, params, clamps, initial = _setup(use_mupc, dropout_rate=0.1)
    # One reverse pass must supply a label signal to all six custom node types.
    gradients = EPCInference.forward_value_and_grad(params, initial, clamps, structure)
    final = jax.jit(lambda p, state, c: run_inference(p, state, c, structure))(
        params, initial, clamps
    )
    assert jnp.isfinite(graph_energy(final, structure))
    assert graph_energy(final, structure) < graph_energy(initial, structure)
    for name, node in structure.nodes.items():
        value = final.nodes[name]
        if name in clamps:
            assert jnp.array_equal(value.z_latent, clamps[name]), name
        else:
            reference_grad = gradients.nodes[name].latent_grad
            assert jnp.any(reference_grad != 0), f"no label signal at {name}"
            # The compiled begin_segment recomputes predictions: float32
            # roundoff can create small nonzero starting errors. Check signal
            # propagation/direction, not bitwise zero-error initialization.
            assert jnp.any(value.error != 0), name
            assert jnp.vdot(value.latent_grad, reference_grad) > 0, name
            assert jnp.allclose(value.z_latent, value.z_mu + value.error, atol=1e-6)
        assert jnp.all(jnp.isfinite(value.z_mu)), name
    local_grads = pc_weight_gradients(params, final, structure, clamps)
    for name, node in structure.nodes.items():
        leaves = jax.tree.leaves(local_grads.nodes[name])
        if node.node_info.in_degree > 0:
            assert all(jnp.all(jnp.isfinite(g)) for g in leaves), name
            assert any(jnp.any(g != 0) for g in leaves), name


def test_dropout_task_rates_override_global_rate_reproducibly():
    structure, _, _, _ = _setup(False, dropout_rate=0.1)
    rates = {
        task: 0.5 if task.endswith("mlp1") else 0.25
        for task in structure.task_map
        if task.startswith("dropout_")
    }
    structure = structure._replace(config={**structure.config, "dropout_rates": rates})
    key = jax.random.PRNGKey(3)
    masks = create_dropout_clamps(structure, 2, key, training=True)
    repeated = create_dropout_clamps(structure, 2, key, training=True)
    eval_masks = create_dropout_clamps(structure, 2, key, training=False)
    for task, rate in rates.items():
        node = structure.task_map[task]
        assert jnp.array_equal(masks[node], repeated[node])
        assert jnp.all((masks[node] == 0) | jnp.isclose(masks[node], 1 / (1 - rate)))
        assert jnp.all(eval_masks[node] == 1)
