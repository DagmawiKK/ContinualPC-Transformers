"""Mathematical controls for the isolated curvature prototype."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.inference import gather_inputs
from fabricpc.core.inference_alm import InferenceLocalALM
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from scripts.experiment_factor_alm import calibrate, make_graph, solve, topology


def case():
    cfg = dict(
        image_shape=(8, 8, 1),
        patch_size=4,
        depth=1,
        embed_dim=4,
        num_heads=2,
        mlp_dim=8,
        output_precision=0.1,
    )
    graph = make_graph(cfg, "original", 12)
    p = initialize_params(graph, jax.random.PRNGKey(0))
    clamps = {
        graph.task_map["x"]: jax.random.normal(jax.random.PRNGKey(1), (1, 8, 8, 1)),
        graph.task_map["y"]: jax.nn.one_hot(jnp.array([2]), 10),
    }
    st = initialize_graph_state(
        graph, 1, jax.random.PRNGKey(2), clamps=clamps, params=p
    )
    return graph, p, clamps, st


def test_unconditioned_experiment_matches_original_activity_and_weight_updates():
    graph, p, clamps, st = case()
    metric = calibrate(p, st, clamps, graph, False, False)
    g, a, _ = jax.jit(lambda q, s: solve(q, s, clamps, graph, metric))(p, st)
    ref_g, b = jax.jit(
        lambda q, s: InferenceLocalALM.infer_and_compute_gradients(q, s, clamps, graph)
    )(p, st)
    for x, y in zip(jax.tree.leaves((g, a)), jax.tree.leaves((ref_g, b))):
        np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("bound_kind", ["one_inf", "spectral"])
@pytest.mark.parametrize("gain", [1.0, np.sqrt(8.0)])
def test_factor_local_bounds_control_full_normalized_constraint_operator(
    bound_kind, gain
):
    graph, p, clamps, st = case()
    names, parents, degrees = topology(graph, clamps)
    # Two MHA input slots alias one parent activity: count that variable once.
    assert len(parents["L0_mha"]) == 1
    assert degrees["L0_mha"] == 3
    scales, c, d, _ = jax.jit(
        lambda q, s: calibrate(q, s, clamps, graph, True, True, bound_kind, gain)
    )(p, st)
    sizes = [st.nodes[n].z_latent.size for n in names]

    def residual(v):
        nodes = dict(st.nodes)
        start = 0
        for n, size in zip(names, sizes):
            nodes[n] = nodes[n]._replace(
                z_latent=nodes[n].z_latent
                + scales[n]
                * v[start : start + size].reshape(nodes[n].z_latent.shape)
                / jnp.sqrt(d[n])
            )
            start += size
        trial = st._replace(nodes=nodes)
        values = []
        for n in names:
            info = graph.nodes[n].node_info
            _, ns = info.node_class.forward(
                p.nodes[n], gather_inputs(info, graph, trial), trial.nodes[n], info
            )
            values.append((c[n] * ns.error / scales[n]).ravel())
        return jnp.concatenate(values)

    matrix = np.asarray(jax.jacfwd(residual)(jnp.zeros(sum(sizes))))
    norm = np.linalg.svd(matrix, compute_uv=False)[0]
    assert np.isfinite(norm) and norm <= gain * 1.00001
    assert 0.1 * (2 * 1 + 0.5) * norm**2 < 4


def test_all_arms_start_with_identical_parameters():
    from scripts.experiment_factor_alm import ARMS

    cfg = dict(
        image_shape=(8, 8, 1),
        patch_size=4,
        depth=1,
        embed_dim=4,
        num_heads=2,
        mlp_dim=8,
        output_precision=0.1,
    )
    reference = None
    for arm in ARMS:
        p = initialize_params(make_graph(cfg, arm), jax.random.PRNGKey(0))
        if reference is None:
            reference = p
        for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(reference)):
            np.testing.assert_array_equal(a, b)
