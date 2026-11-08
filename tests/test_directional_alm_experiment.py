"""Controls for the experimental local metric and affine inertia claims."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.inference import gather_inputs
from fabricpc.core.inference_alm import InferenceLocalALM
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from scripts.experiment_directional_alm import (
    ARMS,
    apply_metric,
    calibrate,
    from_gram,
    layout,
    make_graph,
    solve,
)
from scripts.experiment_factor_alm import topology


def case(arm="original"):
    cfg = dict(
        image_shape=(8, 8, 1),
        patch_size=4,
        depth=1,
        embed_dim=4,
        num_heads=2,
        mlp_dim=8,
        output_precision=0.1,
    )
    graph = make_graph(cfg, arm, 12)
    p = initialize_params(graph, jax.random.PRNGKey(0))
    clamps = {
        graph.task_map["x"]: jax.random.normal(jax.random.PRNGKey(1), (1, 8, 8, 1)),
        graph.task_map["y"]: jax.nn.one_hot(jnp.array([2]), 10),
    }
    st = initialize_graph_state(
        graph, 1, jax.random.PRNGKey(2), clamps=clamps, params=p
    )
    return graph, p, clamps, st


def test_identity_metric_without_inertia_matches_production():
    graph, p, clamps, st = case()
    metric = calibrate(p, st, clamps, graph)
    g, a, _ = jax.jit(lambda q, s: solve(q, s, clamps, graph, metric))(p, st)
    ref_g, b = jax.jit(
        lambda q, s: InferenceLocalALM.infer_and_compute_gradients(q, s, clamps, graph)
    )(p, st)
    for x, y in zip(jax.tree.leaves((g, a)), jax.tree.leaves((ref_g, b))):
        np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("kind", ["diag", "token", "full"])
def test_majorizers_bound_arbitrary_coupled_local_gram(kind):
    jac = jax.random.normal(jax.random.PRNGKey(5), (12, 9))
    gram = jac @ jac.T + jnp.eye(12)
    c = np.asarray(from_gram(gram, 3, kind, np.sqrt(8)))
    if kind == "diag":
        matrix = np.diag(c)
    elif kind == "token":
        matrix = np.zeros((12, 12))
        for i in range(4):
            matrix[i * 3 : (i + 1) * 3, i * 3 : (i + 1) * 3] = c[i]
    else:
        matrix = c
    assert np.linalg.eigvalsh(matrix).min() > 0
    assert np.linalg.eigvalsh(matrix @ np.asarray(gram) @ matrix.T).max() < 8.0001


@pytest.mark.parametrize("kind", ["diag", "token", "full", "row_bound"])
def test_point_bound_on_actual_vit_including_duplicate_edges(kind):
    graph, p, clamps, st = case(kind)
    names, parents, _ = topology(graph, clamps)
    assert len(parents["L0_mha"]) == 1
    scales, transforms, degrees = jax.jit(lambda q, s: calibrate(q, s, clamps, graph))(
        p, st
    )
    sizes = [st.nodes[n].z_latent.size for n in names]

    def residual(v):
        nodes, start = dict(st.nodes), 0
        for n, size in zip(names, sizes):
            nodes[n] = nodes[n]._replace(
                z_latent=nodes[n].z_latent
                + scales[n]
                * v[start : start + size].reshape(nodes[n].z_latent.shape)
                / jnp.sqrt(degrees[n])
            )
            start += size
        trial = st._replace(nodes=nodes)
        result = []
        for n in names:
            info = graph.nodes[n].node_info
            _, ns = info.node_class.forward(
                p.nodes[n], gather_inputs(info, graph, trial), trial.nodes[n], info
            )
            result.append(
                apply_metric(
                    ns.error / scales[n],
                    transforms[n],
                    layout("row" if kind == "row_bound" else kind, info),
                ).ravel()
            )
        return jnp.concatenate(result)

    # Offline full graph Jacobian tests the factor-local construction; it is
    # never constructed by calibration, inference or training.
    matrix = np.asarray(jax.jacfwd(residual)(jnp.zeros(sum(sizes))))
    norm = np.linalg.svd(matrix, compute_uv=False)[0]
    assert norm <= np.sqrt(8) * 1.00001


def test_affine_inertial_schur_region_against_actual_update_eigenvalues():
    # Scalar singular mode of the primal-then-dual solver, no head loss.
    eta, rho, alpha = 0.1, 1.0, 0.5
    for mu in (0.0, 0.2, 0.5, 0.65, 0.7, 0.9):
        for lam in (0.1, 1.0, 5.0, 15.0, 20.0, 23.9, 24.1, 100.0):
            s = np.sqrt(lam)
            matrix = np.array(
                [
                    [1 - eta * rho * lam, mu, -eta * s],
                    [-eta * rho * lam, mu, -eta * s],
                    [
                        alpha * s * (1 - eta * rho * lam),
                        alpha * s * mu,
                        1 - alpha * eta * lam,
                    ],
                ]
            )
            stable = np.max(np.abs(np.linalg.eigvals(matrix))) < 1
            predicted = mu < rho / (rho + alpha) and eta * (
                2 * rho + alpha
            ) * lam < 4 * (1 + mu)
            assert stable == predicted, (mu, lam)


def test_fast_row_majorizer_matches_dense_local_jacobians():
    graph, p, clamps, st = case("row_bound")
    names, parents, _ = topology(graph, clamps)
    scales, transforms, _ = jax.jit(lambda q, s: calibrate(q, s, clamps, graph))(p, st)
    for name in names:
        info = graph.nodes[name].node_info
        pp = parents[name]
        sizes = [st.nodes[n].z_latent.size for n in pp]

        def prediction(v):
            values = gather_inputs(info, graph, st)
            start = 0
            for parent, size in zip(pp, sizes):
                z = st.nodes[parent].z_latent + scales[parent] * v[
                    start : start + size
                ].reshape(st.nodes[parent].z_latent.shape)
                for edge in values:
                    if graph.edges[edge].source == parent:
                        values[edge] = z
                start += size
            _, ns = info.node_class.forward(p.nodes[name], values, st.nodes[name], info)
            return (ns.z_mu / scales[name]).ravel()

        jac = (
            np.asarray(jax.jacfwd(prediction)(jnp.zeros(sum(sizes))))
            if sizes
            else np.zeros((st.nodes[name].z_latent.size, 0))
        )
        absolute = np.abs(jac)
        expected = np.sqrt(8) / np.sqrt(1 + absolute @ absolute.sum(axis=0))
        np.testing.assert_allclose(
            np.asarray(transforms[name]).ravel(), expected, rtol=3e-6, atol=3e-6
        )


def test_experiment_arms_have_identical_initial_weights():
    ref = None
    for arm in ARMS:
        _, p, _, _ = case(arm)
        if ref is None:
            ref = p
        for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(ref)):
            np.testing.assert_array_equal(a, b)
