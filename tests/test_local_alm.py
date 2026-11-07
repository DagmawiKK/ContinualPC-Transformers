"""Primal-dual PC recovers credit through local, live nonlinear factors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.inference import InferenceSGD, run_inference
from fabricpc.core.inference_alm import InferenceLocalALM
from fabricpc.core.learning import compute_local_weight_gradients
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import FeedforwardStateInit, initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes.identity import IdentityNode
from fabricpc.nodes.linear import Linear
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train import get_graph_param_gradient
from fabricpc.training.train_backprop import compute_forward_pass


def problem(solver):
    x = IdentityNode(shape=(1,), name="x")
    h = Linear(shape=(1,), name="h", use_bias=False)
    y = Linear(shape=(1,), name="y", use_bias=False)
    s = graph(
        nodes=[x, h, y],
        edges=[
            Edge(source=x, target=h.slot("in")),
            Edge(source=h, target=y.slot("in")),
        ],
        task_map=TaskMap(x=x, y=y),
        inference=solver,
        graph_state_initializer=FeedforwardStateInit(),
    )
    p = initialize_params(s, jax.random.PRNGKey(0))
    p = p._replace(
        nodes={
            **p.nodes,
            "h": p.nodes["h"]._replace(weights={"x->h:in": jnp.array([[1.5]])}),
            "y": p.nodes["y"]._replace(weights={"h->y:in": jnp.array([[1.0]])}),
        }
    )
    c = {"x": jnp.ones((1, 1)), "y": jnp.zeros((1, 1))}
    st = initialize_graph_state(s, 1, jax.random.PRNGKey(1), clamps=c, params=p)
    return s, p, c, st


@pytest.mark.parametrize("normalization", ["none", "rms"])
def test_primal_dual_equilibrium_has_feasible_states_and_correct_credit(normalization):
    s, p, c, st = problem(
        InferenceLocalALM(
            eta_infer=0.1, dual_rate=0.5, infer_steps=600, normalization=normalization
        )
    )
    g, final = jax.jit(
        lambda p: type(s.config["inference"]).infer_and_compute_gradients(p, st, c, s)
    )(p)
    # At feasibility h=1.5, y_hat=h. dL/dw_h=1.5 and dL/dw_y=2.25.
    np.testing.assert_allclose(final.nodes["h"].z_latent, 1.5, atol=1e-4)
    np.testing.assert_allclose(g.nodes["h"].weights["x->h:in"], 1.5, atol=2e-4)
    np.testing.assert_allclose(g.nodes["y"].weights["h->y:in"], 2.25, atol=2e-4)
    np.testing.assert_array_equal(final.nodes["x"].z_latent, c["x"])
    np.testing.assert_array_equal(final.nodes["y"].z_latent, c["y"])


def test_zero_dual_rate_unscaled_solver_recovers_classical_pc():
    s, p, c, st = problem(
        InferenceLocalALM(
            eta_infer=0.01, dual_rate=0, infer_steps=12, normalization="none"
        )
    )
    original = s._replace(config={**s.config, "inference": InferenceSGD(0.01, 12)})
    expected = run_inference(p, st, c, original)
    g, actual = type(s.config["inference"]).infer_and_compute_gradients(p, st, c, s)
    eg = compute_local_weight_gradients(p, expected, original)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(eg)):
        np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_allclose(
        actual.nodes["h"].z_latent, expected.nodes["h"].z_latent, atol=1e-6
    )


def test_training_entry_point_keeps_the_dual_learning_signal():
    s, p, c, _ = problem(
        InferenceLocalALM(eta_infer=0.1, dual_rate=0.5, infer_steps=600)
    )
    g, _, state = get_graph_param_gradient(p, c, s, jax.random.PRNGKey(1))
    np.testing.assert_allclose(g.nodes["h"].weights["x->h:in"], 1.5, atol=2e-4)
    with pytest.raises(ValueError, match="auxiliary"):
        compute_local_weight_gradients(p, state, s)


def test_first_round_respects_graph_distance_and_label_independent_scales():
    x = IdentityNode(shape=(1,), name="x")
    a = Linear(shape=(1,), name="a", use_bias=False)
    b = Linear(shape=(1,), name="b", use_bias=False)
    y = Linear(shape=(1,), name="y", use_bias=False)
    s = graph(
        nodes=[x, a, b, y],
        edges=[
            Edge(source=x, target=a.slot("in")),
            Edge(source=a, target=b.slot("in")),
            Edge(source=b, target=y.slot("in")),
        ],
        task_map=TaskMap(x=x, y=y),
        inference=InferenceLocalALM(infer_steps=1),
        graph_state_initializer=FeedforwardStateInit(),
    )
    p = jax.tree.map(jnp.ones_like, initialize_params(s, jax.random.PRNGKey(0)))
    c = {"x": jnp.ones((1, 1)), "y": jnp.zeros((1, 1))}
    st = initialize_graph_state(s, 1, jax.random.PRNGKey(1), clamps=c, params=p)
    final, _, _ = InferenceLocalALM.run_with_auxiliary(p, st, c, s)
    np.testing.assert_array_equal(final.nodes["a"].z_latent, st.nodes["a"].z_latent)
    assert not np.allclose(final.nodes["b"].z_latent, st.nodes["b"].z_latent)


@pytest.mark.parametrize("learning_average", [0.0, 0.5])
def test_learning_does_not_differentiate_through_inference(learning_average):
    s, p, c, st = problem(
        InferenceLocalALM(infer_steps=10, learning_average=learning_average)
    )
    trajectory_derivative = jax.grad(
        lambda q: InferenceLocalALM.infer_and_compute_gradients(q, st, c, s)[1]
        .nodes["h"]
        .z_latent.sum()
    )(p)
    for leaf in jax.tree.leaves(trajectory_derivative):
        np.testing.assert_array_equal(leaf, jnp.zeros_like(leaf))
    # A local h-weight partial may depend on h's own weights, but must not
    # acquire a derivative through downstream inference/dual computations.
    derivative = jax.grad(
        lambda q: InferenceLocalALM.infer_and_compute_gradients(q, st, c, s)[0]
        .nodes["h"]
        .weights["x->h:in"]
        .sum()
    )(p)
    np.testing.assert_array_equal(derivative.nodes["y"].weights["h->y:in"], 0.0)
    assert jnp.any(derivative.nodes["h"].weights["x->h:in"] != 0)


def test_temporal_learning_average_matches_independent_prefix_solves():
    s, p, c, st = problem(InferenceLocalALM(infer_steps=6, learning_average=0.5))
    averaged, final = InferenceLocalALM.infer_and_compute_gradients(p, st, c, s)
    references = []
    for steps in (4, 5, 6):
        prefix = s._replace(
            config={**s.config, "inference": InferenceLocalALM(infer_steps=steps)}
        )
        g, last = InferenceLocalALM.infer_and_compute_gradients(p, st, c, prefix)
        references.append(g)
    expected = jax.tree.map(lambda *values: sum(values) / 3, *references)
    for a, b in zip(jax.tree.leaves(averaged), jax.tree.leaves(expected)):
        np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_allclose(
        final.nodes["h"].z_latent, last.nodes["h"].z_latent, atol=1e-6
    )


def test_four_block_vit_recovers_label_sensitive_patch_credit():
    s = create_vit_classifier(
        image_shape=(8, 8, 1),
        patch_size=4,
        num_classes=10,
        depth=4,
        embed_dim=16,
        num_heads=2,
        mlp_dim=32,
        inference=InferenceLocalALM(infer_steps=120),
        dropout_rate=0,
        use_mupc=False,
    )
    p = initialize_params(s, jax.random.PRNGKey(0))
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 8, 8, 1))
    y = jnp.eye(10)[jnp.arange(2)]

    def local(q, labels):
        return get_graph_param_gradient(
            q, {"x": x, "y": labels}, s, jax.random.PRNGKey(123)
        )[0]

    def control_loss(q):
        state = compute_forward_pass(q, s, {"x": x}, jax.random.PRNGKey(123))
        prob = state.nodes[s.task_map["y"]].z_mu
        return -jnp.sum(y * jnp.log(jnp.clip(prob, 1e-7, 1)))

    ga = jax.jit(local)(p, y).nodes["patch_embed"]
    gb = jax.jit(local)(p, jnp.roll(y, 1, axis=-1)).nodes["patch_embed"]
    reference = jax.jit(jax.grad(control_loss))(p).nodes["patch_embed"]

    def flat(tree):
        return np.concatenate([np.asarray(v).ravel() for v in jax.tree.leaves(tree)])

    actual, expected = flat(ga), flat(reference)
    cosine = actual @ expected / (np.linalg.norm(actual) * np.linalg.norm(expected))
    assert cosine > 0.9
    assert np.linalg.norm(flat(ga) - flat(gb)) > 0.1 * np.linalg.norm(expected)
