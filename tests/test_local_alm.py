"""Primal-dual PC recovers credit through local, live nonlinear factors."""

import importlib
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import optax

from fabricpc.core.inference import InferenceSGD, InferenceSGDNormClip, run_inference
from fabricpc.core.activations import TanhActivation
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

training = importlib.import_module("fabricpc.training.train")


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


@pytest.mark.parametrize(
    "solver",
    [
        InferenceSGDNormClip(eta_infer=0.1, infer_steps=8, max_norm=0.3),
        InferenceLocalALM(eta_infer=0.1, infer_steps=8, dual_rate=0.5, max_step=0.2),
    ],
)
def test_credit_trace_matches_solver_and_isolates_label_changes(solver):
    from diagnostics.vit_credit_trace import LAYER_METRICS, trace_credit

    structure, params, _, _ = problem(solver)
    clamps = {"x": jnp.ones((2, 1)), "y": jnp.array([[0.0], [1.0]])}
    key = jax.random.PRNGKey(1)

    def run(clamps):
        initial = initialize_graph_state(structure, 2, key, clamps=clamps, params=params)
        final, duals, (metrics, _, _) = trace_credit(params, initial, clamps, structure)
        expected = run_inference(params, initial, clamps, structure)
        np.testing.assert_allclose(
            final.nodes["h"].z_latent, expected.nodes["h"].z_latent, atol=1e-6
        )
        if isinstance(solver, InferenceLocalALM):
            _, expected_duals, _ = solver.run_with_auxiliary(params, initial, clamps, structure)
            np.testing.assert_allclose(duals["h"], expected_duals["h"], atol=1e-6)
        return dict(zip(LAYER_METRICS, np.asarray(metrics)[:, 0, :].T))

    metrics = run(clamps)
    assert metrics["prediction_error_energy"][0] == 0
    np.testing.assert_allclose(metrics["incoming_label_rms"][0], 1.0)
    if isinstance(solver, InferenceSGDNormClip):
        # Both messages exceed the clip and have the same sign.
        assert metrics["displacement_label_rms"][0] == 0
    else:
        assert metrics["displacement_label_rms"][0] > 0
    control = run({**clamps, "y": jnp.zeros_like(clamps["y"])})
    for name in LAYER_METRICS:
        if name.endswith("_label_rms"):
            np.testing.assert_array_equal(control[name], 0.0)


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


def stiff_problem():
    structure, params, clamps, state = problem(
        InferenceLocalALM(
            eta_infer=0.1, dual_rate=0.5, infer_steps=120, learning_average=0.5
        )
    )
    params = params._replace(
        nodes={
            **params.nodes,
            "y": params.nodes["y"]._replace(weights={"h->y:in": jnp.array([[10.0]])}),
        }
    )
    return structure, params, clamps, state


@pytest.mark.parametrize("pmap", [False, True])
def test_training_stops_and_supplies_last_finite_state_to_failure_callback(pmap):
    s, p, c, _ = stiff_problem()
    captured = []
    optimizer = optax.adam(0.001)
    with pytest.raises(FloatingPointError, match="epoch 1.*batch 1"):
        training.train_pcn(
            p,
            s,
            [c],
            optimizer,
            {
                "num_epochs": 1,
                "nonfinite_callback": lambda *args: captured.append(args),
            },
            jax.random.PRNGKey(1),
            use_tqdm=False,
            pmap_single_device=pmap,
        )
    assert len(captured) == 1
    _, _, last_params, last_os, _, _, _ = captured[0]
    for a, b in zip(jax.tree.leaves(last_params), jax.tree.leaves(p)):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(jax.tree.leaves(last_os), jax.tree.leaves(optimizer.init(p))):
        np.testing.assert_array_equal(a, b)


def test_optimizer_overflow_is_reported_even_if_energy_and_params_are_finite(
    monkeypatch,
):
    s, p, c, st = stiff_problem()
    enormous = jax.tree.map(lambda a: jnp.full_like(a, 1e30), p)
    monkeypatch.setattr(
        training,
        "get_graph_param_gradient",
        lambda *args: (enormous, jnp.array(1.0), st),
    )
    optimizer = optax.adam(0.001)
    _, _, energy, _ = training.train_step(
        p, optimizer.init(p), c, s, optimizer, jax.random.PRNGKey(1)
    )
    assert np.isnan(energy)


@pytest.mark.parametrize("normalization", ["none", "rms"])
def test_nonlinear_primal_dual_steps_and_local_partials_match_analytic_updates(
    normalization,
):
    x = IdentityNode(shape=(1,), name="x")
    hidden = Linear(shape=(1,), name="h", use_bias=False, activation=TanhActivation())
    output = Linear(shape=(1,), name="y", use_bias=False, activation=TanhActivation())
    solver = InferenceLocalALM(
        eta_infer=0.1,
        infer_steps=2,
        dual_rate=0.2,
        penalty=1.3,
        normalization=normalization,
    )
    structure = graph(
        nodes=[x, hidden, output],
        edges=[
            Edge(source=x, target=hidden.slot("in")),
            Edge(source=hidden, target=output.slot("in")),
        ],
        task_map=TaskMap(x=x, y=output),
        inference=solver,
        graph_state_initializer=FeedforwardStateInit(),
    )
    params = initialize_params(structure, jax.random.PRNGKey(0))
    params = params._replace(
        nodes={
            **params.nodes,
            "h": params.nodes["h"]._replace(weights={"x->h:in": jnp.array([[0.8]])}),
            "y": params.nodes["y"]._replace(weights={"h->y:in": jnp.array([[1.2]])}),
        }
    )
    clamps = {"x": jnp.array([[0.4]]), "y": jnp.array([[0.2]])}
    initial = initialize_graph_state(
        structure, 1, jax.random.PRNGKey(1), clamps=clamps, params=params
    )
    initial = initial._replace(
        nodes={
            **initial.nodes,
            "h": initial.nodes["h"]._replace(z_latent=jnp.array([[-0.5]])),
        }
    )
    # Independent scalar equations: the output tanh derivative changes after
    # each primal step. A frozen Jacobian or a misplaced final dual step fails.
    scale = 0.5 if normalization == "rms" else 1.0
    h, dual = -0.5, 0.0
    prediction = math.tanh(0.8 * 0.4)
    for index in range(2):
        output_prediction = math.tanh(1.2 * h)
        force = (
            1.3 * (h - prediction) / scale**2
            + dual / scale
            - 1.2 * (1 - output_prediction**2) * (0.2 - output_prediction)
        )
        h -= 0.1 * scale**2 * force
        if index == 0:
            dual += 0.2 * (h - prediction) / scale
    _, actual_duals, _ = solver.run_with_auxiliary(params, initial, clamps, structure)
    gradients, final = solver.infer_and_compute_gradients(
        params, initial, clamps, structure
    )
    expected_hidden_gradient = (
        -(1.3 * (h - prediction) / scale + dual) / scale * (1 - prediction**2) * 0.4
    )
    expected_output_gradient = (
        -(0.2 - math.tanh(1.2 * h)) * (1 - math.tanh(1.2 * h) ** 2) * h
    )
    np.testing.assert_allclose(final.nodes["h"].z_latent, h, atol=1e-6)
    np.testing.assert_allclose(actual_duals["h"], dual, atol=1e-6)
    np.testing.assert_allclose(final.nodes["y"].z_mu, math.tanh(1.2 * h), atol=1e-6)
    np.testing.assert_allclose(
        gradients.nodes["h"].weights["x->h:in"], expected_hidden_gradient, atol=1e-6
    )
    np.testing.assert_allclose(
        gradients.nodes["y"].weights["h->y:in"], expected_output_gradient, atol=1e-6
    )


@pytest.mark.parametrize(
    "config",
    [
        {"normalization": "unknown"},
        {"eta_infer": 0},
        {"eta_infer": float("nan")},
        {"eta_infer": True},
        {"infer_steps": -1},
        {"infer_steps": 0.5},
        {"infer_steps": True},
        {"dual_rate": -0.1},
        {"penalty": 0},
        {"min_scale": 0},
        {"max_step": 0},
        {"learning_average": 1.1},
        {"learning_average": float("nan")},
        {"learning_average": True},
    ],
)
def test_invalid_solver_settings_are_rejected(config):
    with pytest.raises(ValueError):
        InferenceLocalALM(**config)


def test_solver_is_available_through_the_core_interface():
    from fabricpc.core import InferenceLocalALM as public_solver

    assert public_solver is InferenceLocalALM


@pytest.mark.parametrize("normalization", ["none", "rms"])
def test_branched_graph_sums_credit_from_both_children(normalization):
    x = IdentityNode(shape=(1,), name="x")
    a = Linear(shape=(1,), name="a", use_bias=False)
    b = Linear(shape=(1,), name="b", use_bias=False)
    y = Linear(shape=(1,), name="y", use_bias=False)
    solver = InferenceLocalALM(
        eta_infer=0.05,
        dual_rate=0.2,
        infer_steps=800,
        normalization=normalization,
        learning_average=0.5,
    )
    structure = graph(
        nodes=[x, a, b, y],
        edges=[
            Edge(source=x, target=a.slot("in")),
            Edge(source=a, target=b.slot("in")),
            Edge(source=a, target=y.slot("in")),
            Edge(source=b, target=y.slot("in")),
        ],
        task_map=TaskMap(x=x, y=y),
        inference=solver,
        graph_state_initializer=FeedforwardStateInit(),
    )
    params = initialize_params(structure, jax.random.PRNGKey(0))
    weights = {
        "a": {"x->a:in": 1.5},
        "b": {"a->b:in": 0.5},
        "y": {"a->y:in": 0.7, "b->y:in": -0.2},
    }
    params = params._replace(
        nodes={
            **params.nodes,
            **{
                name: params.nodes[name]._replace(
                    weights={key: jnp.array([[value]]) for key, value in values.items()}
                )
                for name, values in weights.items()
            },
        }
    )
    batch = {"x": jnp.ones((1, 1)), "y": jnp.array([[0.3]])}
    gradients, _, final = jax.jit(
        lambda p: get_graph_param_gradient(p, batch, structure, jax.random.PRNGKey(1))
    )(params)
    # y_hat = .7*a - .2*b = .9, a=1.5*x, b=.5*a.
    # Credit into a includes its direct path and the path through b.
    expected = {
        "a": {"x->a:in": 0.36},
        "b": {"a->b:in": -0.18},
        "y": {"a->y:in": 0.9, "b->y:in": 0.45},
    }
    np.testing.assert_allclose(final.nodes["a"].z_latent, 1.5, atol=1e-4)
    np.testing.assert_allclose(final.nodes["b"].z_latent, 0.75, atol=1e-4)
    for name, values in expected.items():
        for key, value in values.items():
            np.testing.assert_allclose(
                gradients.nodes[name].weights[key], value, atol=2e-4
            )


def test_scales_are_label_independent_and_auxiliary_state_resets_each_solve():
    structure, params, clamps, initial = problem(InferenceLocalALM(infer_steps=8))
    first = InferenceLocalALM.run_with_auxiliary(params, initial, clamps, structure)
    repeated = InferenceLocalALM.run_with_auxiliary(params, initial, clamps, structure)
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(repeated)):
        np.testing.assert_array_equal(a, b)
    changed_clamps = {**clamps, "y": jnp.ones((1, 1))}
    changed_initial = initialize_graph_state(
        structure, 1, jax.random.PRNGKey(1), clamps=changed_clamps, params=params
    )
    _, _, changed_scales = InferenceLocalALM.run_with_auxiliary(
        params, changed_initial, changed_clamps, structure
    )
    np.testing.assert_array_equal(first[2]["h"], changed_scales["h"])
