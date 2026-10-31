"""Heavy-ball inference and ViT wiring, without training or optimizer updates."""

import importlib.util
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.activations import IdentityActivation
from fabricpc.core.inference import InferenceSGD, InferenceSGDNormClip, run_inference
from fabricpc.core.inference_inertial import InferenceInertial
from fabricpc.core.learning import compute_local_weight_gradients
from fabricpc.core.topology import Edge
from fabricpc.core.types import NodeParams
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.nodes import Linear
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train_autoregressive import create_dropout_clamps


def _scalar_chain(solver, *, target=0.0):
    x = Linear(shape=(1,), name="x", activation=IdentityActivation())
    h = Linear(shape=(1,), name="h", activation=IdentityActivation())
    y = Linear(shape=(1,), name="y", activation=IdentityActivation())
    structure = graph(
        nodes=[x, h, y],
        edges=[
            Edge(source=x, target=h.slot("in")),
            Edge(source=h, target=y.slot("in")),
        ],
        task_map=TaskMap(x=x, y=y),
        inference=solver,
    )
    key = jax.random.PRNGKey(0)
    params = initialize_params(structure, key)
    params = params._replace(
        nodes={
            **params.nodes,
            "h": NodeParams({"x->h:in": jnp.zeros((1, 1))}, {"b": jnp.ones(1)}),
            "y": NodeParams({"h->y:in": jnp.ones((1, 1))}, {"b": jnp.zeros(1)}),
        }
    )
    clamps = {"x": jnp.zeros((1, 1)), "y": jnp.full((1, 1), target)}
    state = initialize_graph_state(structure, 1, key, clamps=clamps, params=params)
    return structure, params, clamps, state


def _tiny_vit(solver, *, use_mupc=False):
    structure = create_vit_classifier(
        image_shape=(8, 8, 1),
        patch_size=4,
        num_classes=3,
        depth=2,
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
        inference=solver,
        dropout_rate=0.1,
        use_mupc=use_mupc,
    )
    key = jax.random.PRNGKey(9)
    params = initialize_params(structure, key)
    clamps = {
        "image_input": jax.random.normal(key, (2, 8, 8, 1)),
        "classifier_head": jax.nn.one_hot(jnp.array([0, 2]), 3),
        **create_dropout_clamps(structure, 2, key, training=True),
    }
    state = initialize_graph_state(structure, 2, key, clamps=clamps, params=params)
    return structure, params, clamps, state


def _assert_close(actual, expected):
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


def test_matches_scalar_heavy_ball_recurrence():
    structure, params, clamps, initial = _scalar_chain(
        InferenceInertial(eta_infer=0.1, infer_steps=4, momentum=0.8)
    )
    # E(h) = .5*(h-1)^2 + .5*h^2, so dE/dh = 2*h-1.
    h, velocity = 1.0, 0.0
    for _ in range(4):
        velocity = 0.8 * velocity - 0.1 * (2 * h - 1)
        h += velocity
    result = run_inference(params, initial, clamps, structure)
    assert float(result.nodes["h"].z_latent[0, 0]) == pytest.approx(h, abs=1e-7)


@pytest.mark.parametrize("steps,momentum", [(0, 0.9), (1, 0.9), (5, 0.0)])
@pytest.mark.parametrize("use_mupc", [False, True])
def test_zero_steps_first_step_and_zero_momentum_match_sgd(steps, momentum, use_mupc):
    structure, params, clamps, initial = _tiny_vit(
        InferenceInertial(eta_infer=1e-3, infer_steps=steps, momentum=momentum),
        use_mupc=use_mupc,
    )
    ordinary = structure._replace(
        config={
            **structure.config,
            "inference": InferenceSGD(eta_infer=1e-3, infer_steps=steps),
        }
    )
    result = run_inference(params, initial, clamps, structure)
    expected = run_inference(params, initial, clamps, ordinary)
    _assert_close(result, expected)
    if steps == 0:
        _assert_close(result, initial)


def test_jit_clamps_local_gradients_and_velocity_reset():
    structure, params, clamps, initial = _tiny_vit(
        InferenceInertial(eta_infer=1e-4, infer_steps=5, momentum=0.8)
    )
    before = jax.tree.map(lambda v: np.array(v, copy=True), params)
    settle = jax.jit(lambda p, s, c: run_inference(p, s, c, structure))
    result = settle(params, initial, clamps)
    _assert_close(settle(params, initial, clamps), result)
    _assert_close(run_inference(params, initial, clamps, structure), result)
    for name, value in clamps.items():
        np.testing.assert_array_equal(result.nodes[name].z_latent, value)
    grads = compute_local_weight_gradients(params, result, structure)
    assert all(jnp.all(jnp.isfinite(v)) for v in jax.tree.leaves(grads))
    assert any(jnp.any(v != 0) for v in jax.tree.leaves(grads.nodes["classifier_head"]))
    for actual, original in zip(jax.tree.leaves(params), jax.tree.leaves(before)):
        np.testing.assert_array_equal(actual, original)


def test_velocity_accumulates_even_when_initial_latent_updates_round_away():
    structure, params, clamps, initial = _scalar_chain(
        InferenceInertial(eta_infer=1e-3, infer_steps=10, momentum=0.9),
        target=1.0 - 1e-5,
    )
    ordinary = structure._replace(
        config={
            **structure.config,
            "inference": InferenceSGD(eta_infer=1e-3, infer_steps=10),
        }
    )
    sgd = run_inference(params, initial, clamps, ordinary)
    inertial = run_inference(params, initial, clamps, structure)
    assert float(sgd.nodes["h"].z_latent[0, 0]) == 1.0
    assert float(inertial.nodes["h"].z_latent[0, 0]) < 1.0


def test_stateless_inference_does_not_silently_drop_momentum():
    structure, params, clamps, initial = _scalar_chain(InferenceInertial())
    with pytest.raises(NotImplementedError, match="velocity"):
        InferenceInertial.inference_step(
            params, initial, clamps, structure, structure.config["inference"].config
        )


@pytest.mark.parametrize(
    "options",
    [
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"momentum": float("nan")},
        {"eta_infer": 0.0},
        {"eta_infer": float("inf")},
        {"infer_steps": -1},
        {"infer_steps": 1.5},
        {"infer_steps": True},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        InferenceInertial(**options)


@pytest.fixture(scope="module")
def demo():
    path = Path(__file__).resolve().parents[1] / "examples/vit_classification_demo.py"
    spec = importlib.util.spec_from_file_location("inertial_vit_demo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_default_remains_spc_and_rejects_inertial_backprop(demo):
    assert demo.parse_args([]).solver == "spc"
    with pytest.raises(SystemExit):
        demo.parse_args(["--mode", "backprop", "--solver", "inertial"])


@pytest.mark.parametrize("solver", ["spc", "inertial"])
def test_demo_wiring_and_metadata_without_training(demo, tmp_path, monkeypatch, solver):
    seen = []

    def no_training(params, structure, loader, optimizer, config, rng_key, **kwargs):
        seen.append(structure.config["inference"])
        kwargs["iter_callback"](0, 0, 1.0)
        kwargs["epoch_callback"](0, params, structure, config, rng_key)
        return params, [], []

    monkeypatch.setattr(demo, "train_pcn", no_training)
    monkeypatch.setattr(
        demo,
        "train_backprop",
        lambda *a, **k: pytest.fail("unexpected backprop training"),
    )
    monkeypatch.setattr(
        demo,
        "evaluate_pcn_classification",
        lambda *a, **k: {"accuracy": 0.5, "energy": 0.0},
    )
    assert (
        demo.main(
            [
                "--mode",
                "pc",
                "--solver",
                solver,
                "--momentum",
                "0.8",
                "--quick",
                "--synthetic",
                "--dataset",
                "mnist",
                "--depth",
                "1",
                "--embed_dim",
                "8",
                "--num_heads",
                "2",
                "--mlp_dim",
                "16",
                "--batch_size",
                "2",
                "--dropout_rate",
                "0",
                "--infer_steps",
                "1",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    expected_class = InferenceInertial if solver == "inertial" else InferenceSGDNormClip
    assert type(seen[0]) is expected_class
    prefix = "pc_inertial" if solver == "inertial" else "pc"
    tag = f"{prefix}_mnist_seed0"
    metrics = json.loads((tmp_path / "metrics" / f"metrics_{tag}.json").read_text())
    with (tmp_path / "checkpoints" / f"ckpt_{tag}.pkl").open("rb") as handle:
        config = pickle.load(handle)["config"]
    assert config["solver"] == metrics["config"]["solver"] == solver
    assert config["momentum"] == (0.8 if solver == "inertial" else None)
    assert config["max_norm"] == (None if solver == "inertial" else 5.0)
