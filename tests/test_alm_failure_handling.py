"""Nonfinite PC-ALM batches stop before replacing the last finite state."""

import importlib
import runpy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from fabricpc.core.inference_alm import InferenceLocalALM

ROOT = Path(__file__).resolve().parents[1]
training = importlib.import_module("fabricpc.training.train")


def stiff_problem():
    helpers = runpy.run_path(str(ROOT / "tests/test_local_alm.py"))
    s, p, c, st = helpers["problem"](
        InferenceLocalALM(
            eta_infer=0.1, dual_rate=0.5, infer_steps=120, learning_average=0.5
        )
    )
    p = p._replace(
        nodes={
            **p.nodes,
            "y": p.nodes["y"]._replace(weights={"h->y:in": jnp.array([[10.0]])}),
        }
    )
    return s, p, c, st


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


def demo_module():
    return runpy.run_path(str(ROOT / "examples/vit_classification_demo.py"))


def demo_args(tmp_path):
    return [
        "--mode",
        "pc",
        "--solver",
        "local_alm",
        "--disable_mupc",
        "--synthetic",
        "--dataset",
        "mnist",
        "--depth",
        "1",
        "--embed_dim",
        "4",
        "--num_heads",
        "2",
        "--mlp_dim",
        "8",
        "--batch_size",
        "2",
        "--dropout_rate",
        "0",
        "--max-train-batches",
        "1",
        "--max-test-batches",
        "1",
        "--output-dir",
        str(tmp_path),
    ]


def test_demo_saves_each_epoch_before_training_finishes(tmp_path):
    import pickle

    demo = demo_module()
    assert (
        demo["main"](
            [
                *demo_args(tmp_path),
                "--epochs",
                "2",
                "--infer_steps",
                "2",
                "--eta_infer",
                ".01",
            ]
        )
        == 0
    )
    for epoch in (1, 2):
        path = (
            tmp_path
            / "checkpoints"
            / f"ckpt_pc_local_alm_mnist_seed0_epoch{epoch:03d}.pkl"
        )
        with path.open("rb") as f:
            p = pickle.load(f)
        assert p["epoch"] == epoch
        assert all(np.isfinite(v).all() for v in jax.tree.leaves(p["params"]))


def test_demo_saves_replay_batch_and_last_finite_optimizer_on_failure(tmp_path):
    import pickle

    demo = demo_module()
    with pytest.raises(FloatingPointError):
        demo["main"](
            [
                *demo_args(tmp_path),
                "--epochs",
                "1",
                "--infer_steps",
                "60",
                "--eta_infer",
                "100",
            ]
        )
    with (tmp_path / "checkpoints/failure_pc_local_alm_mnist_seed0.pkl").open(
        "rb"
    ) as f:
        payload = pickle.load(f)
    assert payload["state"] == "before_rejected_batch"
    assert payload["batch_index"] == 1
    assert "x" in payload["batch"] and "y" in payload["batch"]
    assert all(
        np.isfinite(v).all()
        for v in jax.tree.leaves((payload["params"], payload["optimizer_state"]))
    )
