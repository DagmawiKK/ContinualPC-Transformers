"""Fixed-data diagnostics only: never call a trainer or update parameters."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.inference import InferenceSGDNormClip, run_inference
from fabricpc.core.inference_epc import EPCInference
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training import pc_weight_gradients
from fabricpc.utils.vit_logger import ViTLogger


def _setup(solver, samples=2):
    graph = create_vit_classifier(
        image_shape=(8, 8, 1),
        patch_size=4,
        num_classes=3,
        depth=1,
        embed_dim=4,
        num_heads=2,
        mlp_dim=8,
        inference=solver,
        use_mupc=False,
        dropout_rate=0.1,
    )
    key = jax.random.PRNGKey(2)
    params = initialize_params(graph, key)
    batch = (
        jax.random.normal(key, (samples, 8, 8, 1)),
        jax.nn.one_hot(jnp.arange(samples) % 3, 3),
    )
    return graph, params, batch, key


def _rows(logger):
    def reject_nan(value):
        raise AssertionError(f"invalid JSON number {value}")

    return [
        json.loads(line, parse_constant=reject_nan)
        for line in (logger.path / "trace.jsonl").read_text().splitlines()
    ]


@pytest.mark.parametrize(
    "solver",
    [
        InferenceSGDNormClip(eta_infer=1e-3, infer_steps=3),
        EPCInference(eta_infer=1e-4, infer_steps=3),
    ],
    ids=["spc", "epc"],
)
def test_probe_matches_current_state_energy_and_local_gradients(tmp_path, solver):
    structure, params, batch, key = _setup(solver)
    before = jax.tree.map(lambda v: np.array(v, copy=True), params)
    logger = ViTLogger(structure, tmp_path, batch, key)
    assert logger.record(params, 0)
    rows = _rows(logger)
    assert [row["step"] for row in rows] == [0, 1, 2, 3]
    assert all(row["nodes"]["classifier_head"]["clamped"] for row in rows)
    assert all(node["finite"] for row in rows for node in row["nodes"].values())

    def reference(p):
        state = initialize_graph_state(
            structure, 2, key, clamps=logger.clamps, params=p
        )
        state = run_inference(p, state, logger.clamps, structure)
        state = type(solver).zero_grads(p, state, logger.clamps, structure)
        state = type(solver).forward_value_and_grad(p, state, logger.clamps, structure)
        return state, pc_weight_gradients(p, state, structure, logger.clamps)

    state, grads = jax.jit(reference)(params)
    last = rows[-1]
    assert last["total_energy"] == pytest.approx(
        sum(float(jnp.mean(state.nodes[n].energy)) for n in last["nodes"]), rel=1e-5
    )
    for name, stats in last["nodes"].items():
        assert stats["error_rms"] == pytest.approx(
            float(jnp.sqrt(jnp.mean(state.nodes[name].error ** 2))), abs=1e-6
        )
        expected = np.sqrt(
            sum(float(jnp.sum(g * g)) for g in jax.tree.leaves(grads.nodes[name]))
        )
        assert stats["local_weight_grad_l2"] == pytest.approx(
            expected, rel=1e-4, abs=1e-6
        )
    for actual, original in zip(jax.tree.leaves(params), jax.tree.leaves(before)):
        np.testing.assert_array_equal(actual, original)
    metadata = json.loads((logger.path / "metadata.json").read_text())
    assert metadata["gradient_coordinate"] == (
        "error" if isinstance(solver, EPCInference) else "latent"
    )
    with np.load(logger.path / "probe_batch.npz") as saved:
        np.testing.assert_array_equal(saved["classifier_head"], batch[1])
        for name in saved.files:
            if name.startswith("dropout_"):
                assert np.all(saved[name] == 1)
    with np.load(logger.path / "state_epoch_0000.npz") as saved:
        assert len(saved.files) == 4 * len(last["nodes"])
        assert all(saved[name].shape[0] == 1 for name in saved.files)
        for name in last["nodes"]:
            np.testing.assert_allclose(
                saved[f"{name}__z_latent"],
                np.asarray(state.nodes[name].z_latent[:1]),
                rtol=1e-5,
                atol=1e-6,
            )


def test_sparse_trace_includes_tail_and_logging_is_scheduled(tmp_path):
    structure, params, batch, key = _setup(InferenceSGDNormClip(infer_steps=23))
    logger = ViTLogger(structure, tmp_path, batch, key, every=2)
    assert logger.record(params, 0)
    assert not logger.record(params, 0)
    assert not logger.record(params, 1)
    assert logger.record(params, 2)
    assert logger.record(params, 3, final=True, test_metrics={"accuracy": 0.5})
    rows = _rows(logger)
    for epoch in (0, 2, 3):
        steps = [r["step"] for r in rows if r["epoch"] == epoch]
        assert steps[0] == 0 and steps[-1] == 23
        assert len(steps) <= 11
    assert rows[-1]["test_metrics"] == {"accuracy": 0.5}
    assert len(list(logger.path.glob("state_*.npz"))) == 3
    other = ViTLogger(structure, tmp_path, batch, key)
    assert other.path != logger.path


def test_logits_diagnostic_exposes_clipping_without_changing_objective(tmp_path):
    structure, params, batch, key = _setup(InferenceSGDNormClip(infer_steps=0))
    head = params.nodes["classifier_head"]
    head = head._replace(
        weights=jax.tree.map(jnp.zeros_like, head.weights),
        biases={"b": jnp.array([40.0, -40.0, 0.0])},
    )
    params = params._replace(nodes={**params.nodes, "classifier_head": head})
    batch = (batch[0], jax.nn.one_hot(jnp.ones(2, dtype=jnp.int32), 3))
    logger = ViTLogger(structure, tmp_path, batch, key)
    logger.record(params, 0)
    row = _rows(logger)[0]
    assert row["stable_ce"] == pytest.approx(80.0)
    assert row["clipped_ce"] == pytest.approx(-np.log(1e-7))
    assert row["clipped_target_fraction"] == 1
    assert row["nodes"]["classifier_head"]["local_weight_grad_l2"] == 0


def test_nonfinite_values_are_null_and_marked(tmp_path):
    structure, params, batch, key = _setup(EPCInference(infer_steps=0))
    logger = ViTLogger(structure, tmp_path, batch, key)
    bad = jax.tree.map(lambda value: jnp.full_like(value, jnp.nan), params)
    logger.record(bad, 0)
    row = _rows(logger)[0]
    assert row["total_energy"] is None
    assert not row["nodes"]["patch_embed"]["finite"]
    assert row["nodes"]["patch_embed"]["latent_rms"] is None


def test_invalid_frequency_is_rejected_before_writing(tmp_path):
    structure, _, batch, key = _setup(EPCInference(infer_steps=0))
    with pytest.raises(ValueError, match="frequency"):
        ViTLogger(structure, tmp_path / "new", batch, key, every=0)
    assert not (tmp_path / "new").exists()


def test_tiny_latent_signal_is_not_lost_in_logged_rms(tmp_path):
    structure, params, batch, key = _setup(InferenceSGDNormClip(infer_steps=0))
    batch = (jnp.full_like(batch[0], 1e-30), batch[1])
    patch = params.nodes["patch_embed"]
    patch = patch._replace(
        weights=jax.tree.map(jnp.ones_like, patch.weights),
        biases=jax.tree.map(jnp.zeros_like, patch.biases),
    )
    params = params._replace(nodes={**params.nodes, "patch_embed": patch})
    logger = ViTLogger(structure, tmp_path, batch, key)
    logger.record(params, 0)
    measured = _rows(logger)[0]["nodes"]["patch_embed"]["latent_rms"]
    assert measured == pytest.approx(16e-30, rel=1e-5, abs=0)
