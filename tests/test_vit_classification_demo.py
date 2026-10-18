"""ViT loaders, feedforward evaluation, and artifacts with training stubbed."""

import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.inference import InferenceSGDNormClip
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training import EpochContext, IterContext, TrainResult, build_clamps

_REPO = Path(__file__).resolve().parents[1]
_DEMO_PATH = _REPO / "examples" / "vit_classification_demo.py"


def _load_demo():
    spec = importlib.util.spec_from_file_location("vit_classification_demo", _DEMO_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo():
    return _load_demo()


@pytest.fixture
def stub_training(demo, monkeypatch):
    """Exercise real callbacks/output code without running optimizer updates."""
    calls = []

    def fake_train(params, structure, loader, optimizer, config, rng_key, **kwargs):
        calls.append((structure, kwargs["algorithm"]))
        assert config == {"num_epochs": 1}
        batch = demo.convert_batch(next(iter(loader)))
        clamps = build_clamps(batch, structure, clamp_target=True)
        state = initialize_graph_state(
            structure, batch["x"].shape[0], rng_key, clamps=clamps, params=params
        )
        opt_state = optimizer.init(params)  # No optimizer.update or weight changes.
        metrics = {"energy": 1.0, "target_energy": 1.0}
        ctx = EpochContext(
            epoch_idx=0,
            step=0,
            params=params,
            opt_state=opt_state,
            structure=structure,
            config=config,
            rng_key=rng_key,
            metrics=metrics,
            algorithm=kwargs["algorithm"],
            epoch_key=jax.random.fold_in(rng_key, 0),
        )
        if kwargs["iter_callback"] is not None:
            kwargs["iter_callback"](
                IterContext(
                    **ctx._asdict(),
                    batch_idx=0,
                    state=state,
                    batch_key=rng_key,
                    batch=batch,
                )
            )
        epoch_result = kwargs["epoch_callback"](ctx)
        return TrainResult(params, opt_state, 0, [[metrics]], [epoch_result])

    monkeypatch.setattr(demo, "train", fake_train)
    return calls


def test_image_classification_loader_shapes_and_dtype(demo):
    rng = np.random.default_rng(0)
    images = rng.random((10, 8, 8, 1), dtype=np.float32)
    labels = np.eye(10, dtype=np.float32)[rng.integers(0, 10, size=10)]
    loader = demo.ImageClassificationLoader(
        images, labels, batch_size=4, shuffle=False, seed=0, drop_last=True
    )
    assert len(loader) == 2  # 8 samples kept, last 2 dropped
    batch_images, batch_labels = next(iter(loader))
    assert batch_images.shape == (4, 8, 8, 1)
    assert batch_labels.shape == (4, 10)
    assert batch_images.dtype == np.float32
    assert batch_labels.dtype == np.float32


def test_image_classification_loader_shuffle_is_seeded(demo):
    images = np.arange(20, dtype=np.float32).reshape(20, 1, 1, 1)
    labels = np.eye(10, dtype=np.float32)[np.arange(20) % 10]
    a = demo.ImageClassificationLoader(
        images, labels, batch_size=5, shuffle=True, seed=3
    )
    b = demo.ImageClassificationLoader(
        images, labels, batch_size=5, shuffle=True, seed=3
    )
    first_a, _ = next(iter(a))
    first_b, _ = next(iter(b))
    np.testing.assert_array_equal(first_a, first_b)
    c = demo.ImageClassificationLoader(
        images, labels, batch_size=5, shuffle=True, seed=99
    )
    first_c, _ = next(iter(c))
    assert not np.array_equal(first_a, first_c)


def test_synthetic_dataset_matches_spec(demo):
    x_train, y_train, x_test, y_test = demo.make_synthetic_dataset(
        "mnist", n_train=8, n_test=4, seed=0
    )
    assert x_train.shape == (8, 28, 28, 1)
    assert y_train.shape == (8, 10)
    assert x_test.shape == (4, 28, 28, 1)
    assert x_train.dtype == np.float32
    assert y_train.dtype == np.float32
    x_c, y_c, _, _ = demo.make_synthetic_dataset("cifar10", n_train=5, n_test=2, seed=1)
    assert x_c.shape == (5, 32, 32, 3)
    assert y_c.shape == (5, 10)


def test_dataset_specs_patch_divides_image(demo):
    for name, spec in demo.DATASET_SPECS.items():
        h, w, _ = spec["image_shape"]
        p = spec["patch_size"]
        assert h % p == 0, name
        assert w % p == 0, name


def _tiny_structure(demo, dropout_rate=0.0):
    return create_vit_classifier(
        image_shape=(8, 8, 1),
        patch_size=4,
        num_classes=10,
        depth=1,
        embed_dim=16,
        num_heads=2,
        mlp_dim=32,
        inference=InferenceSGDNormClip(eta_infer=1e-3, infer_steps=3, max_norm=5.0),
        dropout_rate=dropout_rate,
    )


def test_evaluate_pcn_classification_clamps_x_not_y(demo, monkeypatch):
    import fabricpc.training.trainer as trainer

    def no_settling(*args, **kwargs):
        pytest.fail("classification evaluation must not settle free CE targets")

    monkeypatch.setattr(trainer, "run_inference", no_settling)
    structure = _tiny_structure(demo, dropout_rate=0.0)
    params = initialize_params(structure, jax.random.PRNGKey(0))
    images = np.zeros((4, 8, 8, 1), dtype=np.float32)
    labels = np.eye(10, dtype=np.float32)[:4]
    loader = demo.ImageClassificationLoader(
        images, labels, batch_size=4, shuffle=False, drop_last=True
    )
    metrics = demo.evaluate_pcn_classification(
        params, structure, loader, jax.random.PRNGKey(1)
    )
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert np.isfinite(metrics["energy"])
    assert np.isfinite(metrics["target_energy"])
    state = initialize_graph_state(
        structure,
        4,
        jax.random.PRNGKey(1),
        clamps={"image_input": jnp.asarray(images)},
        params=params,
    )
    head = state.nodes["classifier_head"].z_mu
    expected_accuracy = jnp.mean(jnp.argmax(head, -1) == jnp.argmax(labels, -1))
    assert metrics["accuracy"] == pytest.approx(float(expected_accuracy))
    energy = structure.nodes["classifier_head"].node_info.energy
    expected_loss = type(energy).energy(jnp.asarray(labels), head, energy.config)
    assert metrics["target_energy"] == pytest.approx(float(jnp.mean(expected_loss)))


def test_dropout_aware_loader_skips_when_rate_zero(demo):
    structure = _tiny_structure(demo, dropout_rate=0.0)
    assert not any(key.startswith("dropout_") for key in structure.task_map)
    images = np.zeros((4, 8, 8, 1), dtype=np.float32)
    labels = np.eye(10, dtype=np.float32)[:4]
    inner = demo.ImageClassificationLoader(
        images, labels, batch_size=4, shuffle=False, drop_last=True
    )
    wrapped = demo.DropoutAwareLoader(inner, structure, seed=0, training=True)
    assert wrapped._inject_masks is False
    batch = next(iter(wrapped))
    assert isinstance(batch, tuple)
    batch_images, batch_labels = batch
    assert batch_images.shape == (4, 8, 8, 1)
    assert batch_labels.shape == (4, 10)


def test_dropout_loader_honors_task_rate_with_zero_global_rate(demo):
    structure = _tiny_structure(demo, dropout_rate=0.1)
    rates = {task: 0.5 for task in structure.task_map if task.startswith("dropout_")}
    structure = structure._replace(
        config={**structure.config, "dropout_rate": 0.0, "dropout_rates": rates}
    )
    data = [
        (np.zeros((2, 8, 8, 1), dtype=np.float32), np.eye(10, dtype=np.float32)[:2])
    ]
    wrapped = demo.DropoutAwareLoader(data, structure, seed=0, training=True)
    assert wrapped._inject_masks
    batch = next(iter(wrapped))
    for task in rates:
        assert jnp.any(batch[task] == 0)
        assert jnp.any(batch[task] == 2)


def test_dropout_aware_loader_injects_task_named_masks(demo):
    structure = _tiny_structure(demo, dropout_rate=0.1)
    dropout_tasks = [key for key in structure.task_map if key.startswith("dropout_")]
    assert dropout_tasks, "dropout_rate>0 must register dropout_* tasks"
    images = np.zeros((4, 8, 8, 1), dtype=np.float32)
    labels = np.eye(10, dtype=np.float32)[:4]
    inner = demo.ImageClassificationLoader(
        images, labels, batch_size=4, shuffle=False, drop_last=True
    )
    train_wrapped = demo.DropoutAwareLoader(inner, structure, seed=0, training=True)
    assert train_wrapped._inject_masks is True
    train_batch = next(iter(train_wrapped))
    assert isinstance(train_batch, dict)
    assert "x" in train_batch and "y" in train_batch
    for task_name in dropout_tasks:
        assert task_name in train_batch
        mask = np.asarray(train_batch[task_name])
        assert mask.dtype == np.float32 or str(mask.dtype) == "float32"
        # Inverted dropout: 0 or 1/keep_prob, not a constant field of ones.
        assert not np.allclose(mask, 1.0)
        assert np.min(mask) == pytest.approx(0.0) or np.max(mask) > 1.0

    eval_wrapped = demo.DropoutAwareLoader(inner, structure, seed=0, training=False)
    eval_batch = next(iter(eval_wrapped))
    for task_name in dropout_tasks:
        np.testing.assert_allclose(np.asarray(eval_batch[task_name]), 1.0)


def test_max_batch_loader_caps_length(demo):
    images = np.zeros((12, 8, 8, 1), dtype=np.float32)
    labels = np.eye(10, dtype=np.float32)[np.arange(12) % 10]
    inner = demo.ImageClassificationLoader(
        images, labels, batch_size=4, shuffle=False, drop_last=True
    )
    wrapped = demo.MaxBatchLoader(inner, max_batches=2)
    batches = list(wrapped)
    assert len(batches) == 2
    assert len(wrapped) == 2


def test_backprop_forward_clamps_dropout_masks(demo):
    structure = _tiny_structure(demo, dropout_rate=0.1)
    params = initialize_params(structure, jax.random.PRNGKey(0))
    images = np.zeros((2, 8, 8, 1), dtype=np.float32)
    labels = np.eye(10, dtype=np.float32)[:2]
    inner = demo.ImageClassificationLoader(
        images, labels, batch_size=2, shuffle=False, drop_last=True
    )
    wrapped = demo.DropoutAwareLoader(inner, structure, seed=0, training=True)
    batch = next(iter(wrapped))
    assert isinstance(batch, dict)
    dropout_tasks = [k for k in structure.task_map if k.startswith("dropout_")]
    assert dropout_tasks
    state = initialize_graph_state(
        structure,
        2,
        jax.random.PRNGKey(0),
        clamps=build_clamps(batch, structure, clamp_target=True),
        params=params,
    )
    for task_name in dropout_tasks:
        node = structure.task_map[task_name]
        np.testing.assert_allclose(
            np.asarray(state.nodes[node].z_latent),
            np.asarray(batch[task_name]),
            atol=1e-6,
        )


def test_quick_synthetic_pc_and_backprop_write_outputs(demo, tmp_path, stub_training):
    out = tmp_path / "runs"
    shared = [
        "--quick",
        "--synthetic",
        "--dataset",
        "mnist",
        "--depth",
        "1",
        "--embed_dim",
        "16",
        "--num_heads",
        "2",
        "--mlp_dim",
        "32",
        "--batch_size",
        "4",
        "--infer_steps",
        "3",
        "--dropout_rate",
        "0.0",
        "--epochs",
        "1",
        "--seed",
        "0",
        "--output-dir",
        str(out),
    ]
    assert demo.main(["--mode", "pc", *shared]) == 0
    assert demo.main(["--mode", "backprop", *shared]) == 0
    assert [algorithm for _, algorithm in stub_training] == ["pc", "backprop"]

    for mode in ("pc", "backprop"):
        tag = f"{mode}_mnist_seed0"
        metrics_path = out / "metrics" / f"metrics_{tag}.json"
        ckpt_path = out / "checkpoints" / f"ckpt_{tag}.pkl"
        history_path = out / "plots" / f"history_{tag}.json"
        curves_path = out / "plots" / f"curves_{tag}.png"
        assert metrics_path.is_file(), metrics_path
        assert ckpt_path.is_file(), ckpt_path
        assert history_path.is_file(), history_path
        assert curves_path.is_file(), curves_path
        payload = json.loads(metrics_path.read_text())
        assert payload["mode"] == mode
        assert payload["diagnostics_dir"] is None
        assert payload["dataset"] == "mnist"
        assert payload["n_params"] > 0
        assert "test_accuracy" in payload
        assert 0.0 <= payload["test_accuracy"] <= 1.0
        assert "config" in payload
        assert payload["config"]["eta_infer"] == pytest.approx(1e-3)
        history = json.loads(history_path.read_text())
        assert history["epochs"] == [1]
        assert len(history["test_accuracy"]) == 1
        if mode == "pc":
            assert payload["final_train_energy"] is not None
            assert history["train_energy"]
        else:
            assert payload["final_train_loss"] is not None
            assert history["train_loss"]


def test_analyze_vit_results_from_demo_outputs(demo, tmp_path, stub_training):
    out = tmp_path / "runs"
    argv = [
        "--quick",
        "--synthetic",
        "--mode",
        "pc",
        "--dataset",
        "cifar10",
        "--depth",
        "1",
        "--embed_dim",
        "16",
        "--num_heads",
        "2",
        "--mlp_dim",
        "32",
        "--batch_size",
        "4",
        "--infer_steps",
        "3",
        "--dropout_rate",
        "0.0",
        "--epochs",
        "1",
        "--seed",
        "0",
        "--output-dir",
        str(out),
    ]
    assert demo.main(argv) == 0

    spec = importlib.util.spec_from_file_location(
        "analyze_vit_results",
        _REPO / "diagnostics" / "analyze_vit_results.py",
    )
    analyze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyze)
    assert analyze.main(["--runs-dir", str(out)]) == 0
    assert (out / "plots" / "pc_vs_backprop_comparison.png").is_file()
    assert (out / "plots" / "comparison_table.txt").is_file()
    # Different seeds aggregate, but different solvers/evaluation procedures do not.
    run = json.loads((out / "metrics" / "metrics_pc_cifar10_seed0.json").read_text())
    other_seed = {**run, "seed": 1, "config": {**run["config"], "seed": 1}}
    epc = {**run, "config": {**run["config"], "solver": "epc"}}
    grouped = analyze.group_runs([run, other_seed, epc])
    assert sorted(len(group) for group in grouped.values()) == [1, 2]


def test_epc_option_wires_solver_and_checkpoint_metadata(demo, tmp_path, stub_training):
    import pickle
    from fabricpc.core.inference_epc import EPCInference

    assert (
        demo.main(
            [
                "--mode",
                "pc",
                "--solver",
                "epc",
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
                "--disable_mupc",
                "--eta_infer",
                "0.0001",
                "--infer_steps",
                "1",
                "--verbose",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    structure, algorithm = stub_training[0]
    assert algorithm == "pc"
    solver = structure.config["inference"]
    assert isinstance(solver, EPCInference)
    assert solver.config["eta_infer"] == pytest.approx(1e-4)
    assert solver.config["infer_steps"] == 1
    checkpoint = tmp_path / "checkpoints" / "ckpt_pc_epc_mnist_seed0.pkl"
    with checkpoint.open("rb") as handle:
        config = pickle.load(handle)["config"]
    assert config["solver"] == "epc"
    assert config["evaluation"] == "feedforward"
    assert config["seed"] == 0
    assert config["max_norm"] is None


def test_backprop_rejects_unused_epc_option(demo):
    with pytest.raises(SystemExit):
        demo.parse_args(["--mode", "backprop", "--solver", "epc"])


def test_diagnostics_write_fixed_probe_without_changing_initialization(
    demo, tmp_path, stub_training
):
    import pickle

    shared = [
        "--mode",
        "pc",
        "--solver",
        "epc",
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
        "--disable_mupc",
        "--infer_steps",
        "1",
    ]
    for enabled in (False, True):
        output = tmp_path / str(enabled)
        flags = (
            ["--diagnostics", "--diagnostic-every", "5", "--diagnostic-batch-size", "3"]
            if enabled
            else []
        )
        assert demo.main([*shared, *flags, "--output-dir", str(output)]) == 0

    relative = "checkpoints/ckpt_pc_epc_mnist_seed0.pkl"
    with (tmp_path / "False" / relative).open("rb") as handle:
        without = pickle.load(handle)["params"]
    with (tmp_path / "True" / relative).open("rb") as handle:
        with_logger = pickle.load(handle)["params"]
    for actual, original in zip(jax.tree.leaves(with_logger), jax.tree.leaves(without)):
        np.testing.assert_array_equal(actual, original)
    assert not (tmp_path / "False" / "diagnostics").exists()
    metrics = json.loads(
        (tmp_path / "True" / "metrics/metrics_pc_epc_mnist_seed0.json").read_text()
    )
    diagnostic_path = Path(metrics["diagnostics_dir"])
    metadata = json.loads((diagnostic_path / "metadata.json").read_text())
    assert metadata["probe_samples"] == 3
    assert metadata["solver"] == "EPCInference"
    rows = [
        json.loads(line)
        for line in (diagnostic_path / "trace.jsonl").read_text().splitlines()
    ]
    assert {row["epoch"] for row in rows} == {0, 1}  # Last epoch is always recorded.
    assert rows[-1]["test_metrics"]["accuracy"] == metrics["test_accuracy"]


@pytest.mark.parametrize(
    "flags",
    [
        ["--mode", "backprop", "--diagnostics"],
        ["--diagnostic-every", "0"],
        ["--diagnostic-batch-size", "0"],
    ],
)
def test_invalid_diagnostic_options_fail_before_training(demo, flags):
    with pytest.raises(SystemExit):
        demo.parse_args(flags)
