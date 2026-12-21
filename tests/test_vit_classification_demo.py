"""PC-ViT classification demo: loaders, eval, and a CPU smoke of the full pipeline."""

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
from fabricpc.graph_initialization import initialize_params
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train_backprop import compute_forward_pass

_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo():
    from examples import vit_classification_demo

    return vit_classification_demo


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


def test_local_alm_demo_writes_solver_configuration(demo, tmp_path):
    solver = "local_alm"
    result = demo.main(
        [
            "--mode",
            "pc",
            "--solver",
            solver,
            "--disable_mupc",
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
            "2",
            "--eta_infer",
            ".01",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert result == 0
    import pickle

    with (tmp_path / "checkpoints" / f"ckpt_pc_{solver}_mnist_seed0.pkl").open(
        "rb"
    ) as f:
        config = pickle.load(f)["config"]
    assert config["solver"] == solver
    assert config["inference_config"]["dual_rate"] == 0.5
    assert config["inference_config"]["learning_average"] == 0.5
    assert config["inference_config"]["normalization"] == "rms"
    assert config["use_mupc"] is False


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


def test_evaluate_pcn_classification_clamps_x_not_y(demo):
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
    state = compute_forward_pass(
        params,
        structure,
        {k: jnp.array(v) for k, v in batch.items()},
        jax.random.PRNGKey(0),
    )
    for task_name in dropout_tasks:
        node = structure.task_map[task_name]
        np.testing.assert_allclose(
            np.asarray(state.nodes[node].z_latent),
            np.asarray(batch[task_name]),
            atol=1e-6,
        )


def test_quick_synthetic_pc_and_backprop_write_outputs(demo, tmp_path):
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
        assert payload["dataset"] == "mnist"
        assert payload["n_params"] > 0
        assert "test_accuracy" in payload
        assert 0.0 <= payload["test_accuracy"] <= 1.0
        assert "config" in payload
        assert payload["config"]["eta_infer"] == pytest.approx(1e-3)
        history = json.loads(history_path.read_text())
        assert history["epochs"] == [1]
        assert "test_accuracy" not in history
        assert history["validation_accuracy"] == [payload["validation"]["accuracy"]]
        assert payload["best_epoch"] == history["best_epoch"] == 1
        assert payload["test"]["count"] == 4
        assert payload["full_test"]
        if mode == "pc":
            assert payload["final_train_energy"] is not None
            assert history["train_energy"]
        else:
            assert payload["final_train_loss"] is not None
            assert history["train_loss"]


def test_analyze_vit_results_from_demo_outputs(demo, tmp_path):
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


def _alm_demo_args(tmp_path):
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


def test_demo_saves_each_epoch_before_training_finishes(demo, tmp_path):
    import pickle

    assert (
        demo.main(
            [
                *_alm_demo_args(tmp_path),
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


def test_demo_saves_replay_batch_and_last_finite_optimizer_on_failure(demo, tmp_path):
    import pickle

    with pytest.raises(FloatingPointError):
        demo.main(
            [
                *_alm_demo_args(tmp_path),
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


def test_split_is_stratified_disjoint_and_reproducible(demo):
    labels = np.eye(3)[np.repeat(np.arange(3), [10, 20, 30])]
    fit, val = demo.split_indices(labels, 0.2, 17)
    np.testing.assert_array_equal(labels[val].sum(0), [2, 4, 6])
    np.testing.assert_array_equal(np.sort(np.r_[fit, val]), np.arange(60))
    for expected, actual in zip((fit, val), demo.split_indices(labels, 0.2, 17)):
        np.testing.assert_array_equal(expected, actual)
    assert not np.array_equal(val, demo.split_indices(labels, 0.2, 18)[1])


def test_evaluation_keeps_tail_and_excludes_labels(demo):
    x = np.array([[100, -100], [100, -100], [-100, 100]])[:, None, None, :]
    y = np.eye(2)[[0, 0, 0]]
    loader = demo.ImageClassificationLoader(x, y, 2, shuffle=False, drop_last=False)

    def predict(params, inputs):
        assert set(inputs) == {"x"}
        return inputs["x"][:, 0, 0]

    metrics = demo.evaluate_logits(predict, None, loader)
    assert metrics["count"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["ce"] == pytest.approx(200 / 3)
    assert metrics["below_clip_fraction"] == pytest.approx(1 / 3)
    assert metrics["ece15"] == pytest.approx(1 / 3)
    with pytest.raises(FloatingPointError):
        demo.classification_metrics(np.full_like(y, np.nan), y)
