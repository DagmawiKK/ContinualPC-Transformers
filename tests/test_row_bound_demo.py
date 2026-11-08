"""CIFAR demo entry point, checkpoint configuration and conditioned replay."""

import json
import math
import os
import pickle
from pathlib import Path
import runpy
import subprocess
import sys

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def arguments(output):
    return [
        "--mode",
        "pc",
        "--dataset",
        "cifar10",
        "--solver",
        "row_bound",
        "--disable_mupc",
        "--synthetic",
        "--epochs",
        "1",
        "--batch_size",
        "2",
        "--depth",
        "1",
        "--embed_dim",
        "8",
        "--num_heads",
        "2",
        "--mlp_dim",
        "16",
        "--patch_size",
        "16",
        "--dropout_rate",
        "0",
        "--weight_decay",
        "0",
        "--output_precision",
        ".1",
        "--eta_infer",
        ".1",
        "--infer_steps",
        "3",
        "--max-train-batches",
        "1",
        "--max-test-batches",
        "1",
        "--output-dir",
        str(output),
    ]


def test_cifar_row_bound_demo_saves_epoch_and_exact_solver_settings(tmp_path):
    demo = runpy.run_path(str(ROOT / "examples/vit_classification_demo.py"))
    assert demo["main"](arguments(tmp_path)) == 0
    checkpoints = tmp_path / "checkpoints"
    with (checkpoints / "ckpt_pc_row_bound_cifar10_seed0_epoch001.pkl").open("rb") as f:
        saved = pickle.load(f)
    cfg = saved["config"]
    assert cfg["solver"] == "row_bound"
    assert cfg["image_shape"] == [32, 32, 3]
    assert cfg["use_mupc"] is False
    assert cfg["inference_config"]["metric"] == "row"
    assert cfg["inference_config"]["degree_scaling"] is True
    assert cfg["inference_config"]["momentum"] == 0
    assert cfg["inference_config"]["metric_gain"] == pytest.approx(math.sqrt(8))
    assert cfg["inference_config"]["learning_average"] == 0.5
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(saved["params"]))
    assert (checkpoints / "ckpt_pc_row_bound_cifar10_seed0_last.pkl").exists()


def test_cifar_row_bound_failure_snapshot_replays_with_its_conditioner(tmp_path):
    demo = runpy.run_path(str(ROOT / "examples/vit_classification_demo.py"))
    with pytest.raises(FloatingPointError):
        demo["main"]([*arguments(tmp_path), "--max_abs_batch_energy", "1e-12"])
    snapshot = tmp_path / "checkpoints/failure_pc_row_bound_cifar10_seed0.pkl"
    with snapshot.open("rb") as f:
        saved = pickle.load(f)
    assert saved["state"] == "before_rejected_batch"
    assert all(
        np.isfinite(a).all()
        for a in jax.tree.leaves((saved["params"], saved["optimizer_state"]))
    )
    replay = subprocess.run(
        [
            sys.executable,
            "scripts/replay_alm_failure.py",
            str(snapshot),
            "--compare-bp",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=True,
    )
    reports = [json.loads(line) for line in replay.stdout.splitlines()]
    assert reports[0]["solver"] == "row_bound"
    assert reports[-1]["candidate_params_finite"]
    assert reports[-1]["candidate_optimizer_finite"]
    assert reports[-1]["bp_diagnostic"]["reference_finite"]


def test_row_bound_rejects_unsupported_precision_before_loading_data(tmp_path):
    demo = runpy.run_path(str(ROOT / "examples/vit_classification_demo.py"))
    with pytest.raises(ValueError, match="gaussian_precision 1"):
        demo["main"]([*arguments(tmp_path), "--gaussian_precision", "2"])
