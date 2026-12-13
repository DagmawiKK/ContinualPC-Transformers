"""Compare credit propagation in standard PC and PC-ALM on a FabricPC ViT.

Run from the repository root with `python -m diagnostics.vit_credit_trace --help`.
Use --profile report-best for the report's MNIST training recipe, or set
--profile matched with --epochs for the equal-budget training comparison.
The gradient sent to Optax is compared with feedforward BP on the same batch.
Paired-label traces use a subset of the batch and leave the optimizer alone.
Each epoch records validation and test metrics on the same weights.
Omit both --profile and --epochs for a frozen-weight probe on held-out images.
"""

import argparse
import csv
import hashlib
import json
import math
import pickle
import time
from pathlib import Path

from examples.vit_classification_demo import (
    DATASET_SPECS,
    ImageClassificationLoader,
    _load_mnist_npz,
    _one_hot,
    load_dataset,
    plt,
    save_checkpoint_atomic,
)
import jax
import jax.numpy as jnp
import numpy as np
import optax
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD, InferenceSGDNormClip
from fabricpc.core.inference_alm import (
    InferenceLocalALM,
    _dual_step,
    _initialize_auxiliary,
    _latent_gradients,
    _primal_step,
)
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train import _train_step_with_gradients, get_graph_param_gradient
from fabricpc.training.train_backprop import compute_forward_pass, eval_step_backprop


def rms(value):
    # Scale before squaring to retain very small messages and expose divergence.
    peak = jnp.max(jnp.abs(value))
    scale = jnp.where(jnp.isfinite(peak) & (peak > 0), peak, 1.0)
    return scale * jnp.sqrt(jnp.mean(jnp.square(value / scale)))


def pair_difference(value):
    actual, control = jnp.split(value, 2, axis=0)
    return actual - control


def trace_credit(params, state, clamps, structure):
    """Trace a concatenated [images, same images] batch with distinct label clamps.

    ViT factors act independently per example. Concatenating the two replays
    preserves their updates and allows the observer to subtract tensors before
    taking norms. Source and output clamps are excluded from the hidden trace.
    """
    solver = structure.config["inference"]
    solver_cls = type(solver)
    config = solver.config
    use_alm = solver_cls is InferenceLocalALM
    if solver_cls not in (InferenceSGD, InferenceSGDNormClip, InferenceLocalALM):
        raise ValueError("The trace supports SGD PC, clipped SGD PC, and PC-ALM")
    names = tuple(name for name in structure.node_order if name not in clamps)
    if use_alm:
        names, scales, duals = _initialize_auxiliary(state, clamps, structure, config)
    else:
        scales, duals = {}, {}
    names = tuple(name for name in structure.node_order if name in names)
    head = structure.task_map["y"]

    def step(carry, index):
        state, duals = carry
        incoming = {
            name: jnp.zeros_like(state.nodes[name].latent_grad) for name in names
        }

        def observe_message(parent, gradient):
            if parent in incoming:
                incoming[parent] = incoming[parent] + gradient

        if use_alm:
            projected = _latent_gradients(
                params,
                state,
                clamps,
                structure,
                duals,
                scales,
                config["penalty"],
                observe_message=observe_message,
            )
            updated = _primal_step(projected, names, scales, config)
        else:
            projected = solver_cls.forward_value_and_grad(
                params,
                solver_cls.zero_grads(params, state, clamps, structure),
                clamps,
                structure,
                observe_message=observe_message,
            )
            updated = solver_cls.update_latents(
                params, projected, clamps, structure, config
            )

        metrics = []
        for name in names:
            node = projected.nodes[name]
            after = updated.nodes[name].z_latent
            actual_error, control_error = jnp.split(node.error, 2, axis=0)
            dual_force = (
                rms(pair_difference(duals[name] / scales[name])) if use_alm else 0.0
            )
            metrics.append(
                jnp.stack(
                    (
                        0.5 * rms(actual_error) ** 2,
                        0.5 * rms(control_error) ** 2,
                        rms(pair_difference(incoming[name])),
                        rms(pair_difference(node.latent_grad)),
                        rms(pair_difference(after - node.z_latent)),
                        dual_force,
                        jnp.all(jnp.isfinite(after)),
                    )
                )
            )
        if use_alm:
            duals = jax.lax.cond(
                index < config["infer_steps"] - 1,
                lambda: _dual_step(
                    params,
                    updated,
                    structure,
                    names,
                    scales,
                    duals,
                    config["dual_rate"],
                ),
                lambda: duals,
            )
        actual_ce, control_ce = jnp.split(projected.nodes[head].energy, 2)
        return (updated, duals), (
            jnp.stack(metrics),
            jnp.mean(actual_ce),
            jnp.mean(control_ce),
        )

    (final, duals), series = jax.lax.scan(
        step, (state, duals), jnp.arange(config["infer_steps"])
    )
    return final, duals, series


LAYER_METRICS = (
    "prediction_error_energy",
    "control_prediction_error_energy",
    "incoming_label_rms",
    "net_gradient_label_rms",
    "displacement_label_rms",
    "dual_force_label_rms",
    "finite_primal_state",
)
METHOD_NAMES = {
    "standard_pc": "Standard PC",
    "pc_alm": "PC-ALM",
}
GRADIENT_METRICS = ("norm", "bp_norm", "norm_over_bp", "cosine", "relative_error")
TRACE_COLUMNS = (
    "steps_taken",
    "factor",
    *LAYER_METRICS,
    "weighted_head_ce",
    "weighted_control_head_ce",
)


def compare_gradients(gradient, reference):
    """Use float64 on the host to preserve tiny finite PC gradients."""

    def flatten(tree):
        return np.concatenate(
            [
                np.asarray(leaf, dtype=np.float64).ravel()
                for leaf in jax.tree.leaves(tree)
            ]
        )

    actual, expected = flatten(gradient), flatten(reference)
    if not (np.all(np.isfinite(actual)) and np.all(np.isfinite(expected))):
        return dict.fromkeys(GRADIENT_METRICS)
    norm, bp_norm = np.linalg.norm(actual), np.linalg.norm(expected)
    return {
        "norm": float(norm),
        "bp_norm": float(bp_norm),
        "norm_over_bp": float(norm / bp_norm) if bp_norm else None,
        "cosine": (
            float(np.clip((actual / norm) @ (expected / bp_norm), -1, 1))
            if norm and bp_norm
            else None
        ),
        "relative_error": (
            float(np.linalg.norm(actual - expected) / bp_norm) if bp_norm else None
        ),
    }


def write_plot(path, layers, results, gradients):
    incoming_col = LAYER_METRICS.index("incoming_label_rms")
    energy_col = LAYER_METRICS.index("prediction_error_energy")
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    layout = fig.add_gridspec(2, 6)
    top = [fig.add_subplot(layout[0, start : start + 3]) for start in (0, 3)]
    bottom = [fig.add_subplot(layout[1, start : start + 2]) for start in (0, 2, 4)]
    panels = [series[:, :, incoming_col].T for series in results.values()]
    peak = max((panel[np.isfinite(panel)].max(initial=0) for panel in panels))
    log_peak = np.log10(peak) if peak else 0
    for ax, (method, _), panel in zip(top, results.items(), panels):
        # Mask zeros and nonfinite entries. The common scale shows 10 decades.
        masked = np.ma.masked_where(~np.isfinite(panel) | (panel <= 0), panel)
        image = ax.imshow(
            np.ma.log10(masked),
            origin="upper",
            aspect="auto",
            vmin=log_peak - 10,
            vmax=log_peak,
            interpolation="nearest",
        )
        ax.set_facecolor("#e9e9e9")
        ax.set_title(METHOD_NAMES[method])
        ax.set_xlabel("Primal steps already taken")
        ax.set_yticks(range(len(layers)), layers if ax is top[0] else [])
    fig.colorbar(image, ax=top, label="log₁₀ incoming label-dependent gradient RMS")

    patch = layers.index("patch_embed")
    for method, series in results.items():
        label = METHOD_NAMES[method]
        incoming = series[:, patch, incoming_col]
        energy = series[:, patch, energy_col]
        bottom[0].plot(np.where(incoming > 0, incoming, np.nan), label=label)
        bottom[1].plot(np.where(energy > 0, energy, np.nan), label=label)
        error = [gradients[method][layer]["true"]["relative_error"] for layer in layers]
        bottom[2].plot(range(len(layers)), error, marker=".", label=label)
    for ax, title in zip(
        bottom,
        (
            "Patch embedding · incoming credit",
            "Patch embedding · prediction error energy",
            "Final learning gradient · relative error vs BP",
        ),
    ):
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in bottom[:2]:
        if any(np.any(np.isfinite(line.get_ydata())) for line in ax.lines):
            ax.set_yscale("log")
        ax.set_xlabel("Primal steps already taken")
    bottom[2].axhline(1, color="#777", linestyle="--", linewidth=1)
    bottom[2].set_xticks(range(len(layers)), layers, rotation=65, ha="right")
    bottom[0].legend(loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_credit_probe(structure):
    x, y = structure.task_map["x"], structure.task_map["y"]

    @jax.jit
    def probe(params, images, labels, key):
        clamps = {
            x: jnp.concatenate((images, images)),
            y: jnp.concatenate((labels, jnp.roll(labels, 1, axis=-1))),
        }
        initial = initialize_graph_state(
            structure, 2 * images.shape[0], key, clamps=clamps, params=params
        )
        return trace_credit(params, initial, clamps, structure)[2]

    return probe


def write_trace(writer, prefix, layers, series, ce, control_ce):
    writer.writerows(
        (*prefix, step, name, *values, ce[step], control_ce[step])
        for step, factors in enumerate(series)
        for name, values in zip(layers, factors)
    )


def make_bp_reference(structure, *, average_batch=False):
    head = structure.task_map["y"]
    weighted_energy = structure.nodes[head].node_info.energy

    def loss(params, batch, key):
        state = compute_forward_pass(params, structure, batch, key)
        energies = weighted_energy.energy(
            batch["y"], state.nodes[head].z_mu, weighted_energy.config
        )
        return energies.mean() if average_batch else energies.sum()

    # Use the same batch reduction as the optimizer's local gradient.
    return jax.jit(jax.grad(loss))


def write_training_plot(path, histories, probes, structures):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    axes[0, 1].sharey(axes[0, 0])
    axes[1, 1].sharey(axes[1, 0])
    for method, history in histories.items():
        updates, val_accuracy, test_accuracy, val_ce, test_ce = zip(*history)
        config = structures[method].config
        steps = config["inference"].config["infer_steps"]
        label = f"{METHOD_NAMES[method]} ({steps} steps, weight {config['output_precision']:g})"
        axes[0, 0].plot(updates, np.asarray(val_accuracy) * 100, "o-", label=label)
        axes[0, 1].plot(updates, np.asarray(test_accuracy) * 100, "o-")
        axes[1, 0].plot(updates, val_ce, "o-")
        axes[1, 1].plot(updates, test_ce, "o-")
        if probes[method]:
            updates, error, incoming = zip(*probes[method])
            axes[2, 0].plot(updates, np.asarray(error, dtype=float), ".-")
            axes[2, 1].plot(updates, incoming, ".-")

    axes[2, 0].axhline(1, color="#777", linestyle="--", linewidth=1)
    axes[2, 0].set_yscale("symlog", linthresh=1)
    axes[2, 1].set_yscale("symlog", linthresh=1e-10)
    for ax, title in zip(
        axes.flat,
        (
            "Validation accuracy (%)",
            "Test accuracy (%)",
            "Validation cross-entropy",
            "Test cross-entropy",
            "Patch gradient relative error vs BP",
            "Peak incoming label-dependent RMS at patch embedding",
        ),
    ):
        ax.set_title(title)
        ax.set_xlabel("Completed optimizer updates")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_credit_data(args):
    if args.profile != "report-best" or args.dataset != "mnist":
        return load_dataset(args.dataset, cache_dir=args.data_dir)

    # The historical MNIST runner computed statistics on the raw uint8 pool.
    cache = Path(args.data_dir or Path.home() / ".cache" / "fabricpc" / "datasets")
    train, train_labels, test, test_labels = _load_mnist_npz(cache)
    mean = float(train.mean()) / 255.0
    std = float(train.std()) / 255.0 + 1e-6
    return (
        (train[..., None].astype(np.float32) / 255.0 - mean) / std,
        _one_hot(train_labels, 10),
        (test[..., None].astype(np.float32) / 255.0 - mean) / std,
        _one_hot(test_labels, 10),
    )


def run_training(
    args, structures, initial_params, state_key, train_data, test_data, metadata
):
    base = structures["standard_pc"]
    use_report_recipe = args.profile == "report-best"
    images, labels = train_data
    test_images, test_labels = test_data
    split_rng = np.random.default_rng(args.data_seed)
    order = split_rng.permutation(len(images))
    if use_report_recipe:
        train_indices = order[: args.train_size]
        validation_indices = order[args.train_size :][: args.validation_size]
    else:
        validation_indices = order[: args.validation_size]
        train_indices = order[args.validation_size :][: args.train_size]
    if (
        len(validation_indices) != args.validation_size
        or len(train_indices) < args.batch_size
    ):
        raise ValueError("Dataset is too small for the validation split and batch size")
    if args.train_size is not None and len(train_indices) != args.train_size:
        raise ValueError("Dataset is too small for the requested training split")

    report_test = use_report_recipe and args.dataset == "mnist"
    if report_test:
        # The report set aside the first 1,024 images in this permutation.
        test_indices = split_rng.permutation(len(test_images))[1024:]
    else:
        test_indices = np.arange(len(test_images))
    eval_batch_size = 64 if use_report_recipe else max(args.batch_size, 128)
    probe_size = min(args.probe_size, args.batch_size)
    metadata.update(
        trace_examples_per_batch=probe_size,
        validation_source="held_out_training_split",
        validation_readout="feedforward",
        test_source="report_fresh_test_subset" if report_test else "official_test_split",
        test_readout="feedforward",
        test_examples=len(test_indices),
        evaluation_batch_size=eval_batch_size,
        gradient_reduction="mean" if use_report_recipe else "sum",
        minibatch_seed=100 + args.seed if use_report_recipe else args.data_seed,
        checkpoint_selection=(
            "validation_accuracy_then_latest"
            if use_report_recipe
            else "validation_accuracy_then_ce"
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez(
        args.output_dir / "split.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
    )
    train_images, train_labels = images[train_indices], labels[train_indices]
    valid_loader = ImageClassificationLoader(
        images[validation_indices],
        labels[validation_indices],
        eval_batch_size,
        shuffle=False,
        drop_last=False,
    )
    test_loader = ImageClassificationLoader(
        test_images[test_indices],
        test_labels[test_indices],
        eval_batch_size,
        shuffle=False,
        drop_last=False,
    )
    x, y = base.task_map["x"], base.task_map["y"]
    layers = tuple(name for name in base.node_order if name not in (x, y))
    optimizer = optax.adamw(args.learning_rate, weight_decay=args.weight_decay)
    patch_index = layers.index("patch_embed")
    incoming_col = LAYER_METRICS.index("incoming_label_rms")
    histories, probes = {}, {}
    completed = {}

    @jax.jit
    def evaluate_batch(params, batch):
        if use_report_recipe:
            state = compute_forward_pass(params, base, batch, state_key)
            predicted = state.nodes[y].z_mu
            ce = CrossEntropyEnergy.energy(batch["y"], predicted).mean()
            correct = jnp.sum(predicted.argmax(axis=-1) == batch["y"].argmax(axis=-1))
            return ce, correct, predicted.shape[0]
        return eval_step_backprop(params, batch, base, state_key)

    def evaluate(params, loader):
        ce_sum = correct_sum = count_sum = 0
        for x_eval, y_eval in loader:
            ce, correct, count = evaluate_batch(
                params, {"x": jnp.asarray(x_eval), "y": jnp.asarray(y_eval)}
            )
            count = int(count)
            ce_sum += float(ce) * count
            correct_sum += int(correct)
            count_sum += count
        return ce_sum / count_sum, correct_sum / count_sum

    def train_method(method, structure, trace_file, gradient_file, metrics_file):
        loader = ImageClassificationLoader(
            train_images, train_labels, args.batch_size, seed=args.data_seed
        )
        batch_count = len(loader)
        shuffle_rng = np.random.default_rng(100 + args.seed)
        bp = make_bp_reference(structure, average_batch=use_report_recipe)
        probe = make_credit_probe(structure)
        trace_writer = csv.writer(trace_file)
        gradient_writer = csv.writer(gradient_file)
        metrics_writer = csv.writer(metrics_file)
        params, opt_state = initial_params, optimizer.init(initial_params)
        updates, best = 0, (-math.inf, -math.inf)
        history, patch_probes = histories[method], probes[method]

        @jax.jit
        def step(params, opt_state, batch, key):
            candidate, new_opt_state, energy, _, gradient = _train_step_with_gradients(
                params,
                opt_state,
                batch,
                structure,
                optimizer,
                key,
                average_batch=use_report_recipe,
            )
            finite = jax.tree.reduce(
                lambda valid, leaf: valid & jnp.all(jnp.isfinite(leaf)),
                (candidate, new_opt_state, gradient),
                initializer=jnp.isfinite(energy),
            )
            return candidate, new_opt_state, energy, gradient, finite

        def record_evaluation(epoch, mean_energy):
            nonlocal best
            checkpoint = {
                "params": jax.device_get(params),
                "dataset": args.dataset,
                "update": updates,
                "epoch": epoch,
                "method": method,
                "config": metadata,
            }
            save_checkpoint_atomic(args.output_dir / f"{method}_last.pkl", checkpoint)
            val_ce, val_accuracy = evaluate(params, valid_loader)
            score = (val_accuracy, updates if use_report_recipe else -val_ce)
            if math.isfinite(val_ce) and score > best:
                best = score
                save_checkpoint_atomic(
                    args.output_dir / f"{method}_best.pkl", checkpoint
                )
            test_ce, test_accuracy = evaluate(params, test_loader)
            status = "ok"
            if not math.isfinite(val_ce):
                status = "nonfinite_validation"
            elif not math.isfinite(test_ce):
                status = "nonfinite_test"
            metrics_writer.writerow(
                (
                    method,
                    epoch,
                    updates,
                    mean_energy,
                    val_accuracy,
                    test_accuracy,
                    val_ce,
                    test_ce,
                    status,
                )
            )
            metrics_file.flush()
            history.append((updates, val_accuracy, test_accuracy, val_ce, test_ce))
            print(
                f"{METHOD_NAMES[method]} | epoch {epoch}/{args.epochs} | "
                f"validation accuracy {val_accuracy:.2%} | "
                f"test accuracy {test_accuracy:.2%} | "
                f"validation CE {val_ce:.4f} | test CE {test_ce:.4f}",
                flush=True,
            )

        record_evaluation(0, None)
        for epoch in range(1, args.epochs + 1):
            energy_sum = 0.0
            batches = loader
            if use_report_recipe:
                indices = shuffle_rng.permutation(len(train_images))
                indices = indices[: batch_count * args.batch_size]
                batches = (
                    (train_images[idx], train_labels[idx])
                    for idx in indices.reshape(batch_count, args.batch_size)
                )
            for batch_index, (x_batch, y_batch) in enumerate(batches, start=1):
                key = (
                    state_key if use_report_recipe else jax.random.fold_in(state_key, updates)
                )
                batch = {"x": jnp.asarray(x_batch), "y": jnp.asarray(y_batch)}
                candidate, new_opt_state, energy, gradient, finite = step(
                    params, opt_state, batch, key
                )
                finite, energy = bool(finite), float(energy)
                observe = (
                    not finite
                    or batch_index == 1
                    or updates % args.log_every == 0
                    or (epoch == args.epochs and batch_index == batch_count)
                )
                if observe:
                    prefix = (method, epoch, batch_index, updates)
                    observed_gradient, reference = jax.device_get(
                        (gradient, bp(params, batch, key))
                    )
                    patch_error = None
                    for factor in (*layers, y):
                        if not jax.tree.leaves(reference.nodes[factor]):
                            continue
                        scores = compare_gradients(
                            observed_gradient.nodes[factor], reference.nodes[factor]
                        )
                        gradient_writer.writerow(
                            (*prefix, factor, *(scores[k] for k in GRADIENT_METRICS))
                        )
                        if factor == "patch_embed":
                            patch_error = scores["relative_error"]
                    gradient_file.flush()
                    series, ce, control_ce = map(
                        np.asarray,
                        probe(
                            params, batch["x"][:probe_size], batch["y"][:probe_size], key
                        ),
                    )
                    write_trace(trace_writer, prefix, layers, series, ce, control_ce)
                    trace_file.flush()
                    patch_peak = float(np.max(series[:, patch_index, incoming_col]))
                    patch_probes.append((updates, patch_error, patch_peak))
                if not finite:
                    save_checkpoint_atomic(
                        args.output_dir / f"{method}_failure.pkl",
                        {
                            "params": jax.device_get(params),
                            "batch": jax.device_get(batch),
                            "state_key": jax.device_get(key),
                            "config": metadata,
                            "dataset": args.dataset,
                            "update": updates,
                            "epoch": epoch,
                            "batch_index": batch_index,
                            "method": method,
                        },
                    )
                    metrics_writer.writerow(
                        (
                            method, epoch, updates, energy,
                            None, None, None, None, "nonfinite_attempt",
                        )
                    )
                    metrics_file.flush()
                    print(
                        f"{METHOD_NAMES[method]} stopped at update {updates + 1}",
                        flush=True,
                    )
                    return False
                params, opt_state = candidate, new_opt_state
                updates += 1
                energy_sum += energy
            record_evaluation(epoch, energy_sum / batch_count)
        return True

    with (
        (args.output_dir / "trace.csv").open("w", newline="") as trace_file,
        (args.output_dir / "gradients.csv").open("w", newline="") as gradient_file,
        (args.output_dir / "training.csv").open("w", newline="") as metrics_file,
    ):
        batch_columns = ("method", "epoch", "batch_index", "updates_completed")
        csv.writer(trace_file).writerow((*batch_columns, *TRACE_COLUMNS))
        csv.writer(gradient_file).writerow(
            (*batch_columns, "factor", *GRADIENT_METRICS)
        )
        csv.writer(metrics_file).writerow(
            (
                "method", "epoch", "updates_completed", "solver_energy",
                "validation_accuracy", "test_accuracy", "validation_ce", "test_ce",
                "status",
            )
        )
        for method, structure in structures.items():
            histories[method], probes[method] = [], []
            completed[method] = train_method(
                method, structure, trace_file, gradient_file, metrics_file
            )
    write_training_plot(args.output_dir / "training.png", histories, probes, structures)
    return 0 if all(completed.values()) else 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_SPECS, required=True)
    parser.add_argument(
        "--profile",
        choices=("report-best", "matched"),
        help="Report recipe for training, or matched settings for both solvers",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--data-dir", help="Dataset cache passed to the ViT data loader"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Trusted local ViT checkpoint pickle"
    )
    parser.add_argument("--steps", type=int, help="Override both inference budgets")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, help="Enable training for both solvers")
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--validation-size", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--log-every", type=int, default=100, help="Probe interval")
    parser.add_argument("--probe-size", type=int, default=8, help="Paired trace size")
    parser.add_argument("--seed", type=int, default=0, help="Model initialization seed")
    parser.add_argument("--data-seed", type=int, help="Data split seed")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--mlp-dim", type=int, default=64)
    parser.add_argument(
        "--patch-size", type=int, help="Default is the dataset patch size"
    )
    parser.add_argument(
        "--output-precision", type=float, help="Override both head weights"
    )
    parser.add_argument("--pc-eta", type=float, default=0.001)
    parser.add_argument("--alm-eta", type=float, default=0.1)
    parser.add_argument("--dual-rate", type=float, default=0.5)
    parser.add_argument("--alm-max-step", type=float, help="Cap ALM steps in RMS units")
    parser.add_argument("--alm-learning-average", type=float, default=0.5)
    args = parser.parse_args()
    if args.profile is None:
        args.profile = "report-best" if args.epochs is not None else "matched"
    report = args.profile == "report-best"
    defaults = {
        "epochs": 4 if report else None,
        "train_size": 8192 if report else None,
        "validation_size": 2048 if report else 1024,
        "batch_size": 32 if report else 8,
        "weight_decay": 0.0 if report else 1e-4,
        "data_seed": 42 if report else 1729,
    }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if (args.steps is not None and args.steps <= 0) or args.batch_size <= 0:
        parser.error("--steps and --batch-size must be positive")
    if args.epochs is not None:
        if min(args.epochs, args.validation_size, args.log_every, args.probe_size) <= 0:
            parser.error(
                "--epochs, --validation-size, --log-every and --probe-size must be positive"
            )
        if args.train_size is not None and args.train_size < args.batch_size:
            parser.error("--train-size must fit at least one full training batch")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be finite and positive")
        if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
            parser.error("--weight-decay must be finite and nonnegative")
    return args


def main():
    args = parse_args()
    report = args.profile == "report-best"
    spec = DATASET_SPECS[args.dataset]
    alm_steps = args.steps if args.steps is not None else 120
    pc_steps = 360 if report and args.steps is None else alm_steps
    solvers = {
        "standard_pc": InferenceSGDNormClip(args.pc_eta, pc_steps, max_norm=5),
        "pc_alm": InferenceLocalALM(
            args.alm_eta,
            alm_steps,
            dual_rate=args.dual_rate,
            max_step=args.alm_max_step,
            learning_average=args.alm_learning_average,
        ),
    }
    output_weights = {"standard_pc": 1.0 if report else 0.1, "pc_alm": 0.1}
    if args.output_precision is not None:
        output_weights = dict.fromkeys(solvers, args.output_precision)
    patch_size = spec["patch_size"] if args.patch_size is None else args.patch_size
    structures = {
        method: create_vit_classifier(
            image_shape=spec["image_shape"],
            patch_size=patch_size,
            num_classes=spec["num_classes"],
            depth=args.depth,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            mlp_dim=args.mlp_dim,
            inference=solver,
            dropout_rate=0,
            output_precision=output_weights[method],
            use_mupc=False,
        )
        for method, solver in solvers.items()
    }
    base = structures["standard_pc"]
    model_key = jax.random.PRNGKey(args.seed)
    if report:
        state_key = jax.random.PRNGKey(123)
    else:
        model_key, state_key = jax.random.split(model_key)
    params = initialize_params(base, model_key)
    checkpoint_info = None
    if args.checkpoint:
        contents = args.checkpoint.read_bytes()
        checkpoint = pickle.loads(contents)
        checkpoint_dataset = checkpoint.get(
            "dataset", checkpoint.get("config", {}).get("dataset")
        )
        if checkpoint_dataset is not None and checkpoint_dataset != args.dataset:
            raise ValueError("Checkpoint was saved for a different dataset")
        loaded = checkpoint["params"]
        if jax.tree.structure(loaded) != jax.tree.structure(params) or [
            p.shape for p in jax.tree.leaves(loaded)
        ] != [p.shape for p in jax.tree.leaves(params)]:
            raise ValueError("Checkpoint parameters do not match the requested ViT")
        params = jax.tree.map(jnp.asarray, loaded)
        checkpoint_info = {
            "sha256": hashlib.sha256(contents).hexdigest(),
            "update": checkpoint.get("update"),
            "method": checkpoint.get(
                "method", checkpoint.get("config", {}).get("mode")
            ),
        }

    metadata = {
        **vars(args),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "output_dir": str(args.output_dir),
        "patch_size": patch_size,
        "checkpoint_info": checkpoint_info,
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "use_mupc": False,
        "dropout_rate": 0.0,
        "output_precision_by_method": output_weights,
        "inference": {name: dict(solver.config) for name, solver in solvers.items()},
    }
    x_train, y_train, x_test, y_test = load_credit_data(args)
    if args.epochs is not None:
        return run_training(
            args,
            structures,
            params,
            state_key,
            (x_train, y_train),
            (x_test, y_test),
            metadata,
        )
    del x_train, y_train
    sample = np.random.default_rng(args.data_seed).choice(
        len(x_test), args.batch_size, replace=False
    )
    images = jnp.asarray(x_test[sample])
    labels = jnp.asarray(y_test[sample])
    controls = jnp.roll(labels, 1, axis=-1)
    x, y = base.task_map["x"], base.task_map["y"]
    layers = tuple(name for name in base.node_order if name not in (x, y))
    bp = make_bp_reference(base)
    reference = bp(params, {"x": images, "y": labels}, state_key)
    control_reference = bp(params, {"x": images, "y": controls}, state_key)
    paired_reference = jax.tree.map(np.subtract, reference, control_reference)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata.update(
        sample_test_indices=sample.tolist(),
        true_class_ids=np.asarray(labels.argmax(axis=-1)).tolist(),
        control_class_ids=np.asarray(controls.argmax(axis=-1)).tolist(),
    )
    (args.output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results, gradients = {}, {}
    with (args.output_dir / "trace.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("method", *TRACE_COLUMNS))
        for method, structure in structures.items():
            print(f"Tracing {METHOD_NAMES[method]} on {args.dataset}", flush=True)
            started = time.perf_counter()
            probe = make_credit_probe(structure)
            series, ce, control_ce = map(
                np.asarray, probe(params, images, labels, state_key)
            )
            results[method] = series
            write_trace(writer, (method,), layers, series, ce, control_ce)
            file.flush()

            def local_gradient(params, targets):
                return get_graph_param_gradient(
                    params, {"x": images, "y": targets}, structure, state_key
                )[0]

            grad = jax.jit(local_gradient)
            actual, control = grad(params, labels), grad(params, controls)
            paired = jax.tree.map(np.subtract, actual, control)
            gradients[method] = {
                layer: {
                    "true": compare_gradients(
                        actual.nodes[layer], reference.nodes[layer]
                    ),
                    "label_contrast": compare_gradients(
                        paired.nodes[layer],
                        paired_reference.nodes[layer],
                    ),
                }
                for layer in (*layers, y)
                if jax.tree.leaves(reference.nodes[layer])
            }
            patch = gradients[method]["patch_embed"]
            print(
                f"  patch gradient {patch} ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    (args.output_dir / "gradients.json").write_text(
        json.dumps(gradients, indent=2) + "\n"
    )
    write_plot(args.output_dir / "credit.png", layers, results, gradients)


if __name__ == "__main__":
    raise SystemExit(main())
