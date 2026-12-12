"""Trace label-dependent credit in a frozen FabricPC ViT.

Run from the repository root with `python -m diagnostics.vit_credit_trace --help`.
The CSV records the forces and raw hidden prediction error energy before each
primal step, and the displacement produced by that step. The gradient JSON
compares the solver's actual learning gradient at the configured budget with
an independent feedforward BP reference. BP never enters the local dynamics.
"""

import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.vit_classification_demo import DATASET_SPECS, load_dataset, plt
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
from fabricpc.training.train import get_graph_param_gradient
from fabricpc.training.train_backprop import compute_forward_pass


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
    "alm_no_dual": "RMS PC (dual off)",
    "pc_alm": "PC-ALM",
}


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
        return dict.fromkeys(
            ("norm", "bp_norm", "norm_over_bp", "cosine", "relative_error")
        )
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
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    panels = [series[:, :, incoming_col].T for series in results.values()]
    peak = max((panel[np.isfinite(panel)].max(initial=0) for panel in panels))
    log_peak = np.log10(peak) if peak else 0
    for ax, (method, _), panel in zip(axes[0], results.items(), panels):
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
        ax.set_yticks(range(len(layers)), layers if ax is axes[0, 0] else [])
    fig.colorbar(image, ax=axes[0], label="log₁₀ incoming label-dependent gradient RMS")

    patch = layers.index("patch_embed")
    for method, series in results.items():
        label = METHOD_NAMES[method]
        incoming = series[:, patch, incoming_col]
        energy = series[:, patch, energy_col]
        axes[1, 0].plot(np.where(incoming > 0, incoming, np.nan), label=label)
        axes[1, 1].plot(np.where(energy > 0, energy, np.nan), label=label)
        error = [gradients[method][layer]["true"]["relative_error"] for layer in layers]
        axes[1, 2].plot(range(len(layers)), error, marker=".", label=label)
    for ax, title in zip(
        axes[1],
        (
            "Patch embedding · incoming credit",
            "Patch embedding · prediction error energy",
            "Final learning gradient · relative error vs BP",
        ),
    ):
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[1, :2]:
        if any(np.any(np.isfinite(line.get_ydata())) for line in ax.lines):
            ax.set_yscale("log")
        ax.set_xlabel("Primal steps already taken")
    axes[1, 2].axhline(1, color="#777", linestyle="--", linewidth=1)
    axes[1, 2].set_xticks(range(len(layers)), layers, rotation=65, ha="right")
    axes[1, 0].legend(loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_SPECS, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--data-dir", help="Dataset cache passed to the ViT data loader"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Trusted local ViT checkpoint pickle"
    )
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="Model initialization seed")
    parser.add_argument("--data-seed", type=int, default=1729)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--mlp-dim", type=int, default=64)
    parser.add_argument(
        "--patch-size", type=int, help="Default is the dataset patch size"
    )
    parser.add_argument("--output-precision", type=float, default=0.1)
    parser.add_argument("--pc-eta", type=float, default=0.001)
    parser.add_argument("--alm-eta", type=float, default=0.1)
    parser.add_argument("--dual-rate", type=float, default=0.5)
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        parser.error("--steps and --batch-size must be positive")
    return args


def main():
    args = parse_args()
    spec = DATASET_SPECS[args.dataset]
    solvers = {
        "standard_pc": InferenceSGDNormClip(args.pc_eta, args.steps, max_norm=5),
        "alm_no_dual": InferenceLocalALM(
            args.alm_eta,
            args.steps,
            dual_rate=0,
            learning_average=0.5,
        ),
        "pc_alm": InferenceLocalALM(
            args.alm_eta,
            args.steps,
            dual_rate=args.dual_rate,
            learning_average=0.5,
        ),
    }
    base = create_vit_classifier(
        image_shape=spec["image_shape"],
        patch_size=spec["patch_size"] if args.patch_size is None else args.patch_size,
        num_classes=spec["num_classes"],
        depth=args.depth,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        mlp_dim=args.mlp_dim,
        inference=solvers["standard_pc"],
        dropout_rate=0,
        output_precision=args.output_precision,
        use_mupc=False,
    )
    model_key, state_key = jax.random.split(jax.random.PRNGKey(args.seed))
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

    _, _, x_test, y_test = load_dataset(args.dataset, cache_dir=args.data_dir)
    sample = np.random.default_rng(args.data_seed).choice(
        len(x_test), args.batch_size, replace=False
    )
    images = jnp.asarray(x_test[sample])
    labels = jnp.asarray(y_test[sample])
    controls = jnp.roll(labels, 1, axis=-1)
    x, y = base.task_map["x"], base.task_map["y"]
    clamps = {
        x: jnp.concatenate((images, images)),
        y: jnp.concatenate((labels, controls)),
    }
    initial = initialize_graph_state(
        base, 2 * args.batch_size, state_key, clamps=clamps, params=params
    )
    layers = tuple(name for name in base.node_order if name not in clamps)
    weighted_energy = base.nodes[y].node_info.energy

    def bp_loss(params, targets):
        state = compute_forward_pass(params, base, {"x": images}, state_key)
        return weighted_energy.energy(
            targets, state.nodes[y].z_mu, weighted_energy.config
        ).sum()

    bp_grad = jax.jit(jax.grad(bp_loss))
    reference, control_reference = bp_grad(params, labels), bp_grad(params, controls)
    paired_reference = jax.tree.map(np.subtract, reference, control_reference)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        **vars(args),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "output_dir": str(args.output_dir),
        "patch_size": base.config["patch_size"],
        "checkpoint_info": checkpoint_info,
        "sample_test_indices": sample.tolist(),
        "true_class_ids": np.asarray(labels.argmax(axis=-1)).tolist(),
        "control_class_ids": np.asarray(controls.argmax(axis=-1)).tolist(),
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "inference": {name: dict(solver.config) for name, solver in solvers.items()},
    }
    (args.output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results, gradients = {}, {}
    with (args.output_dir / "trace.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "method",
                "steps_taken",
                "factor",
                *LAYER_METRICS,
                "weighted_head_ce",
                "weighted_control_head_ce",
            )
        )
        for method, solver in solvers.items():
            print(f"Tracing {METHOD_NAMES[method]} on {args.dataset}", flush=True)
            started = time.perf_counter()
            structure = base._replace(config={**base.config, "inference": solver})
            run = jax.jit(
                lambda params, st, data: trace_credit(params, st, data, structure)[2]
            )
            series, ce, control_ce = map(np.asarray, run(params, initial, clamps))
            results[method] = series
            for index, factors in enumerate(series):
                for name, values in zip(layers, factors):
                    writer.writerow(
                        (method, index, name, *values, ce[index], control_ce[index])
                    )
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
    main()
