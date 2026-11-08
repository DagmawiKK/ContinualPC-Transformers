"""Replay a captured bad PC-ALM batch without modifying its checkpoint.

    PYTHONPATH=. python scripts/replay_alm_failure.py failure.pkl \
      --eta-infer .1 .05 .02 .01

Finiteness on one replay does not establish convergence or long-run stability.
"""

import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.core.inference_alm import InferenceLocalALM
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train import get_graph_param_gradient
from fabricpc.training.train_backprop import compute_forward_pass


def finite(tree):
    return all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(tree))


def alignment(gradient, reference):
    """Host-only diagnostic; no value is fed back to inference or learning."""

    def flat(tree):
        return np.concatenate(
            [np.asarray(a, dtype=np.float64).ravel() for a in jax.tree.leaves(tree)]
        )

    a, b = flat(gradient), flat(reference)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "norm_ratio": (
            float(na / nb) if np.isfinite(na) and np.isfinite(nb) and nb > 0 else None
        ),
        "cosine": (
            float(np.dot(a, b) / (na * nb))
            if np.isfinite(na) and np.isfinite(nb) and na > 0 and nb > 0
            else None
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--eta-infer", nargs="+", type=float)
    ap.add_argument("--infer-steps", type=int)
    ap.add_argument(
        "--compare-bp",
        action="store_true",
        help="Measure offline gradient agreement; never use BP for PC updates",
    )
    args = ap.parse_args()
    with args.checkpoint.open("rb") as f:
        saved = pickle.load(f)
    cfg = saved["config"]
    solver = cfg.get("solver", "local_alm")
    if solver not in ("local_alm", "row_bound"):
        ap.error(f"Unsupported solver for ALM replay: {solver!r}")
    if saved.get("state") != "before_rejected_batch":
        ap.error(
            "Expected a failure snapshot containing the original batch and pre-update state"
        )
    steps = cfg["total_steps"]
    warmup = int(cfg["warmup_frac"] * steps)
    schedule = (
        optax.warmup_cosine_decay_schedule(
            0.0, cfg["lr"], warmup, steps, end_value=cfg["lr"] * 0.01
        )
        if warmup
        else optax.cosine_decay_schedule(cfg["lr"], steps, alpha=0.01)
    )
    optimizer = optax.adamw(schedule, weight_decay=cfg["weight_decay"])
    p = jax.tree.map(jnp.asarray, saved["params"])
    batch = jax.tree.map(jnp.asarray, saved["batch"])
    keys = np.asarray(saved["rng_key"])
    if keys.ndim == 1:
        keys = keys[None]
    replicas = len(keys)
    print(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "solver": solver,
                "epoch": saved["epoch"],
                "batch_index": saved["batch_index"],
                "replicas": replicas,
                "last_params_finite": finite(p),
                "last_optimizer_finite": finite(saved["optimizer_state"]),
            }
        ),
        flush=True,
    )
    bp = None
    for eta in args.eta_infer or [cfg["inference_config"]["eta_infer"]]:
        solver_cfg = {**cfg["inference_config"], "eta_infer": eta}
        if args.infer_steps is not None:
            solver_cfg["infer_steps"] = args.infer_steps
        if solver == "row_bound":
            from scripts.experiment_directional_alm import (
                InferenceDirectionalExperiment,
            )

            inference = InferenceDirectionalExperiment(**solver_cfg)
        else:
            inference = InferenceLocalALM(**solver_cfg)
        graph = create_vit_classifier(
            image_shape=tuple(cfg["image_shape"]),
            patch_size=cfg["patch_size"],
            num_classes=10,
            depth=cfg["depth"],
            embed_dim=cfg["embed_dim"],
            num_heads=cfg["num_heads"],
            mlp_dim=cfg["mlp_dim"],
            inference=inference,
            dropout_rate=cfg["dropout_rate"],
            ln_eps=cfg["ln_eps"],
            gaussian_precision=cfg["gaussian_precision"],
            output_precision=cfg["output_precision"],
            use_mupc=cfg["use_mupc"],
        )
        fn = jax.jit(lambda q, b, k: get_graph_param_gradient(q, b, graph, k))
        gradients = []
        reports = []
        for i, key in enumerate(keys):
            shard = jax.tree.map(
                lambda a: jnp.asarray(np.split(np.asarray(a), replicas, axis=0)[i]),
                batch,
            )
            g, energy, state = jax.block_until_ready(fn(p, shard, jnp.asarray(key)))
            gradients.append(g)
            e = float(energy)
            limit = cfg.get("max_abs_batch_energy")
            reports.append(
                {
                    "replica": i,
                    "energy": e if np.isfinite(e) else None,
                    "energy_finite": bool(np.isfinite(e)),
                    "energy_guard_exceeded": bool(limit is not None and abs(e) > limit),
                    "gradients_finite": finite(g),
                    "latents_finite": finite(
                        [s.z_latent for s in state.nodes.values()]
                    ),
                }
            )
        g = jax.tree.map(lambda *a: sum(a) / replicas, *gradients)
        diagnostic = {}
        if args.compare_bp:
            if bp is None:

                def loss(q):
                    inputs = {k: v for k, v in batch.items() if k != "y"}
                    predictions = compute_forward_pass(
                        q, graph, inputs, jnp.asarray(keys[0])
                    )
                    probabilities = predictions.nodes[graph.task_map["y"]].z_mu
                    return (
                        -cfg["output_precision"]
                        * jnp.sum(
                            batch["y"] * jnp.log(jnp.clip(probabilities, 1e-7, 1.0))
                        )
                        / replicas
                    )

                bp = jax.block_until_ready(jax.jit(jax.grad(loss))(p))
            diagnostic["bp_diagnostic"] = {
                "reference_finite": finite(bp),
                "all_parameters": alignment(g, bp),
                "patch_embed": alignment(
                    g.nodes["patch_embed"], bp.nodes["patch_embed"]
                ),
            }
        update, os = optimizer.update(
            g, jax.tree.map(jnp.asarray, saved["optimizer_state"]), p
        )
        candidate = optax.apply_updates(p, update)
        print(
            json.dumps(
                {
                    "eta_infer": eta,
                    "solver": solver,
                    "infer_steps": solver_cfg["infer_steps"],
                    "replicas": reports,
                    "candidate_params_finite": finite(candidate),
                    "candidate_optimizer_finite": finite(os),
                    **diagnostic,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
