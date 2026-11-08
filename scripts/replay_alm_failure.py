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


def finite(tree):
    return all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(tree))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--eta-infer", nargs="+", type=float)
    ap.add_argument("--infer-steps", type=int)
    args = ap.parse_args()
    with args.checkpoint.open("rb") as f:
        saved = pickle.load(f)
    cfg = saved["config"]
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
                "epoch": saved["epoch"],
                "batch_index": saved["batch_index"],
                "replicas": replicas,
                "last_params_finite": finite(p),
                "last_optimizer_finite": finite(saved["optimizer_state"]),
            }
        ),
        flush=True,
    )
    for eta in args.eta_infer or [cfg["inference_config"]["eta_infer"]]:
        solver_cfg = {**cfg["inference_config"], "eta_infer": eta}
        if args.infer_steps is not None:
            solver_cfg["infer_steps"] = args.infer_steps
        graph = create_vit_classifier(
            image_shape=tuple(cfg["image_shape"]),
            patch_size=cfg["patch_size"],
            num_classes=10,
            depth=cfg["depth"],
            embed_dim=cfg["embed_dim"],
            num_heads=cfg["num_heads"],
            mlp_dim=cfg["mlp_dim"],
            inference=InferenceLocalALM(**solver_cfg),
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
        update, os = optimizer.update(
            g, jax.tree.map(jnp.asarray, saved["optimizer_state"]), p
        )
        candidate = optax.apply_updates(p, update)
        print(
            json.dumps(
                {
                    "eta_infer": eta,
                    "infer_steps": solver_cfg["infer_steps"],
                    "replicas": reports,
                    "candidate_params_finite": finite(candidate),
                    "candidate_optimizer_finite": finite(os),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
