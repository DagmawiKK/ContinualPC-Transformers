"""Opt-in, fixed-batch PC-ViT diagnostics; no training or optimizer updates.

``ViTLogger(...).record(params, epoch)`` writes scalar inference traces and
one bounded final-state snapshot. Both sPC and ePC use upstream's solver-step
interface. Probe predictions are label-clamped observations, not test accuracy.
"""

import json
import math
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.core.inference import gather_inputs
from fabricpc.core.inference_epc import EPCInference
from fabricpc.core.scaling import scale_inputs
from fabricpc.graph_initialization import initialize_graph_state
from fabricpc.training import build_clamps, convert_batch, pc_weight_gradients
from fabricpc.utils.helpers import create_dropout_clamps


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rms(value):
    # Scaling avoids squaring tiny signals into zero (or large ones into inf).
    scale = jnp.max(jnp.abs(value))
    safe_scale = jnp.where(scale > 0, scale, 1)
    return scale * jnp.sqrt(jnp.mean(jnp.square(value / safe_scale)))


def _tree_l2(tree):
    values = jax.tree.leaves(tree)
    scale = jnp.max(jnp.stack([jnp.max(jnp.abs(v)) for v in values]))
    safe_scale = jnp.where(scale > 0, scale, 1)
    return scale * jnp.sqrt(sum(jnp.sum((v / safe_scale) ** 2) for v in values))


def _make_probe(structure):
    solver = structure.config["inference"]
    solver_class = type(solver)
    steps = int(solver.config["infer_steps"])
    every = max(1, math.ceil(steps / 10))
    sample_steps = list(range(0, steps + 1, every))
    if sample_steps[-1] != steps:
        sample_steps.append(steps)
    names = tuple(
        n for n in structure.node_order if structure.nodes[n].node_info.in_degree
    )
    head = structure.task_map["y"]

    def probe(params, clamps, key):
        initial = initialize_graph_state(
            structure, clamps[head].shape[0], key, clamps=clamps, params=params
        )

        def measure(state):
            # sPC caches pre-update energies. Refresh at the sampled latents;
            # ePC derives from its carried errors. Neither updates a coordinate.
            fresh = solver_class.zero_grads(params, state, clamps, structure)
            fresh = solver_class.forward_value_and_grad(
                params, fresh, clamps, structure
            )
            grads = pc_weight_gradients(params, fresh, structure, clamps)
            nodes = {}
            for name in names:
                ns = fresh.nodes[name]
                nodes[name] = {
                    "clamped": name in clamps,
                    "energy": jnp.mean(ns.energy),
                    "latent_rms": _rms(ns.z_latent),
                    "prediction_rms": _rms(ns.z_mu),
                    "error_rms": _rms(ns.error),
                    "pair_error_rms": _rms(ns.z_latent - ns.z_mu),
                    "drift_rms": _rms(ns.z_latent - initial.nodes[name].z_latent),
                    "inference_grad_rms": _rms(ns.latent_grad),
                    "local_weight_grad_l2": _tree_l2(grads.nodes[name]),
                    "parameter_l2": _tree_l2(params.nodes[name]),
                    "finite": jnp.all(
                        jnp.stack(
                            [
                                jnp.all(jnp.isfinite(v))
                                for v in (
                                    *jax.tree.leaves(ns),
                                    *jax.tree.leaves(grads.nodes[name]),
                                )
                            ]
                        )
                    ),
                }
            info = structure.nodes[head].node_info
            inputs = scale_inputs(
                gather_inputs(info, structure, fresh), info.scaling_config
            )
            probabilities, logits = info.node_class.predict(
                params.nodes[head], inputs, fresh.nodes[head], info
            )
            labels = clamps[head]
            eps = info.energy.config.get("eps", 1e-7)
            stats = {
                "total_energy": sum(nodes[n]["energy"] for n in names),
                "internal_energy": sum(nodes[n]["energy"] for n in names if n != head),
                "head_energy": nodes[head]["energy"],
                "stable_ce": -jnp.mean(
                    jnp.sum(labels * jax.nn.log_softmax(logits), -1)
                ),
                "clipped_ce": -jnp.mean(
                    jnp.sum(labels * jnp.log(jnp.clip(probabilities, eps, 1)), -1)
                ),
                "clipped_target_fraction": jnp.mean(
                    jnp.sum(labels * probabilities, -1) < eps
                ),
                "clamped_prediction_accuracy": jnp.mean(
                    jnp.argmax(probabilities, -1) == jnp.argmax(labels, -1)
                ),
                "nodes": nodes,
            }
            return fresh, stats

        def advance(state, count):
            state = jax.lax.fori_loop(
                0,
                count,
                lambda _, carry: solver_class.inference_step(
                    params, carry, clamps, structure, solver.config
                ),
                state,
            )
            # Measurements never replace the carry, resync errors, or start a
            # new segment. Only reduced scalars accumulate along the trace.
            sampled = solver_class.finalize_state(params, state, clamps, structure)
            return state, measure(sampled)[1]

        state = solver_class.begin_segment(params, initial, clamps, structure)
        state, trace = jax.lax.scan(advance, state, jnp.asarray(np.diff(sample_steps)))
        first = measure(initial)[1]
        trace = jax.tree.map(
            lambda start, rest: jnp.concatenate((jnp.asarray(start)[None], rest)),
            first,
            trace,
        )
        final = solver_class.finalize_state(params, state, clamps, structure)
        refreshed, _ = measure(final)
        snapshot = {
            f"{name}__{field}": getattr(refreshed.nodes[name], field)[:1]
            for name in names
            for field in ("z_latent", "z_mu", "error", "latent_grad")
        }
        return trace, snapshot

    return jax.jit(probe), sample_steps


class ViTLogger:
    """Record one small label-clamped probe without changing the training run.

    ``batch`` is a fixed normalized ``(images, one_hot_labels)`` training subset.
    Masks are ones. Diagnostics have their own key and never iterate a loader.
    Record epoch zero, every ``every`` epochs, and the last epoch via ``final``.
    Scalar traces are streamed, not retained; raw snapshots contain one image.
    Output directories are unique so rerunning never mixes diagnostic records.
    """

    def __init__(self, structure, output_dir, batch, key, *, every=1, metadata=None):
        if every < 1:
            raise ValueError("diagnostic frequency must be positive")
        if structure.config["inference"].config["infer_steps"] < 0:
            raise ValueError("infer_steps must be nonnegative")
        batch = convert_batch(batch)
        if batch["x"].shape[0] < 1:
            raise ValueError("diagnostic batch must not be empty")
        self.clamps = build_clamps(batch, structure, clamp_target=True)
        self.clamps.update(
            create_dropout_clamps(structure, batch["x"].shape[0], key, False)
        )
        self.key, self.every, self._last_epoch = key, every, None
        self._probe, self._steps = _make_probe(structure)
        parent = Path(output_dir)
        parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="probe_", dir=parent))
        np.savez_compressed(
            self.path / "probe_batch.npz", **jax.device_get(self.clamps)
        )
        solver = structure.config["inference"]
        self.metadata = {
            "schema_version": 1,
            "run": metadata or {},
            "solver": type(solver).__name__,
            "inference": dict(solver.config),
            "gradient_coordinate": (
                "error" if isinstance(solver, EPCInference) else "latent"
            ),
            "inference_grad_note": "Solver gradient/force; sPC may be muPC-preconditioned.",
            "weight_grad_note": "Local PC gradients normalized per prediction, not optimizer updates.",
            "probe_note": "Fixed training subset; labels clamped, dropout disabled. Not test metrics.",
            "ce_note": "stable_ce/clipped_ce are unweighted; head_energy uses output precision.",
            "probe_samples": batch["x"].shape[0],
            "snapshot_samples": 1,
            "sample_steps": self._steps,
            "every_epochs": every,
            "key": jax.random.key_data(key).tolist(),
        }
        (self.path / "metadata.json").write_text(
            json.dumps(_json_safe(self.metadata), indent=2, allow_nan=False) + "\n"
        )
        print(f"Diagnostics: {self.path} (first probe compiles)", flush=True)

    def record(self, params, epoch, *, final=False, test_metrics=None):
        """Write a scheduled probe; return whether it was recorded.

        Params are read only during this call, never retained across the
        trainer's donated-buffer updates. Nonfinite measurements are JSON null
        and per-node finite flags identify the affected stages.
        """
        if epoch == self._last_epoch or (epoch % self.every and not final):
            return False
        trace, snapshot = jax.device_get(self._probe(params, self.clamps, self.key))
        rows = []
        for index, step in enumerate(self._steps):
            stats = jax.tree.map(lambda value: value[index], trace)
            rows.append(
                _json_safe(
                    {
                        "epoch": epoch,
                        "step": step,
                        "test_metrics": test_metrics,
                        **stats,
                    }
                )
            )
        with (self.path / "trace.jsonl").open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        np.savez_compressed(self.path / f"state_epoch_{epoch:04d}.npz", **snapshot)
        self._last_epoch = epoch
        last = rows[-1]

        def format_value(value):
            return "nonfinite" if value is None else f"{value:.5g}"

        print(
            f"  diagnostics epoch={epoch} step={last['step']} "
            f"energy={format_value(last['total_energy'])} "
            f"stable_ce={format_value(last['stable_ce'])} "
            f"stem_grad={format_value(last['nodes']['patch_embed']['local_weight_grad_l2'])}",
            flush=True,
        )
        return True
