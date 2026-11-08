"""Isolated factor-local PC-ALM conditioning experiment (not a production solver).

The bound is evaluated at the feedforward state and frozen for the solve.
It is an upper bound on that local Jacobian, NOT a regional nonlinear
certificate. Dense local Jacobians are deliberately used to test the idea
before making claims about efficient implementations.
"""

import argparse
import json
import math
import pickle
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.core.inference import InferenceBase, gather_inputs
from fabricpc.core.inference_alm import (
    InferenceLocalALM,
    _local_force,
    _local_weight_gradients,
)
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train_backprop import compute_forward_pass
from scripts.replay_alm_failure import alignment

ARMS = {
    "original": (False, False, 0.1),
    "smaller_eta": (False, False, 0.05),
    "degree": (False, True, 0.1),
    "curvature": (True, False, 0.1),
    "both": (True, True, 0.1),
    "budget": (True, True, 0.1),
}


def topology(graph, clamps):
    names = tuple(
        n
        for n, v in graph.nodes.items()
        if v.node_info.in_degree and v.node_info.out_degree and n not in clamps
    )
    parents = {
        n: tuple(
            sorted(
                {
                    graph.edges[e].source
                    for e in graph.nodes[n].node_info.in_edges
                    if graph.edges[e].source in names
                }
            )
        )
        for n in names
    }
    degree = {n: 1 + sum(n in parents[f] for f in names) for n in names}
    return names, parents, degree


def calibrate(
    params,
    initial,
    clamps,
    graph,
    curvature,
    degree_scaling,
    bound_kind="one_inf",
    bound_gain=1.0,
):
    """Factor-local point-Jacobian bounds; duplicate input edges are aliased."""
    names, parents, degree = topology(graph, clamps)
    scales = {
        n: jax.lax.stop_gradient(
            jnp.maximum(
                jnp.sqrt(
                    jnp.mean(initial.nodes[n].z_latent ** 2, axis=-1, keepdims=True)
                ),
                0.001,
            )
        )
        for n in names
    }
    coefficients, bounds = {}, {}
    for n in names:
        info = graph.nodes[n].node_info
        inputs = gather_inputs(info, graph, initial)
        pp = parents[n]
        sizes = [math.prod(initial.nodes[p].z_latent.shape[1:]) for p in pp]

        def one(index):
            def sample(a):
                return (
                    jax.lax.dynamic_slice_in_dim(a, index, 1, axis=0) if a.ndim else a
                )

            local_state = jax.tree.map(sample, initial.nodes[n])
            local_inputs = jax.tree.map(sample, inputs)
            own_scale = sample(scales[n])

            def prediction(delta):
                values, start = dict(local_inputs), 0
                for parent, size in zip(pp, sizes):
                    z = sample(initial.nodes[parent].z_latent)
                    z = z + sample(scales[parent]) * delta[
                        start : start + size
                    ].reshape(z.shape)
                    for edge in values:
                        if graph.edges[edge].source == parent:
                            values[edge] = z
                    start += size
                _, ns = info.node_class.forward(
                    params.nodes[n], values, local_state, info
                )
                return (ns.z_mu / own_scale).ravel()

            if not sizes:
                return jnp.array(1.0)
            jac = jax.jacfwd(prediction)(jnp.zeros(sum(sizes), dtype=own_scale.dtype))
            largest, start = jnp.array(1.0), 0  # own residual derivative is identity
            for size in sizes:
                block = jnp.abs(jac[:, start : start + size])
                # ||J||_2 <= sqrt(||J||_1 ||J||_inf), evaluated exactly at this point.
                if bound_kind == "spectral":
                    # Exact point operator norm control, expensive by design.
                    upper = jnp.linalg.svd(
                        jac[:, start : start + size], compute_uv=False
                    )[0]
                else:
                    upper = jnp.sqrt(
                        jnp.max(jnp.sum(block, axis=0))
                        * jnp.max(jnp.sum(block, axis=1))
                    )
                largest = jnp.maximum(largest, upper)
                start += size
            return largest * 1.001  # floating-point margin, not a regional safeguard

        a = (
            jax.vmap(one)(jnp.arange(initial.batch_size))
            if curvature
            else jnp.ones(initial.batch_size)
        )
        c = (
            bound_gain / (jnp.sqrt(float(1 + len(pp))) * a)
            if curvature
            else jnp.ones_like(a)
        )
        coefficients[n] = jax.lax.stop_gradient(
            c.reshape(
                (initial.batch_size,) + (1,) * (initial.nodes[n].z_latent.ndim - 1)
            )
        )
        bounds[n] = jax.lax.stop_gradient(a)
    degrees = {n: float(degree[n]) if degree_scaling else 1.0 for n in names}
    return scales, coefficients, degrees, bounds


def solve(params, initial, clamps, graph, metric, collect=True):
    cfg = graph.config["inference"].config
    scales, c, degrees, _ = metric
    effective_scales = {n: scales[n] / c[n] for n in scales}
    duals = {n: jnp.zeros_like(initial.nodes[n].z_latent) for n in scales}
    count = max(1, math.ceil(cfg["infer_steps"] * cfg["learning_average"]))
    first = cfg["infer_steps"] - count
    zero = jax.tree.map(jnp.zeros_like, params) if collect else None

    def step(t, carry):
        state, u, total = carry
        state = _local_force(
            params, state, clamps, graph, u, effective_scales, cfg["penalty"]
        )
        nodes = dict(state.nodes)
        for n, s in scales.items():
            ns = nodes[n]
            delta = -cfg["eta_infer"] * s * ns.latent_grad / degrees[n]
            nodes[n] = ns._replace(z_latent=ns.z_latent + s * delta)
        state = state._replace(nodes=nodes)
        if collect:

            def accumulate(total):
                g = _local_weight_gradients(
                    params, state, clamps, graph, u, effective_scales, cfg["penalty"]
                )
                return jax.tree.map(lambda a, b: a + b, total, g)

            total = jax.lax.cond(t >= first, accumulate, lambda a: a, total)

        def integrate(_):
            updated = {}
            for n in scales:
                info = graph.nodes[n].node_info
                _, ns = info.node_class.forward(
                    params.nodes[n],
                    gather_inputs(info, graph, state),
                    state.nodes[n],
                    info,
                )
                updated[n] = u[n] + cfg["dual_rate"] * ns.error / effective_scales[n]
            return updated

        u = jax.lax.cond(t < cfg["infer_steps"] - 1, integrate, lambda _: u, None)
        return state, u, total

    state, duals, grads = jax.lax.fori_loop(
        0, cfg["infer_steps"], step, (initial, duals, zero)
    )
    state = _local_force(
        params, state, clamps, graph, duals, effective_scales, cfg["penalty"]
    )
    if collect:
        grads = jax.tree.map(lambda a: a / count, grads)
    return grads, state, duals


class InferenceFactorExperiment(InferenceLocalALM):
    def __init__(
        self,
        *,
        curvature=True,
        degree_scaling=True,
        bound_gain=1.0,
        bound_kind="one_inf",
        **kwargs,
    ):
        base = dict(InferenceLocalALM(**kwargs).config)
        if (
            base["normalization"] != "rms"
            or base["max_step"] is not None
            or base["infer_steps"] < 1
        ):
            raise ValueError(
                "This experiment requires RMS units, positive inference steps and no clipping"
            )
        InferenceBase.__init__(
            self,
            **base,
            curvature=curvature,
            degree_scaling=degree_scaling,
            bound_gain=bound_gain,
            bound_kind=bound_kind,
        )

    @staticmethod
    def infer_and_compute_gradients(params, initial, clamps, graph):
        cfg = graph.config["inference"].config
        metric = calibrate(
            params,
            initial,
            clamps,
            graph,
            cfg["curvature"],
            cfg["degree_scaling"],
            bound_gain=cfg["bound_gain"],
            bound_kind=cfg["bound_kind"],
        )
        g, state, _ = solve(params, initial, clamps, graph, metric)
        return g, state

    @staticmethod
    def run_inference(params, initial, clamps, graph):
        cfg = graph.config["inference"].config
        metric = calibrate(
            params,
            initial,
            clamps,
            graph,
            cfg["curvature"],
            cfg["degree_scaling"],
            bound_gain=cfg["bound_gain"],
            bound_kind=cfg["bound_kind"],
        )
        return solve(params, initial, clamps, graph, metric, collect=False)[1]


def make_graph(cfg, arm, steps=120, bound_kind="one_inf"):
    curvature, degrees, eta = ARMS[arm]
    return create_vit_classifier(
        image_shape=tuple(cfg["image_shape"]),
        patch_size=cfg["patch_size"],
        num_classes=10,
        depth=cfg["depth"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        mlp_dim=cfg["mlp_dim"],
        inference=InferenceFactorExperiment(
            curvature=curvature,
            degree_scaling=degrees,
            bound_kind=bound_kind,
            # Use half the constraint-only Schur allowance, instead of
            # unnecessarily forcing the normalized operator norm below one.
            bound_gain=(
                math.sqrt(0.5 * 4 / (eta * (2 * 1 + 0.5))) if arm == "budget" else 1.0
            ),
            eta_infer=eta,
            infer_steps=steps,
            dual_rate=0.5,
            penalty=1,
            learning_average=0.5,
        ),
        dropout_rate=0,
        ln_eps=cfg.get("ln_eps", 1e-6),
        gaussian_precision=1,
        output_precision=cfg.get("output_precision", 0.1),
        use_mupc=False,
    )


def finite(tree):
    return all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(tree))


def diagnostics(state, duals, metric):
    scales, c, _, _ = metric
    count = sum(state.nodes[n].z_latent.size for n in scales)
    residual = sum(jnp.sum((state.nodes[n].error / scales[n]) ** 2) for n in scales)
    force = sum(jnp.sum((scales[n] * state.nodes[n].latent_grad) ** 2) for n in scales)
    physical_dual = sum(jnp.sum((c[n] * duals[n]) ** 2) for n in scales)
    return jnp.sqrt(jnp.stack([residual, force, physical_dual]) / count)


def dump(path, obj):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x

    path.write_text(json.dumps(clean(obj), indent=2, allow_nan=False))


def frozen(checkpoint, output, steps_list, bound_kind="one_inf", arms=None):
    output.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("rb") as f:
        saved = pickle.load(f)
    cfg = saved["config"]
    p, b, key = jax.tree.map(
        jnp.asarray, (saved["params"], saved["batch"], saved["rng_key"])
    )
    base = make_graph(cfg, "original")
    clamps = {base.task_map[k]: v for k, v in b.items()}
    initial = initialize_graph_state(base, len(b["x"]), key, clamps=clamps, params=p)

    def loss(q):
        prob = (
            compute_forward_pass(q, base, {"x": b["x"]}, key)
            .nodes[base.task_map["y"]]
            .z_mu
        )
        return -cfg["output_precision"] * jnp.sum(
            b["y"] * jnp.log(jnp.clip(prob, 1e-7, 1))
        )

    bp = jax.block_until_ready(jax.jit(jax.grad(loss))(p))
    rows = []
    for arm in arms or ARMS:
        graph = make_graph(cfg, arm, bound_kind=bound_kind)
        curv, deg, _ = ARMS[arm]
        gain = graph.config["inference"].config["bound_gain"]
        start = time.perf_counter()
        cal = jax.jit(
            lambda q, st: calibrate(q, st, clamps, graph, curv, deg, bound_kind, gain)
        )
        metric = jax.block_until_ready(cal(p, initial))
        compile_cal = time.perf_counter() - start
        start = time.perf_counter()
        jax.block_until_ready(cal(p, initial))
        cal_seconds = time.perf_counter() - start
        scale_rows = {
            n: dict(
                c=float(np.asarray(metric[1][n]).min()),
                a=float(np.asarray(metric[3][n]).max()),
                degree=float(metric[2][n]),
            )
            for n in metric[0]
        }
        print("CALIBRATED", arm, cal_seconds, flush=True)
        for steps in steps_list:
            graph = make_graph(cfg, arm, steps, bound_kind)
            fn = jax.jit(lambda q, st, m: solve(q, st, clamps, graph, m))
            start = time.perf_counter()
            g, st, u = jax.block_until_ready(fn(p, initial, metric))
            compile_solve = time.perf_counter() - start
            timings = []
            for _ in range(3):
                start = time.perf_counter()
                jax.block_until_ready(fn(p, initial, metric))
                timings.append(time.perf_counter() - start)
            d = np.asarray(diagnostics(st, u, metric))
            row = dict(
                arm=arm,
                bound_gain=gain,
                steps=steps,
                finite=finite((g, st, u)),
                energy=float(
                    sum(jnp.sum(s.energy) for s in st.nodes.values()) / len(b["x"])
                ),
                residual_rms=float(d[0]),
                force_rms=float(d[1]),
                physical_dual_rms=float(d[2]),
                patch=alignment(g.nodes["patch_embed"], bp.nodes["patch_embed"]),
                all=alignment(g, bp),
                calibration_seconds=cal_seconds,
                solve_seconds=float(np.median(timings)),
                compile_calibration_seconds=compile_cal,
                compile_solve_seconds=compile_solve,
                factors=scale_rows,
            )
            rows.append(row)
            dump(
                output / "results.json",
                dict(
                    checkpoint=str(checkpoint),
                    config=cfg,
                    rows=rows,
                    point_bound_only=True,
                    bound_kind=bound_kind,
                ),
            )
            print(
                json.dumps({k: v for k, v in row.items() if k != "factors"}), flush=True
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/cifar_minimal_outlier/one_image.pkl"),
    )
    ap.add_argument("--output-dir", type=Path, default=Path("runs/factor_alm/cifar"))
    ap.add_argument("--steps", type=int, nargs="+", default=[120, 240, 960])
    ap.add_argument("--bound", choices=["one_inf", "spectral"], default="one_inf")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS))
    a = ap.parse_args()
    frozen(a.checkpoint, a.output_dir, a.steps, a.bound, a.arms)


if __name__ == "__main__":
    main()
