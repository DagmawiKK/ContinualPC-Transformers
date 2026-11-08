"""Isolated directional-metric and inertial PC-ALM experiments.

No production solver changes. Each factor uses only its own prediction and
connected activities. Calibration differentiates that one prediction, never
the inference trajectory. Its fixed metric changes transient penalties but
not the zero-residual constraints. The bound is a POINT bound, not a nonlinear
convergence certificate. Full attention matrices are expensive oracle controls.
"""

import argparse
import math
import pickle
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.core.inference import InferenceBase, gather_inputs
from fabricpc.core.inference_alm import InferenceLocalALM, _factor
from fabricpc.core.types import GraphParams, NodeParams
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train_backprop import compute_forward_pass
from scripts.experiment_factor_alm import alignment, dump, finite, topology

# (metric, incident-factor degree scaling, eta, activity momentum)
ARMS = {
    "original": ("none", False, 0.1, 0.0),
    "smaller_eta": ("none", False, 0.05, 0.0),
    "degree": ("none", True, 0.1, 0.0),
    "inertia": ("none", False, 0.1, 0.5),
    "degree_inertia": ("none", True, 0.1, 0.5),
    "diag": ("diag", True, 0.1, 0.0),
    "token": ("token", True, 0.1, 0.0),
    "full": ("full", True, 0.1, 0.0),
    "row_bound": ("row", True, 0.1, 0.0),
}

# These specific ViT predictions never couple different output tokens. Their
# exact full whitening is block diagonal; avoid a pointless huge eigensolve.
TOKEN_SEPARABLE = {
    "PatchEmbeddingNode",
    "LearnedPositionEmbeddingNode",
    "LnMlp1Node",
    "Mlp2ResidualNode",
    "ClassTokenReadoutNode",
}


def layout(kind, info):
    if kind == "row":
        return "diag"
    if kind == "full" and info.node_class.__name__ in TOKEN_SEPARABLE:
        return "token"
    return kind


def inverse_root(matrix):
    values, vectors = jnp.linalg.eigh(matrix)
    # The exact majorizers are >= I. This floor repairs roundoff only.
    return (
        vectors * jax.lax.rsqrt(jnp.maximum(values, 1.0))[..., None, :]
    ) @ jnp.swapaxes(vectors, -1, -2)


def from_gram(gram, channels, kind, gain):
    """C G C^T <= gain^2 I for G=I+J J^T; no cross-factor matrices."""
    if kind == "full":
        return gain * inverse_root(gram)
    if kind == "diag":
        return gain * jax.lax.rsqrt(jnp.sum(jnp.abs(gram), axis=-1))
    tokens = gram.shape[-1] // channels
    blocks = gram.reshape(tokens, channels, tokens, channels).transpose(0, 2, 1, 3)
    diagonal = blocks[jnp.arange(tokens), jnp.arange(tokens)]
    # Block Gershgorin majorizer: ||off-diagonal block||_2 <= ||.||_F.
    radii = jnp.sum(jnp.linalg.norm(blocks, axis=(-2, -1)), axis=-1)
    radii -= jnp.linalg.norm(diagonal, axis=(-2, -1))
    majorizer = diagonal + jnp.maximum(radii, 0.0)[:, None, None] * jnp.eye(channels)
    return gain * inverse_root(majorizer)


def apply_metric(value, transform, kind):
    if kind == "none":
        return value
    if kind == "diag":
        return value * transform.reshape(value.shape)
    if kind == "full":
        return jnp.einsum(
            "bij,bj->bi", transform, value.reshape(value.shape[0], -1)
        ).reshape(value.shape)
    tokens = value.reshape(value.shape[0], -1, value.shape[-1])
    return jnp.einsum("btij,btj->bti", transform, tokens).reshape(value.shape)


def calibrate(params, initial, clamps, graph):
    cfg = graph.config["inference"].config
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
    transforms = {}
    if cfg["metric"] != "none":
        for n in names:
            info = graph.nodes[n].node_info
            pp = parents[n]
            sizes = [math.prod(initial.nodes[p].z_latent.shape[1:]) for p in pp]
            inputs = gather_inputs(info, graph, initial)
            kind = layout(cfg["metric"], info)
            width = initial.nodes[n].z_latent.shape[-1]
            nout = math.prod(initial.nodes[n].z_latent.shape[1:])
            separable = info.node_class.__name__ in TOKEN_SEPARABLE

            def one(index):
                def sample(a):
                    return (
                        jax.lax.dynamic_slice_in_dim(a, index, 1, axis=0)
                        if a.ndim
                        else a
                    )

                ns = jax.tree.map(sample, initial.nodes[n])
                ins = jax.tree.map(sample, inputs)

                if cfg["metric"] == "row" and info.node_class.__name__ in {
                    "LnMlp1Node",
                    "Mlp2ResidualNode",
                }:
                    # Exact token-separability avoids a mostly zero sequence
                    # Jacobian. The same forward method supplies the derivative.
                    def token_bound(token):
                        def take(a):
                            return (
                                jax.lax.dynamic_slice_in_dim(a, token, 1, axis=1)
                                if a.ndim == 3
                                else a
                            )

                        token_state = jax.tree.map(take, ns)
                        token_inputs = jax.tree.map(take, ins)
                        widths = [initial.nodes[p].z_latent.shape[-1] for p in pp]
                        own_scale = take(sample(scales[n]))

                        def token_prediction(delta):
                            values, start = dict(token_inputs), 0
                            for parent, size in zip(pp, widths):
                                z = take(sample(initial.nodes[parent].z_latent))
                                z = z + take(sample(scales[parent])) * delta[
                                    start : start + size
                                ].reshape(z.shape)
                                for edge in values:
                                    if graph.edges[edge].source == parent:
                                        values[edge] = z
                                start += size
                            _, projected = info.node_class.forward(
                                params.nodes[n], values, token_state, info
                            )
                            return (projected.z_mu / own_scale).ravel()

                        derivative = jax.jacrev if width < sum(widths) else jax.jacfwd
                        jac = derivative(token_prediction)(
                            jnp.zeros(sum(widths), dtype=ns.z_latent.dtype)
                        )
                        absolute = jnp.abs(jac)
                        majorizer = 1.0 + absolute @ jnp.sum(absolute, axis=0)
                        return cfg["metric_gain"] * jax.lax.rsqrt(majorizer)

                    return jax.vmap(token_bound)(jnp.arange(nout // width)).ravel()

                def prediction(delta):
                    values, start = dict(ins), 0
                    for parent, size in zip(pp, sizes):
                        z = sample(initial.nodes[parent].z_latent)
                        z = z + sample(scales[parent]) * delta[
                            start : start + size
                        ].reshape(z.shape)
                        # Multiple edge slots referring to one node MUST alias.
                        for edge in values:
                            if graph.edges[edge].source == parent:
                                values[edge] = z
                        start += size
                    _, projected = info.node_class.forward(
                        params.nodes[n], values, ns, info
                    )
                    return (projected.z_mu / sample(scales[n])).ravel()

                if sizes:
                    derivative = (
                        jax.jacrev
                        if cfg["metric"] == "row" and nout < sum(sizes)
                        else jax.jacfwd
                    )
                    jac = derivative(prediction)(
                        jnp.zeros(sum(sizes), dtype=ns.z_latent.dtype)
                    )
                else:
                    jac = jnp.zeros((nout, 0), dtype=ns.z_latent.dtype)
                if cfg["metric"] == "row":
                    absolute = jnp.abs(jac)
                    # diag(1 + |J| |J|^T 1) majorizes I + J J^T.
                    # No dense Gram matrix or eigensolve is formed.
                    majorizer = 1.0 + absolute @ jnp.sum(absolute, axis=0)
                    return cfg["metric_gain"] * jax.lax.rsqrt(majorizer)
                if separable:
                    # Cross-token Gram blocks vanish exactly for these factors.
                    rows = jac.reshape(nout // width, width, jac.shape[-1])
                    block_gram = jnp.einsum("tij,tkj->tik", rows, rows) + jnp.eye(width)
                    if kind == "diag":
                        return (
                            cfg["metric_gain"]
                            * jax.lax.rsqrt(jnp.sum(jnp.abs(block_gram), axis=-1))
                        ).ravel()
                    return cfg["metric_gain"] * inverse_root(block_gram)
                gram = jac @ jac.T + jnp.eye(nout)
                return from_gram(gram, width, kind, cfg["metric_gain"])

            transforms[n] = jax.lax.stop_gradient(
                jax.vmap(one)(jnp.arange(initial.batch_size))
            )
    degrees = {n: float(degree[n]) if cfg["degree_scaling"] else 1.0 for n in names}
    return scales, transforms, degrees


def factor(params, inputs, state, info, u, scale, transform, cfg, free_output):
    if u is None or cfg["metric"] == "none":
        return _factor(
            params, inputs, state, info, u, scale, cfg["penalty"], free_output
        )
    _, projected = info.node_class.forward(params, inputs, state, info)
    residual = apply_metric(
        projected.error / scale, transform, layout(cfg["metric"], info)
    )
    axes = tuple(range(1, residual.ndim))
    energy = jnp.sum(
        0.5 * cfg["penalty"] * info.energy.config.get("precision", 1.0) * residual**2
        + u * residual,
        axis=axes,
    )
    return jnp.sum(energy), projected._replace(energy=energy)


def force(params, state, clamps, graph, duals, metric):
    cfg = graph.config["inference"].config
    scales, transforms, _ = metric
    state = InferenceBase.zero_grads(params, state, clamps, graph)
    for name, node in graph.nodes.items():
        info = node.node_info
        if not info.in_degree:
            ns = state.nodes[name]
            state = state._replace(
                nodes={
                    **state.nodes,
                    name: ns._replace(
                        z_mu=ns.z_latent.astype(ns.z_mu.dtype),
                        error=jnp.zeros_like(ns.error),
                        energy=jnp.zeros_like(ns.energy),
                    ),
                }
            )
            continue
        inputs = gather_inputs(info, graph, state)

        def local_energy(values, z):
            return factor(
                params.nodes[name],
                values,
                state.nodes[name]._replace(z_latent=z),
                info,
                duals.get(name),
                scales.get(name),
                transforms.get(name),
                cfg,
                not info.out_degree and name not in clamps,
            )

        (_, ns), (ig, sg) = jax.value_and_grad(
            local_energy, argnums=(0, 1), has_aux=True
        )(inputs, state.nodes[name].z_latent)
        nodes = {**state.nodes, name: ns._replace(latent_grad=ns.latent_grad + sg)}
        for edge, g in ig.items():
            parent = graph.edges[edge].source
            nodes[parent] = nodes[parent]._replace(
                latent_grad=nodes[parent].latent_grad + g
            )
        state = state._replace(nodes=nodes)
    return state


def weight_gradients(params, state, clamps, graph, duals, metric):
    # Derivatives of this factor's weights only; no trajectory/calibration AD.
    state, duals, metric = jax.tree.map(jax.lax.stop_gradient, (state, duals, metric))
    scales, transforms, _ = metric
    cfg = graph.config["inference"].config
    grads = {}
    for name, node in graph.nodes.items():
        info = node.node_info
        if not info.in_degree:
            grads[name] = NodeParams(weights={}, biases={})
            continue
        inputs = gather_inputs(info, graph, state)

        def local_energy(p):
            return factor(
                p,
                inputs,
                state.nodes[name],
                info,
                duals.get(name),
                scales.get(name),
                transforms.get(name),
                cfg,
                not info.out_degree and name not in clamps,
            )[0]

        grads[name] = jax.grad(local_energy)(params.nodes[name])
    return GraphParams(nodes=grads)


def solve(params, initial, clamps, graph, metric, collect=True):
    cfg = graph.config["inference"].config
    scales, transforms, degrees = metric
    duals = {n: jnp.zeros_like(initial.nodes[n].z_latent) for n in scales}
    velocity = jax.tree.map(jnp.zeros_like, duals)
    count = max(1, math.ceil(cfg["infer_steps"] * cfg["learning_average"]))
    first = cfg["infer_steps"] - count
    zero = jax.tree.map(jnp.zeros_like, params) if collect else None

    def step(t, carry):
        state, u, v, total = carry
        state = force(params, state, clamps, graph, u, metric)
        nodes, nv = dict(state.nodes), {}
        for n, s in scales.items():
            ns = nodes[n]
            delta = -cfg["eta_infer"] * s * ns.latent_grad / degrees[n]
            nv[n] = cfg["momentum"] * v[n] + delta
            nodes[n] = ns._replace(z_latent=ns.z_latent + s * nv[n])
        state = state._replace(nodes=nodes)
        if collect:

            def accumulate(total):
                g = weight_gradients(params, state, clamps, graph, u, metric)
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
                r = ns.error / scales[n]
                r = apply_metric(r, transforms.get(n), layout(cfg["metric"], info))
                updated[n] = u[n] + cfg["dual_rate"] * r
            return updated

        u = jax.lax.cond(t < cfg["infer_steps"] - 1, integrate, lambda _: u, None)
        return state, u, nv, total

    state, duals, _, grads = jax.lax.fori_loop(
        0, cfg["infer_steps"], step, (initial, duals, velocity, zero)
    )
    state = force(params, state, clamps, graph, duals, metric)
    if collect:
        grads = jax.tree.map(lambda a: a / count, grads)
    return grads, state, duals


class InferenceDirectionalExperiment(InferenceLocalALM):
    def __init__(
        self,
        *,
        metric="none",
        degree_scaling=False,
        momentum=0.0,
        metric_gain=math.sqrt(8.0),
        **kwargs,
    ):
        base = dict(InferenceLocalALM(**kwargs).config)
        if metric not in ("none", "diag", "token", "full", "row"):
            raise ValueError(metric)
        if (
            not 0 <= momentum < 1
            or base["infer_steps"] < 1
            or base["normalization"] != "rms"
            or base["max_step"] is not None
        ):
            raise ValueError(
                "Experiment requires positive steps, RMS, no clipping and momentum in [0,1)"
            )
        InferenceBase.__init__(
            self,
            **base,
            metric=metric,
            degree_scaling=degree_scaling,
            momentum=momentum,
            metric_gain=metric_gain,
        )

    @staticmethod
    def infer_and_compute_gradients(params, initial, clamps, graph):
        metric = calibrate(params, initial, clamps, graph)
        g, state, _ = solve(params, initial, clamps, graph, metric)
        return g, state

    @staticmethod
    def run_inference(params, initial, clamps, graph):
        metric = calibrate(params, initial, clamps, graph)
        return solve(params, initial, clamps, graph, metric, collect=False)[1]


def make_graph(cfg, arm, steps=120, bound_kind=None):
    kind, degrees, eta, momentum = ARMS[arm]
    return create_vit_classifier(
        image_shape=tuple(cfg["image_shape"]),
        patch_size=cfg["patch_size"],
        num_classes=10,
        depth=cfg["depth"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        mlp_dim=cfg["mlp_dim"],
        inference=InferenceDirectionalExperiment(
            metric=kind,
            degree_scaling=degrees,
            momentum=momentum,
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


def diagnostics(state, duals, metric):
    scales, _, _ = metric
    count = sum(state.nodes[n].z_latent.size for n in scales)
    residual = sum(jnp.sum((state.nodes[n].error / scales[n]) ** 2) for n in scales)
    force_norm = sum(
        jnp.sum((scales[n] * state.nodes[n].latent_grad) ** 2) for n in scales
    )
    # Third entry is raw dual RMS (metrics differ); don't compare it as physical credit.
    dual = sum(jnp.sum(duals[n] ** 2) for n in scales)
    return jnp.sqrt(jnp.stack([residual, force_norm, dual]) / count)


def frozen(checkpoint, output, steps_list, arms):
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

    bp = jax.block_until_ready(jax.jit(jax.grad(loss))(p))  # offline diagnostic only
    rows = []
    for arm in arms:
        graph = make_graph(cfg, arm)
        cal = jax.jit(lambda q, s: calibrate(q, s, clamps, graph))
        t = time.perf_counter()
        metric = jax.block_until_ready(cal(p, initial))
        compile_cal = time.perf_counter() - t
        times = []
        for _ in range(3):
            t = time.perf_counter()
            jax.block_until_ready(cal(p, initial))
            times.append(time.perf_counter() - t)
        cal_seconds = float(np.median(times))
        print("CALIBRATED", arm, cal_seconds, flush=True)
        for steps in steps_list:
            graph = make_graph(cfg, arm, steps)
            fn = jax.jit(lambda q, s, m: solve(q, s, clamps, graph, m))
            t = time.perf_counter()
            g, st, u = jax.block_until_ready(fn(p, initial, metric))
            compile_solve = time.perf_counter() - t
            times = []
            for _ in range(3):
                t = time.perf_counter()
                jax.block_until_ready(fn(p, initial, metric))
                times.append(time.perf_counter() - t)
            d = np.asarray(diagnostics(st, u, metric))
            row = dict(
                arm=arm,
                steps=steps,
                finite=finite((g, st, u)),
                energy=float(
                    sum(jnp.sum(s.energy) for s in st.nodes.values()) / len(b["x"])
                ),
                residual_rms=float(d[0]),
                force_rms=float(d[1]),
                raw_dual_rms=float(d[2]),
                patch=alignment(g.nodes["patch_embed"], bp.nodes["patch_embed"]),
                all=alignment(g, bp),
                calibration_seconds=cal_seconds,
                solve_seconds=float(np.median(times)),
                compile_calibration_seconds=compile_cal,
                compile_solve_seconds=compile_solve,
                metric_bytes=sum(
                    v.size * v.dtype.itemsize for v in jax.tree.leaves(metric[1])
                ),
                inference_config=dict(graph.config["inference"].config),
            )
            rows.append(row)
            dump(
                output / "results.json",
                dict(
                    checkpoint=str(checkpoint),
                    config=cfg,
                    rows=rows,
                    point_bound_only=True,
                    inference_config=dict(graph.config["inference"].config),
                ),
            )
            print(row, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["frozen", "train"], default="frozen")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/cifar_minimal_outlier/one_image.pkl"),
    )
    ap.add_argument(
        "--output-dir", type=Path, default=Path("runs/directional_alm/cifar")
    )
    ap.add_argument("--steps", type=int, nargs="+", default=[120, 240, 960])
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument(
        "--freeze-patch",
        action="store_true",
        help="Learning control: compute all local gradients but keep patch weights fixed",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    if args.stage == "frozen":
        frozen(args.checkpoint, args.output_dir, args.steps, args.arms)
    else:
        import sys
        from scripts.train_factor_alm_experiment import train

        args.bound = "directional"
        train(args, engine=sys.modules[__name__])


if __name__ == "__main__":
    main()
