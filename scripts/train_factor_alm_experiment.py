"""Small MNIST study of the isolated local-curvature prototype.

Matched kernel-time comparisons include per-batch Jacobian calibration.
JIT compilation, warmups, evaluation and checkpoint writing are excluded.
These are exploratory validation results, not a held-out benchmark claim.
"""

import argparse
import json
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.training.train_backprop import compute_forward_pass
from scripts.experiment_factor_alm import (
    ARMS,
    alignment,
    calibrate,
    diagnostics,
    dump,
    frozen,
    make_graph,
    solve,
)


def data():
    raw = np.load(Path.home() / ".cache/fabricpc/datasets/mnist.npz")
    mean = float(raw["x_train"].mean()) / 255
    sd = float(raw["x_train"].std()) / 255 + 1e-6
    order = np.random.default_rng(42).permutation(len(raw["x_train"]))

    def subset(indices):
        x = (raw["x_train"][indices, ..., None].astype(np.float32) / 255 - mean) / sd
        y = np.eye(10, dtype=np.float32)[raw["y_train"][indices]]
        return x, y

    return raw, order, subset, mean, sd


def prepare(out):
    raw, order, subset, mean, sd = data()
    source = Path(
        "runs/local_alm/checkpoints/averaged_beta01_seed0_extended_scaled_alm_seed0.pkl"
    )
    with source.open("rb") as f:
        saved = pickle.load(f)
    cfg = dict(
        image_shape=[28, 28, 1],
        patch_size=7,
        depth=4,
        embed_dim=32,
        num_heads=2,
        mlp_dim=64,
        output_precision=0.1,
        ln_eps=1e-6,
    )
    graph = make_graph(cfg, "original")
    p = jax.tree.map(jnp.asarray, saved["params"])
    x, y = subset(order[8192:9216])

    def energy(p, x, y):
        clamps = {graph.task_map["x"]: x, graph.task_map["y"]: y}
        st = initialize_graph_state(
            graph, len(x), jax.random.PRNGKey(123), clamps=clamps, params=p
        )
        metric = calibrate(p, st, clamps, graph, False, False)
        _, final, _ = solve(p, st, clamps, graph, metric, collect=False)
        return sum(s.energy for s in final.nodes.values())

    fn = jax.jit(energy)
    values = []
    for start in range(0, len(x), 16):
        values.extend(
            np.asarray(
                fn(
                    p,
                    jnp.asarray(x[start : start + 16]),
                    jnp.asarray(y[start : start + 16]),
                )
            ).tolist()
        )
    energies = np.asarray(values)
    index = int(np.nanargmax(np.abs(energies)))
    payload = dict(
        params=saved["params"],
        optimizer_state=saved["optimizer_state"],
        batch={"x": x[index : index + 1], "y": y[index : index + 1]},
        rng_key=np.asarray(jax.random.PRNGKey(123)),
        config=cfg,
        source=str(source),
        update=saved["update"],
        mnist_index=int(order[8192 + index]),
        scanned_samples=len(x),
        max_energy=float(energies[index]),
        mean=mean,
        sd=sd,
    )
    with (out / "mnist_case.pkl").open("wb") as f:
        pickle.dump(payload, f)
    dump(
        out / "mnist_scan.json",
        dict(
            source=str(source),
            scanned_samples=len(x),
            max_energy=float(energies[index]),
            median_energy=float(np.median(energies)),
            selected_index=payload["mnist_index"],
        ),
    )
    print("MNIST SCAN", payload["max_energy"], payload["mnist_index"], flush=True)


def train(args, engine=None):
    # Optional explicit experimental backend; production training is untouched.
    graph_builder = make_graph if engine is None else engine.make_graph
    run_solver = solve if engine is None else engine.solve
    get_diagnostics = diagnostics if engine is None else engine.diagnostics

    def get_metric(p, initial, clamps, graph):
        if engine is not None:
            return engine.calibrate(p, initial, clamps, graph)
        c = graph.config["inference"].config
        return calibrate(
            p,
            initial,
            clamps,
            graph,
            c["curvature"],
            c["degree_scaling"],
            bound_gain=c["bound_gain"],
            bound_kind=c["bound_kind"],
        )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    _, order, subset, mean, sd = data()
    x, y = subset(order[:2048])
    vx, vy = subset(order[2048:2560])
    np.savez_compressed(
        out / "split.npz",
        train=order[:2048],
        validation=order[2048:2560],
        mean=mean,
        sd=sd,
    )
    cfg = dict(
        image_shape=[28, 28, 1],
        patch_size=7,
        depth=4,
        embed_dim=32,
        num_heads=2,
        mlp_dim=64,
        output_precision=0.1,
        ln_eps=1e-6,
    )
    optimizer = optax.adamw(0.001, weight_decay=0)
    base = graph_builder(cfg, "original")
    forward = jax.jit(
        lambda p, a: compute_forward_pass(p, base, {"x": a}, jax.random.PRNGKey(123))
        .nodes[base.task_map["y"]]
        .z_mu
    )

    def reference_loss(p, a, b):
        prob = (
            compute_forward_pass(p, base, {"x": a}, jax.random.PRNGKey(123))
            .nodes[base.task_map["y"]]
            .z_mu
        )
        return -0.1 * jnp.sum(b * jnp.log(jnp.clip(prob, 1e-7, 1)))

    bp_fn = jax.jit(
        jax.grad(reference_loss)
    )  # diagnostic only, after each training run

    def evaluate(p):
        prob = np.concatenate(
            [
                np.asarray(forward(p, jnp.asarray(vx[i : i + 64])))
                for i in range(0, len(vx), 64)
            ]
        )
        return dict(
            accuracy=float(np.mean(prob.argmax(-1) == vy.argmax(-1))),
            ce=float(-np.sum(vy * np.log(np.clip(prob, 1e-7, 1))) / len(vx)),
        )

    results = []
    for arm in args.arms:
        graph = graph_builder(cfg, arm, bound_kind=args.bound)

        def step(p, opt, x, y, key):
            clamps = {graph.task_map["x"]: x, graph.task_map["y"]: y}
            initial = initialize_graph_state(
                graph, len(x), key, clamps=clamps, params=p
            )
            metric = get_metric(p, initial, clamps, graph)
            g, st, u = run_solver(p, initial, clamps, graph, metric)
            update, new_opt = optimizer.update(g, opt, p)
            if getattr(args, "freeze_patch", False):
                # Retain all gradients and Adam statistics in the computation;
                # suppress only the applied patch-weight update.
                update = update._replace(
                    nodes={
                        **update.nodes,
                        "patch_embed": jax.tree.map(
                            jnp.zeros_like, update.nodes["patch_embed"]
                        ),
                    }
                )
            candidate = optax.apply_updates(p, update)
            ok = jnp.all(
                jnp.stack(
                    [
                        jnp.all(jnp.isfinite(a))
                        for a in jax.tree.leaves((g, candidate, new_opt, st))
                    ]
                )
            )
            e = sum(jnp.sum(s.energy) for s in st.nodes.values()) / len(x)
            patch_max = jnp.max(
                jnp.stack(
                    [
                        jnp.max(jnp.abs(v))
                        for v in jax.tree.leaves(g.nodes["patch_embed"])
                    ]
                )
            )
            return candidate, new_opt, e, get_diagnostics(st, u, metric), ok, patch_max

        fn = jax.jit(step)

        def probe(p, x, y, key):
            clamps = {graph.task_map["x"]: x, graph.task_map["y"]: y}
            initial = initialize_graph_state(
                graph, len(x), key, clamps=clamps, params=p
            )
            metric = get_metric(p, initial, clamps, graph)
            return run_solver(p, initial, clamps, graph, metric)[0]

        pg_fn = jax.jit(probe)
        for seed in args.seeds:
            kg, kt, _ = jax.random.split(jax.random.PRNGKey(seed), 3)
            p = initialize_params(graph, kg)
            p0 = p
            opt = optimizer.init(p)
            a, b = jnp.asarray(x[:4]), jnp.asarray(y[:4])
            t = time.perf_counter()
            jax.block_until_ready(fn(p, opt, a, b, kt))
            compile_seconds = time.perf_counter() - t
            # Warmup doesn't change accepted weights, Adam or data order.
            jax.block_until_ready(fn(p, opt, a, b, kt))
            rng = np.random.default_rng(1000 + seed)
            indices = rng.permutation(len(x))
            cursor = 0
            elapsed = 0.0
            history = []
            updates = 0
            anchors = {}
            status = "complete"
            while elapsed < args.seconds:
                if cursor + 4 > len(x):
                    indices = rng.permutation(len(x))
                    cursor = 0
                idx = indices[cursor : cursor + 4]
                cursor += 4
                a, b = jnp.asarray(x[idx]), jnp.asarray(y[idx])
                k = jax.random.fold_in(kt, updates)
                t = time.perf_counter()
                q, no, e, d, ok, pm = jax.block_until_ready(fn(p, opt, a, b, k))
                elapsed += time.perf_counter() - t
                if not bool(ok):
                    with (out / f"failure_{arm}_{seed}.pkl").open("wb") as f:
                        pickle.dump(
                            jax.device_get(
                                dict(
                                    params=p,
                                    optimizer_state=opt,
                                    batch={"x": a, "y": b},
                                    key=k,
                                )
                            ),
                            f,
                        )
                    status = "nonfinite"
                    break
                p, opt = q, no
                updates += 1
                history.append(
                    dict(
                        update=updates,
                        seconds=elapsed,
                        energy=float(e),
                        residual_rms=float(d[0]),
                        force_rms=float(d[1]),
                        patch_gradient_max=float(pm),
                    )
                )
                if updates in (32, 64, 128, 256, 512, 1024, 2048):
                    anchors[str(updates)] = evaluate(p)
            final = evaluate(p)
            patch_reset = evaluate(
                p._replace(nodes={**p.nodes, "patch_embed": p0.nodes["patch_embed"]})
            )
            if getattr(args, "freeze_patch", False):
                for a, b in zip(
                    jax.tree.leaves(p.nodes["patch_embed"]),
                    jax.tree.leaves(p0.nodes["patch_embed"]),
                ):
                    np.testing.assert_array_equal(a, b)
            probe_x, probe_y = jnp.asarray(vx[:4]), jnp.asarray(vy[:4])
            flipped = jnp.roll(probe_y, 1, axis=-1)
            pg = jax.block_until_ready(pg_fn(p, probe_x, probe_y, kt))
            alt = jax.block_until_ready(pg_fn(p, probe_x, flipped, kt))
            bp = jax.block_until_ready(bp_fn(p, probe_x, probe_y))
            alt_bp = jax.block_until_ready(bp_fn(p, probe_x, flipped))
            delta = jax.tree.map(
                lambda a, b: a - b, pg.nodes["patch_embed"], alt.nodes["patch_embed"]
            )
            bp_delta = jax.tree.map(
                lambda a, b: a - b, bp.nodes["patch_embed"], alt_bp.nodes["patch_embed"]
            )
            credit = dict(
                patch=alignment(pg.nodes["patch_embed"], bp.nodes["patch_embed"]),
                label_contrast=alignment(delta, bp_delta),
            )
            initial_vec = np.concatenate(
                [
                    np.asarray(v).ravel().astype(np.float64)
                    for v in jax.tree.leaves(p0.nodes["patch_embed"])
                ]
            )
            final_vec = np.concatenate(
                [
                    np.asarray(v).ravel().astype(np.float64)
                    for v in jax.tree.leaves(p.nodes["patch_embed"])
                ]
            )
            path = out / f"{arm}_seed{seed}.pkl"
            with path.open("wb") as f:
                pickle.dump(
                    jax.device_get(
                        dict(
                            params=p,
                            optimizer_state=opt,
                            config=cfg,
                            arm=arm,
                            seed=seed,
                            inference_config=dict(graph.config["inference"].config),
                            backend="factor" if engine is None else engine.__name__,
                            freeze_patch=getattr(args, "freeze_patch", False),
                        )
                    ),
                    f,
                )
            row = dict(
                arm=arm,
                seed=seed,
                inference_config=dict(graph.config["inference"].config),
                updates=updates,
                kernel_seconds=elapsed,
                compile_and_first_call_seconds=compile_seconds,
                status=status,
                validation=final,
                patch_reset_validation=patch_reset,
                freeze_patch=getattr(args, "freeze_patch", False),
                anchors=anchors,
                patch_relative_change=float(
                    np.linalg.norm(final_vec - initial_vec)
                    / np.linalg.norm(initial_vec)
                ),
                credit_diagnostic=credit,
                history=history,
                checkpoint=str(path),
            )
            results.append(row)
            dump(
                out / "training.json",
                dict(
                    config=cfg,
                    budget_seconds=args.seconds,
                    train_samples=len(x),
                    validation_samples=len(vx),
                    batch_size=4,
                    gradient_reduction="sum",
                    optimizer="AdamW lr=.001 weight_decay=0",
                    calibration_in_budget=True,
                    bound_kind=args.bound,
                    rows=results,
                ),
            )
            print(
                "TRAIN",
                json.dumps(
                    {k: v for k, v in row.items() if k not in ("history", "anchors")}
                ),
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["prepare", "frozen", "train"], default="train")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--bound", choices=["one_inf", "spectral"], default="one_inf")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARMS),
        default=["original", "smaller_eta", "degree", "both"],
    )
    ap.add_argument("--output-dir", type=Path, default=Path("runs/factor_alm/mnist"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.output_dir)
    elif args.stage == "frozen":
        frozen(
            args.output_dir / "mnist_case.pkl",
            args.output_dir / "frozen",
            [120, 240, 960],
        )
    else:
        train(args)


if __name__ == "__main__":
    main()
