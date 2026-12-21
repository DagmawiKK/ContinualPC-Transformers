"""Summarize PC-ViT vs backprop runs written by vit_classification_demo.py.

Reads:
    runs/metrics/metrics_{mode}_{dataset}_seed{seed}.json
    runs/plots/history_{mode}_{dataset}_seed{seed}.json

Usage:
    PYTHONPATH=. python diagnostics/analyze_vit_results.py
    PYTHONPATH=. python diagnostics/analyze_vit_results.py --runs-dir runs
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_metrics(metrics_dir: Path) -> List[Dict[str, Any]]:
    runs = []
    if not metrics_dir.is_dir():
        return runs
    for path in sorted(metrics_dir.glob("metrics_*.json")):
        with open(path) as handle:
            payload = json.load(handle)
        payload["_path"] = str(path)
        runs.append(payload)
    return runs


def load_histories(plot_dir: Path) -> List[Tuple[str, Dict[str, Any]]]:
    histories = []
    if not plot_dir.is_dir():
        return histories
    for path in sorted(plot_dir.glob("history_*.json")):
        with open(path) as handle:
            history = json.load(handle)
        tag = path.name
        if tag.startswith("history_"):
            tag = tag[len("history_") :]
        if tag.endswith(".json"):
            tag = tag[: -len(".json")]
        histories.append((tag, history))
    return histories


_CONFIG_ORDER = (
    "depth",
    "embed_dim",
    "num_heads",
    "mlp_dim",
    "epochs",
    "batch_size",
    "lr",
    "eta_infer",
    "infer_steps",
    "dropout_rate",
    "augment",
    "warmup_frac",
    "gaussian_precision",
    "output_precision",
    "use_mupc",
    "max_norm",
    "patch_size",
    "ln_eps",
    "weight_decay",
    "n_devices",
    "image_shape",
    "synthetic",
    "quick",
)

_CONFIG_HEADER = {
    "embed_dim": "dim",
    "num_heads": "heads",
    "mlp_dim": "mlp",
    "batch_size": "batch",
    "eta_infer": "eta",
    "infer_steps": "steps",
    "dropout_rate": "drop",
    "augment": "aug",
    "warmup_frac": "warmup",
    "gaussian_precision": "g_prec",
    "output_precision": "o_prec",
    "use_mupc": "mupc",
    "max_norm": "max_n",
    "patch_size": "patch",
    "weight_decay": "wd",
    "n_devices": "devs",
    "image_shape": "image",
    "synthetic": "synth",
}

_SKIP_CONFIG = {"mode", "dataset", "seed"}


def _mean_std(values: List[float]) -> Tuple[float, float]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return float("nan"), float("nan")
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def _config(run: Dict[str, Any]) -> Dict[str, Any]:
    cfg = run.get("config")
    return cfg if isinstance(cfg, dict) else {}


def _freeze(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    return value


def _fmt_float(value: float) -> str:
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if magnitude < 1e-2 or magnitude >= 1e3:
        return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{value:g}"


def _fmt_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return _fmt_float(value)
    if isinstance(value, (list, tuple)):
        return "x".join(_fmt_cell(item) for item in value)
    return str(value)


def _config_header(key: str) -> str:
    return _CONFIG_HEADER.get(key, key)


def varying_config_keys(runs: List[Dict[str, Any]]) -> List[str]:
    """Config fields whose values are not identical across ``runs``."""
    present = []
    seen = set()
    for run in runs:
        for key in _config(run):
            if key in _SKIP_CONFIG or key in seen:
                continue
            seen.add(key)
            present.append(key)
    ordered = [key for key in _CONFIG_ORDER if key in seen]
    ordered.extend(sorted(key for key in present if key not in _CONFIG_ORDER))
    varying = []
    for key in ordered:
        values = {_freeze(_config(run).get(key)) for run in runs}
        if len(values) > 1:
            varying.append(key)
    return varying


def _split_on_n_params(runs: List[Dict[str, Any]]) -> bool:
    return len({run.get("n_params") for run in runs}) > 1


def group_runs(
    runs: List[Dict[str, Any]],
    vary_keys: List[str] | None = None,
    split_n_params: bool | None = None,
) -> Dict[Tuple[str, ...], List[Dict[str, Any]]]:
    """Group runs that share mode, dataset, and the hyperparameters that differ."""
    if vary_keys is None:
        vary_keys = varying_config_keys(runs)
    if split_n_params is None:
        split_n_params = _split_on_n_params(runs)
    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for run in runs:
        cfg = _config(run)
        parts = [str(run.get("mode")), str(run.get("dataset"))]
        parts.extend(_fmt_cell(cfg.get(key)) for key in vary_keys)
        if split_n_params:
            n_params = run.get("n_params")
            parts.append("-" if n_params is None else str(int(n_params)))
        grouped[tuple(parts)].append(run)
    return grouped


def _extra_cells(
    run: Dict[str, Any], vary_keys: List[str], split_n_params: bool
) -> List[str]:
    cells = []
    if split_n_params:
        n_params = run.get("n_params")
        cells.append("-" if n_params is None else f"{int(n_params):,}")
    cells.extend(_fmt_cell(_config(run).get(key)) for key in vary_keys)
    return cells


def print_table(
    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]],
    vary_keys: List[str] | None = None,
    split_n_params: bool = False,
) -> str:
    vary_keys = list(vary_keys or [])
    extra_headers = []
    if split_n_params:
        extra_headers.append("Params")
    extra_headers.extend(_config_header(key) for key in vary_keys)

    body_rows = []
    for key, runs in sorted(grouped.items()):
        accs = [run.get("test_accuracy") for run in runs]
        times = [run.get("train_seconds") for run in runs]
        acc_mean, acc_std = _mean_std(accs)
        time_mean, _ = _mean_std(times)
        acc_str = f"{acc_mean * 100:.1f}±{acc_std * 100:.1f}%"
        base = (
            f"{key[0]:<12} {key[1]:<10} {len(runs):>5} {acc_str:>16} {time_mean:>10.0f}"
        )
        body_rows.append((base, _extra_cells(runs[0], vary_keys, split_n_params)))

    extra_widths = [len(name) for name in extra_headers]
    for _, extras in body_rows:
        for index, cell in enumerate(extras):
            extra_widths[index] = max(extra_widths[index], len(cell))

    header = (
        f"{'Mode':<12} {'Dataset':<10} {'Seeds':>5} "
        f"{'Accuracy':>16} {'Time (s)':>10}"
    )
    if extra_headers:
        header += " " + " ".join(
            f"{name:>{width}}" for name, width in zip(extra_headers, extra_widths)
        )
    lines = ["Summary", header, "-" * len(header)]
    for base, extras in body_rows:
        if extras:
            extra = " ".join(
                f"{cell:>{width}}" for cell, width in zip(extras, extra_widths)
            )
            lines.append(f"{base} {extra}")
        else:
            lines.append(base)
    return "\n".join(lines)


def _render_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    # Mode and dataset read better left-aligned; the rest are numeric.
    left = {0, 1}

    def format_row(cells: List[str]) -> str:
        parts = []
        for index, (cell, width) in enumerate(zip(cells, widths)):
            parts.append(f"{cell:<{width}}" if index in left else f"{cell:>{width}}")
        return " ".join(parts)

    lines = [format_row(headers), " ".join("-" * width for width in widths)]
    lines.extend(format_row(row) for row in rows)
    return "\n".join(lines)


def _seed_sort_key(run: Dict[str, Any]) -> Tuple[int, Any]:
    seed = run.get("seed")
    try:
        return (0, int(seed))
    except (TypeError, ValueError):
        return (1, str(seed))


def print_runs(runs: List[Dict[str, Any]], vary_keys: List[str]) -> str:
    headers = [
        "Mode", "Dataset", "Seed", "Epoch", "Val acc", "Test acc", "Test CE",
        "Test N", "Time (s)", "Params",
    ]
    headers.extend(_config_header(key) for key in vary_keys)
    rows = []
    ordered = sorted(
        runs,
        key=lambda run: (
            str(run.get("mode")),
            str(run.get("dataset")),
            tuple(_fmt_cell(_config(run).get(key)) for key in vary_keys),
            _seed_sort_key(run),
        ),
    )
    for run in ordered:
        validation = run.get("validation", {}).get("accuracy")
        test = run.get("test", {})
        accuracy = run.get("test_accuracy")
        seconds = run.get("train_seconds")
        n_params = run.get("n_params")
        row = [
            str(run.get("mode")),
            str(run.get("dataset")),
            _fmt_cell(run.get("seed")),
            _fmt_cell(run.get("best_epoch")),
            "-" if validation is None else f"{validation:.2%}",
            "-" if accuracy is None else f"{float(accuracy) * 100:.1f}%",
            _fmt_cell(test.get("ce")),
            _fmt_cell(test.get("count")),
            "-" if seconds is None else f"{float(seconds):.0f}",
            "-" if n_params is None else f"{int(n_params):,}",
        ]
        row.extend(_fmt_cell(_config(run).get(key)) for key in vary_keys)
        rows.append(row)
    return "Per-run\n" + _render_table(headers, rows)


def comparison_text(
    runs: List[Dict[str, Any]],
) -> Tuple[str, Dict[Tuple[str, ...], List[Dict[str, Any]]], List[str], bool]:
    vary_keys = varying_config_keys(runs)
    split_n_params = _split_on_n_params(runs)
    grouped = group_runs(runs, vary_keys, split_n_params)
    summary = print_table(grouped, vary_keys, split_n_params)
    per_run = print_runs(runs, vary_keys)
    text = f"{summary}\n\n{per_run}"
    print(text)
    return text, grouped, vary_keys, split_n_params


def plot_learning_curves(
    histories: List[Tuple[str, Dict[str, Any]]], out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    energy_plotted = False
    for tag, history in histories:
        epochs = history.get("epochs") or []
        split = "validation" if "validation_accuracy" in history else "test"
        acc = history.get(f"{split}_accuracy") or []
        if epochs and acc:
            axes[0].plot(epochs, [a * 100.0 for a in acc], label=f"{tag} ({split})")
        energy = history.get("train_energy") or []
        if epochs and energy:
            axes[1].plot(epochs, energy, label=tag)
            energy_plotted = True
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("PC vs Backprop: Accuracy")
    axes[0].grid(True)
    if any(axes[0].get_legend_handles_labels()[0]):
        axes[0].legend()
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training energy")
    axes[1].set_title("PC energy convergence")
    axes[1].grid(True)
    if energy_plotted:
        axes[1].legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def _bar_label(
    key: Tuple[str, ...], vary_keys: List[str], split_n_params: bool
) -> str:
    mode, dataset, *rest = key
    bits = [f"{mode}/{dataset}"]
    for name, value in zip(vary_keys, rest):
        bits.append(f"{_config_header(name)}={value}")
    if split_n_params:
        bits.append(f"params={rest[len(vary_keys)]}")
    return " ".join(bits)


def plot_time_bars(
    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]],
    out_path: Path,
    vary_keys: List[str] | None = None,
    split_n_params: bool = False,
) -> None:
    vary_keys = list(vary_keys or [])
    labels = []
    means = []
    stds = []
    for key, runs in sorted(grouped.items()):
        labels.append(_bar_label(key, vary_keys, split_n_params))
        mean, std = _mean_std([run.get("train_seconds") for run in runs])
        means.append(mean)
        stds.append(std)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(labels))
    colors = ["tab:blue", "tab:orange"]
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color=[colors[i % len(colors)] for i in range(len(labels))],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Train time (s)")
    ax.set_title("Training time comparison")
    ax.grid(True, axis="y")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze PC-ViT demo runs")
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory containing metrics/ and plots/",
    )
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    metrics_dir = runs_dir / "metrics"
    plot_dir = runs_dir / "plots"
    runs = load_metrics(metrics_dir)
    if not runs:
        print(f"No metrics found in {metrics_dir}. Train with examples/vit_classification_demo.py first.")
        return 1

    table, grouped, vary_keys, split_n_params = comparison_text(runs)
    plot_dir.mkdir(parents=True, exist_ok=True)
    (plot_dir / "comparison_table.txt").write_text(table + "\n")

    histories = load_histories(plot_dir)
    plot_learning_curves(histories, plot_dir / "pc_vs_backprop_comparison.png")
    plot_time_bars(
        grouped,
        plot_dir / "train_time_comparison.png",
        vary_keys,
        split_n_params,
    )

    pc_histories = [
        (tag, hist)
        for tag, hist in histories
        if hist.get("train_energy")
    ]
    if pc_histories:
        plot_learning_curves(pc_histories, plot_dir / "pc_energy_convergence.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
