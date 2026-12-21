"""PC-ViT image classification: predictive coding vs backpropagation.

Trains ``create_vit_classifier`` on MNIST or CIFAR-10 with either
``train_pcn`` (iterative inference) or ``train_backprop`` (single
forward pass).

Architecture::

    image (NHWC)
      → PatchEmbedding
      → LearnedPositionEmbedding (owns CLS)
      → Pre-LN encoder × L  (bidirectional, no RoPE)
      → ClassTokenReadout
      → Linear head (logits + stable CE)

Default inference uses ``InferenceSGDNormClip`` (mixed Gaussian+CE energy).
Dropout masks are graph inputs injected by ``DropoutAwareLoader``.

Phase 1 selects the highest validation accuracy (lower CE breaks ties), then
scores the selected checkpoint once on test. All methods use feedforward
evaluation, unweighted reporting CE and batch-mean parameter gradients.
Use a separate --output-dir for each hyperparameter sweep.

Usage::

    # PC training on CIFAR-10
    PYTHONPATH=. python examples/vit_classification_demo.py --mode pc --dataset cifar10

    # Backprop baseline on CIFAR-10
    PYTHONPATH=. python examples/vit_classification_demo.py --mode backprop --dataset cifar10

    # Quick MNIST test
    PYTHONPATH=. python examples/vit_classification_demo.py --mode pc --dataset mnist --epochs 5

    # CPU / CI smoke (no dataset download)
    PYTHONPATH=. python examples/vit_classification_demo.py --quick --synthetic

    # PC-ALM: live nonlinear inference with local duals and averaged learning
    PYTHONPATH=. python examples/vit_classification_demo.py --mode pc --dataset mnist \
        --solver local_alm --disable_mupc --eta_infer 0.1 --infer_steps 120 \
        --output_precision 0.1 --dropout_rate 0

    # Matched Phase 1 sweep (Bash). Start with a fresh output directory.
    set -e
    for dataset in mnist cifar10; do
      for seed in 0 1 2; do
        run=(python examples/vit_classification_demo.py --dataset "$dataset"
             --seed "$seed" --split_seed 42 --output-dir runs/phase1
             --depth 4 --embed_dim 32 --num_heads 2 --mlp_dim 64
             --epochs 20 --batch_size 32 --lr 0.001 --dropout_rate 0
             --disable_mupc --output_precision 0.1 --infer_steps 120)
        "${run[@]}" --mode backprop
        "${run[@]}" --mode pc --solver spc --eta_infer 0.001
        "${run[@]}" --mode pc --solver local_alm --eta_infer 0.1
      done
    done
    python diagnostics/analyze_vit_results.py --runs-dir runs/phase1

The PC solvers have equal iteration counts and different step sizes. Their
per-step costs differ. For historical 360-step standard PC, use a separate
output directory. The canonical checkpoint is validation-selected. The _last
checkpoint holds the final epoch. Each history records the 99th percentile of
CE, 15-bin calibration error, and the fraction of true-class probabilities
below the former 1e-7 floor. Monitor these alongside the fixed training probe.
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jax_setup import set_jax_flags_before_importing_jax

set_jax_flags_before_importing_jax()

import jax
import jax.numpy as jnp
import numpy as np
import optax

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fabricpc.core.inference import InferenceSGDNormClip, run_inference
from fabricpc.core.inference_alm import InferenceLocalALM
from fabricpc.core.types import GraphParams, GraphStructure
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training.train import _convert_batch, train_pcn
from fabricpc.training.train_autoregressive import create_dropout_clamps
from fabricpc.training.train_backprop import compute_forward_pass, train_backprop

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "mnist": {
        "image_shape": (28, 28, 1),
        "num_classes": 10,
        "patch_size": 7,  # 28/7 = 4 → N = 16 patches
    },
    "cifar10": {
        "image_shape": (32, 32, 3),
        "num_classes": 10,
        "patch_size": 4,  # 32/4 = 8 → N = 64 patches
    },
}

_MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
_CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

# Data


def _one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    idx = np.asarray(labels).reshape(-1).astype(np.int64)
    return np.eye(num_classes, dtype=np.float32)[idx]


class ImageClassificationLoader:
    """Yield ``(images, labels)`` batches. Compatible with ``_convert_batch``.

    Images are ``(B, H, W, C)`` float32. Labels are ``(B, K)``
    float32 one-hot. Shuffle uses a NumPy RNG so epochs are reproducible
    from ``seed``.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        augment: bool = False,
        crop_pad: int = 4,
    ):
        self.images = np.asarray(images, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        if self.images.ndim != 4:
            raise ValueError(
                f"images must be NHWC (N, H, W, C), got shape {self.images.shape}"
            )
        if self.labels.ndim != 2:
            raise ValueError(
                f"labels must be one-hot (N, K), got shape {self.labels.shape}"
            )
        if self.images.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"images N={self.images.shape[0]} != labels N={self.labels.shape[0]}"
            )
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.augment = bool(augment)
        self.crop_pad = int(crop_pad)
        self._epoch = 0

    def _augment_batch(self, batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Random crop (reflect-pad then crop back) + random horizontal flip.

        Standard CIFAR-style augmentation applied on the fly per training
        batch. ``batch`` is ``(B, H, W, C)`` float32.
        """
        b, h, w, c = batch.shape
        pad = self.crop_pad
        if pad > 0:
            padded = np.pad(
                batch,
                ((0, 0), (pad, pad), (pad, pad), (0, 0)),
                mode="reflect",
            )
            out = np.empty_like(batch)
            top = rng.integers(0, 2 * pad + 1, size=b)
            left = rng.integers(0, 2 * pad + 1, size=b)
            for i in range(b):
                out[i] = padded[i, top[i] : top[i] + h, left[i] : left[i] + w, :]
        else:
            out = batch.copy()
        flip = rng.random(b) < 0.5
        out[flip] = out[flip, :, ::-1, :]
        return out

    def __len__(self) -> int:
        n = int(self.images.shape[0])
        if self.drop_last:
            return n // self.batch_size
        return int(np.ceil(n / self.batch_size))

    def __iter__(self):
        n = int(self.images.shape[0])
        indices = np.arange(n)
        epoch = self._epoch
        self._epoch += 1
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch)
            rng.shuffle(indices)
        if self.drop_last:
            n_keep = (n // self.batch_size) * self.batch_size
            indices = indices[:n_keep]
        aug_rng = np.random.default_rng(self.seed + 100_000 + epoch)
        for start in range(0, len(indices), self.batch_size):
            idx = indices[start : start + self.batch_size]
            images = self.images[idx]
            if self.augment:
                images = self._augment_batch(images, aug_rng)
            yield images, self.labels[idx]


class MaxBatchLoader:
    """Yield at most ``max_batches`` batches from an underlying loader."""

    def __init__(self, loader: Any, max_batches: Optional[int]):
        self.loader = loader
        self.max_batches = max_batches

    def __iter__(self):
        for index, batch in enumerate(self.loader):
            if self.max_batches is not None and index >= self.max_batches:
                break
            yield batch

    def __len__(self) -> int:
        try:
            length = len(self.loader)
        except TypeError:
            return int(self.max_batches or 0)
        if self.max_batches is None:
            return length
        return min(length, int(self.max_batches))


class DropoutAwareLoader:
    """Inject ViT dropout-mask clamps into ``x``/``y`` batches.

    ``create_dropout_clamps`` keys masks by *node* name (Bernoulli inverted
    dropout in train, ones in eval). ``train_pcn`` looks up *task* names in
    the batch dict, so this wrapper rewrites them to ``dropout_*`` task keys.

    When ``dropout_rate`` is 0 (or the graph has no ``dropout_*`` tasks)
    mask generation is skipped and batches pass through unchanged.
    """

    def __init__(
        self,
        loader: Any,
        structure: GraphStructure,
        seed: int,
        training: bool,
    ):
        self.loader = loader
        self.structure = structure
        self.seed = int(seed)
        self.training = bool(training)
        self._dropout_tasks = tuple(
            sorted(key for key in structure.task_map if key.startswith("dropout_"))
        )
        self._dropout_rate = float(structure.config.get("dropout_rate", 0.0))
        self._inject_masks = bool(self._dropout_tasks) and self._dropout_rate > 0.0
        self._node_to_task = {node: task for task, node in structure.task_map.items()}
        self._pass = 0

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        if not self._inject_masks:
            yield from self.loader
            return
        # A new pass (epoch) must not replay the same masks. fold_in keeps
        # the stream deterministic given (seed, pass index).
        rng = jax.random.fold_in(jax.random.PRNGKey(self.seed), self._pass)
        self._pass += 1
        for batch_data in self.loader:
            batch = _convert_batch(batch_data)
            rng, mask_key = jax.random.split(rng)
            node_clamps = create_dropout_clamps(
                self.structure,
                int(batch["x"].shape[0]),
                mask_key,
                self.training,
            )
            for node_name, mask in node_clamps.items():
                batch[self._node_to_task[node_name]] = mask
            yield batch


def make_synthetic_dataset(
    name: str,
    n_train: int = 64,
    n_test: int = 32,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-noise images with the dataset's shape (no download)."""
    if name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset {name!r}")
    spec = DATASET_SPECS[name]
    height, width, channels = spec["image_shape"]
    num_classes = int(spec["num_classes"])
    rng = np.random.default_rng(seed)
    x_train = rng.random((n_train, height, width, channels), dtype=np.float32)
    y_train = _one_hot(rng.integers(0, num_classes, size=n_train), num_classes)
    x_test = rng.random((n_test, height, width, channels), dtype=np.float32)
    y_test = _one_hot(rng.integers(0, num_classes, size=n_test), num_classes)
    return x_train, y_train, x_test, y_test


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    import urllib.request

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} → {dest}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _load_mnist_npz(
    cache_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = _download(_MNIST_NPZ_URL, cache_dir / "mnist.npz")
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def _load_cifar10_batches(
    extract_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def _batch(filename: str) -> Tuple[np.ndarray, np.ndarray]:
        # Official CIFAR-10 batches are protocol-2 pickles. Only files we
        # downloaded or found in the local cache are unpickled.
        with open(extract_dir / filename, "rb") as handle:
            raw = pickle.load(handle, encoding="bytes")
        images = raw[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(raw[b"labels"], dtype=np.int64)
        return images, labels

    train_images, train_labels = [], []
    for index in range(1, 6):
        images, labels = _batch(f"data_batch_{index}")
        train_images.append(images)
        train_labels.append(labels)
    x_train = np.concatenate(train_images, axis=0)
    y_train = np.concatenate(train_labels, axis=0)
    x_test, y_test = _batch("test_batch")
    return x_train, y_train, x_test, y_test


def _load_cifar10_tarball(
    cache_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import tarfile

    extract_dir = cache_dir / "cifar-10-batches-py"
    if not (extract_dir / "test_batch").is_file():
        tar_path = _download(_CIFAR10_URL, cache_dir / "cifar-10-python.tar.gz")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(cache_dir, filter="data")

    return _load_cifar10_batches(extract_dir)


def _load_via_keras(name: str):
    if name == "mnist":
        try:
            from keras.datasets import mnist as keras_mnist
        except ImportError:
            from tensorflow.keras.datasets import mnist as keras_mnist

        return keras_mnist.load_data()
    try:
        from keras.datasets import cifar10 as keras_cifar
    except ImportError:
        from tensorflow.keras.datasets import cifar10 as keras_cifar

    return keras_cifar.load_data()


def load_dataset(
    name: str,
    cache_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST or CIFAR-10 as NHWC float32 in ``[0, 1]`` with one-hot labels.

    Tries local cached batches first, then ``keras.datasets``, then direct download.
    """
    if name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {list(DATASET_SPECS)}")
    spec = DATASET_SPECS[name]
    cache = Path(cache_dir or Path.home() / ".cache" / "fabricpc" / "datasets")

    x_train = y_train = x_test = y_test = None
    if name == "cifar10":
        # Search candidate locations for already-extracted batch files
        candidate_dirs = [
            cache / "cifar-10-batches-py",
            cache,
            Path.home() / ".cache" / "fabricpc" / "datasets" / "cifar-10-batches-py",
            Path.home() / ".keras" / "datasets" / "cifar-10-batches-py",
        ]
        if Path("/kaggle/input").exists():
            for p in Path("/kaggle/input").rglob("test_batch"):
                candidate_dirs.append(p.parent)

        for c_dir in candidate_dirs:
            if (c_dir / "test_batch").is_file():
                try:
                    x_train, y_train, x_test, y_test = _load_cifar10_batches(c_dir)
                    print(f"Loaded {name} directly from local folder: {c_dir}")
                    break
                except Exception as exc:
                    print(f"Failed loading from {c_dir} ({exc})")

        if x_train is None:
            tar_path = cache / "cifar-10-python.tar.gz"
            if tar_path.is_file() and tar_path.stat().st_size > 0:
                try:
                    x_train, y_train, x_test, y_test = _load_cifar10_tarball(cache)
                    print(f"Loaded {name} from local tarball ({tar_path})")
                except Exception as exc:
                    print(f"Failed loading from {tar_path} ({exc})")

    if x_train is None:
        try:
            (x_train, y_train), (x_test, y_test) = _load_via_keras(name)
            print(f"Loaded {name} via keras.datasets")
        except Exception as exc:
            print(f"keras.datasets unavailable ({exc}); using a direct download.")
            if name == "mnist":
                x_train, y_train, x_test, y_test = _load_mnist_npz(cache)
            else:
                x_train, y_train, x_test, y_test = _load_cifar10_tarball(cache)

    x_train = np.asarray(x_train)
    x_test = np.asarray(x_test)
    if x_train.ndim == 3:
        x_train = x_train[..., np.newaxis]
        x_test = x_test[..., np.newaxis]
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    y_train = _one_hot(y_train, spec["num_classes"])
    y_test = _one_hot(y_test, spec["num_classes"])
    return x_train, y_train, x_test, y_test


def split_indices(labels, fraction, seed):
    """Seeded stratified holdout with an exact total, including tiny smoke sets."""
    if not 0 < fraction < 1 or len(labels) < 2:
        raise ValueError("Need at least two examples and 0 < validation_fraction < 1")
    rng = np.random.default_rng(seed)
    classes = labels.argmax(axis=1)
    size = min(len(labels) - 1, max(1, round(len(labels) * fraction)))
    train, val = [], []
    seen = 0
    for label in np.unique(classes):
        indices = rng.permutation(np.flatnonzero(classes == label))
        seen += len(indices)
        take = round(seen * size / len(labels)) - len(val)
        val.extend(indices[:take])
        train.extend(indices[take:])
    return rng.permutation(train), rng.permutation(val)


def channel_stats(images):
    axes = (0, 1, 2)
    mean = images.mean(axis=axes, dtype=np.float64).astype(np.float32)
    std = images.std(axis=axes, dtype=np.float64).astype(np.float32)
    return mean, std + 1e-6


# Evaluation


def classification_metrics(logits, targets):
    """Unweighted metrics on all examples, including the short last batch."""
    logits = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite classification logits")
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    losses = -(targets * log_probs).sum(axis=1)
    confidence = np.exp(log_probs.max(axis=1))
    predicted = logits.argmax(axis=1)
    correct = predicted == targets.argmax(axis=1)
    bins = np.minimum((confidence * 15).astype(int), 14)
    calibration = np.bincount(bins, weights=confidence - correct)
    return {
        "count": len(targets),
        "accuracy": float(correct.mean()),
        "ce": float(losses.mean()),
        "ce_p99": float(np.percentile(losses, 99)),
        "confidence": float(confidence.mean()),
        "largest_class_share": float(np.bincount(predicted).max() / len(targets)),
        "ece15": float(np.abs(calibration).sum() / len(targets)),
        "below_clip_fraction": float((losses > -np.log(1e-7)).mean()),
        "logit_rms": float(np.sqrt(np.mean(logits**2))),
    }


def evaluate_logits(predict, params, loader):
    logits, targets = [], []
    for data in loader:
        batch = _convert_batch(data)
        targets.append(np.asarray(batch.pop("y")))
        logits.append(np.asarray(predict(params, batch)))
    if not logits:
        raise ValueError("Empty evaluation loader")
    return classification_metrics(np.concatenate(logits), np.concatenate(targets))


def evaluate_pcn_classification(
    params: GraphParams,
    structure: GraphStructure,
    test_loader: Iterable,
    rng_key: jax.Array,
) -> Dict[str, float]:
    """Inference-only classification accuracy (and mean energy).

    Clamps images on ``image_input`` and any ``dropout_*`` mask tasks.
    Does **not** clamp ``classifier_head`` / ``y`` — PC inference settles
    the unclamped head, then we read ``z_mu`` (softmax probabilities;
    argmax-equivalent to logits).
    """
    y_node = structure.task_map["y"]

    def step(params_obj, batch, key):
        batch_size = batch["x"].shape[0]
        clamps = {}
        for task_name, task_value in batch.items():
            if task_name in structure.task_map and task_name != "y":
                clamps[structure.task_map[task_name]] = task_value
        state = initialize_graph_state(
            structure, batch_size, key, clamps=clamps, params=params_obj
        )
        final_state = run_inference(params_obj, state, clamps, structure)
        energy = jnp.array(0.0)
        for node_name, node in structure.nodes.items():
            if node.node_info.in_degree > 0:
                energy = energy + jnp.sum(final_state.nodes[node_name].energy)
        predictions = final_state.nodes[y_node].z_mu
        pred_labels = jnp.argmax(predictions, axis=-1)
        true_labels = jnp.argmax(batch["y"], axis=-1)
        correct = jnp.sum(pred_labels == true_labels)
        return energy / batch_size, correct, batch_size

    jit_step = jax.jit(step)

    total_energy = 0.0
    total_correct = 0
    total_samples = 0
    for batch_idx, batch_data in enumerate(test_loader):
        batch = _convert_batch(batch_data)
        avg_energy, correct, batch_size = jit_step(
            params, batch, jax.random.fold_in(rng_key, batch_idx)
        )
        total_energy += float(avg_energy) * int(batch_size)
        total_correct += int(correct)
        total_samples += int(batch_size)

    if total_samples == 0:
        return {"energy": 0.0, "accuracy": 0.0}
    return {
        "energy": total_energy / total_samples,
        "accuracy": total_correct / total_samples,
    }


def count_params(params: GraphParams) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def wrap_loaders(
    train_loader: Any,
    test_loader: Any,
    structure: GraphStructure,
    seed: int,
    max_train_batches: Optional[int],
    max_test_batches: Optional[int],
) -> Tuple[Any, Any]:
    train = MaxBatchLoader(train_loader, max_train_batches)
    test = MaxBatchLoader(test_loader, max_test_batches)
    train = DropoutAwareLoader(train, structure, seed=seed, training=True)
    test = DropoutAwareLoader(test, structure, seed=seed + 1, training=False)
    return train, test


def plot_curves(history: Dict[str, Any], path: str, tag: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(tag)
    for ax, field in zip(axes, ("accuracy", "ce", "confidence")):
        for split in ("train_probe", "validation"):
            ax.plot(history["epochs"], history[f"{split}_{field}"], label=split)
        ax.axvline(history["best_epoch"], color="grey", linestyle=":")
        ax.set(xlabel="Epoch", ylabel=field.upper() if field == "ce" else field)
        ax.grid(True)
    axes[0].legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(value) for value in obj]
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        array = np.asarray(obj)
        if array.shape == ():
            return jsonable(array.item())
        return [jsonable(value) for value in array.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def save_checkpoint_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle)
    temporary.replace(path)


# CLI


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="PC-ViT vs backprop on MNIST / CIFAR-10"
    )
    parser.add_argument(
        "--mode",
        choices=("pc", "backprop"),
        default="pc",
        help="Training algorithm (default: pc)",
    )
    parser.add_argument(
        "--dataset",
        choices=("mnist", "cifar10"),
        default="cifar10",
        help="Image dataset (default: cifar10)",
    )
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--mlp_dim", type=int, default=256)
    parser.add_argument(
        "--patch_size",
        type=int,
        default=None,
        help="Square patch side. Default: the dataset spec (MNIST 7, CIFAR-10 4)",
    )
    parser.add_argument(
        "--ln_eps",
        type=float,
        default=1e-6,
        help="LayerNorm epsilon for encoder norms and the CLS readout (Flax default)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4)",
    )
    parser.add_argument(
        "--eta_infer",
        type=float,
        default=1e-3,
        help="Latent step size (spc: 1e-3; local_alm: 0.1 in the tested ViT recipe)",
    )
    parser.add_argument("--infer_steps", type=int, default=20)
    parser.add_argument(
        "--solver",
        choices=("spc", "local_alm"),
        default="spc",
        help="Standard PC or local PC-ALM. PC-ALM requires --disable_mupc.",
    )
    parser.add_argument("--dual_rate", type=float, default=0.5)
    parser.add_argument("--alm_penalty", type=float, default=1.0)
    parser.add_argument("--alm_learning_average", type=float, default=0.5)
    parser.add_argument(
        "--max_abs_batch_energy",
        type=float,
        default=None,
        help="Optional diagnostic abort threshold; saves the preceding model and batch",
    )
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Random crop + horizontal flip on the training set",
    )
    parser.add_argument(
        "--warmup_frac",
        type=float,
        default=0.0,
        help="Fraction of total steps for linear LR warmup (e.g. 0.1)",
    )
    parser.add_argument("--gaussian_precision", type=float, default=1.0)
    parser.add_argument(
        "--output_precision",
        type=float,
        default=1.0,
        help="Classifier CE multiplier; the tested PC-ALM recipe uses 0.1.",
    )
    parser.add_argument(
        "--disable_mupc",
        action="store_true",
        help="Turn off muPC variance scaling. Required for local_alm so its "
        "local derivatives match the stated augmented energy.",
    )
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max_norm",
        type=float,
        default=5.0,
        help="InferenceSGDNormClip per-node grad clip",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="runs",
        help="Root for metrics/, checkpoints/, plots/",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="1 epoch, a couple of batches — pipeline check",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Random NHWC images instead of downloading MNIST/CIFAR-10",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Cache directory for dataset downloads",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.max_abs_batch_energy is not None and (
        not np.isfinite(args.max_abs_batch_energy) or args.max_abs_batch_energy <= 0
    ):
        raise ValueError("max_abs_batch_energy must be finite and positive")
    if (
        args.epochs < 1
        or args.batch_size < 1
        or any(
            cap is not None and cap < 1
            for cap in (args.max_train_batches, args.max_test_batches)
        )
    ):
        raise ValueError("Epochs, batch size and batch caps must be positive")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    use_pc = args.mode == "pc"
    if args.solver != "spc":
        if not use_pc:
            raise ValueError("PC-ALM requires --mode pc")
        if not args.disable_mupc:
            raise ValueError("PC-ALM requires --disable_mupc")
    spec = DATASET_SPECS[args.dataset]
    patch_size = int(
        args.patch_size if args.patch_size is not None else spec["patch_size"]
    )

    n_devices = jax.device_count()
    if use_pc and args.batch_size % n_devices != 0:
        raise ValueError(
            f"--batch_size ({args.batch_size}) must be divisible by "
            f"n_devices ({n_devices})"
        )

    max_train_batches = args.max_train_batches
    max_test_batches = args.max_test_batches
    if args.quick:
        args.epochs = min(int(args.epochs), 1)
        if max_train_batches is None:
            max_train_batches = 2
        if max_test_batches is None:
            max_test_batches = 1

    print(
        f"{args.mode} mode: {n_devices} device(s) {jax.devices()} | "
        f"dataset={args.dataset} image_shape={spec['image_shape']} "
        f"P={patch_size}"
    )

    if args.synthetic:
        n_fit = args.batch_size * (max_train_batches or 2)
        n_train = max(n_fit + 1, int(np.ceil(n_fit / (1 - args.validation_fraction))))
        n_test = max(args.batch_size * (max_test_batches or 1), args.batch_size)
        x_train, y_train, x_test, y_test = make_synthetic_dataset(
            args.dataset, n_train=n_train, n_test=n_test, seed=args.split_seed
        )
        print(f"Synthetic {args.dataset}: train {x_train.shape} test {x_test.shape}")
    else:
        x_train, y_train, x_test, y_test = load_dataset(
            args.dataset, cache_dir=args.data_dir
        )
        print(f"Loaded {args.dataset}: train {x_train.shape} test {x_test.shape}")

    fit_idx, val_idx = split_indices(y_train, args.validation_fraction, args.split_seed)
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    x_train, y_train = x_train[fit_idx], y_train[fit_idx]
    mean, std = channel_stats(x_train)
    for images in (x_train, x_val, x_test):
        images -= mean
        images /= std

    train_loader = ImageClassificationLoader(
        x_train,
        y_train,
        args.batch_size,
        shuffle=True,
        seed=args.seed,
        augment=args.augment and not args.synthetic,
    )
    test_loader = ImageClassificationLoader(
        x_test, y_test, args.batch_size, shuffle=False, drop_last=False
    )
    if len(train_loader) == 0:
        raise ValueError(
            f"Not enough train samples ({x_train.shape[0]}) for "
            f"batch_size={args.batch_size}"
        )

    if args.solver == "spc":
        inference = InferenceSGDNormClip(
            eta_infer=args.eta_infer,
            infer_steps=args.infer_steps,
            max_norm=args.max_norm,
            latent_decay=0.0,
        )
    else:
        inference = InferenceLocalALM(
            eta_infer=args.eta_infer,
            infer_steps=args.infer_steps,
            dual_rate=args.dual_rate,
            penalty=args.alm_penalty,
            learning_average=args.alm_learning_average,
        )
    structure = create_vit_classifier(
        image_shape=spec["image_shape"],
        patch_size=patch_size,
        num_classes=int(spec["num_classes"]),
        depth=args.depth,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        mlp_dim=args.mlp_dim,
        inference=inference,
        dropout_rate=args.dropout_rate,
        ln_eps=args.ln_eps,
        gaussian_precision=args.gaussian_precision,
        output_precision=args.output_precision,
        use_mupc=not args.disable_mupc,
        logits_head=True,
        mean_parameter_gradients=True,
    )
    train_loader, test_loader = wrap_loaders(
        train_loader,
        test_loader,
        structure,
        seed=args.seed,
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )

    def evaluation_loader(x, y):
        loader = ImageClassificationLoader(
            x, y, args.batch_size, shuffle=False, drop_last=False
        )
        return DropoutAwareLoader(
            loader, structure, seed=args.split_seed, training=False
        )

    val_loader = evaluation_loader(x_val, y_val)
    # Fixed, unaugmented training subset for detecting train/validation divergence.
    probe_size = min(1024, len(x_train))
    probe_loader = evaluation_loader(x_train[:probe_size], y_train[:probe_size])
    master_key = jax.random.PRNGKey(args.seed)
    graph_key, train_key, eval_key = jax.random.split(master_key, 3)
    params = initialize_params(structure, graph_key)
    n_params = count_params(params)
    print(
        f"PC-ViT: {len(structure.nodes)} nodes, {n_params:,} params, "
        f"depth={args.depth}, dropout={args.dropout_rate}"
    )

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = int(args.warmup_frac * total_steps)
    if warmup_steps > 0:
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=args.lr,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=args.lr * 0.01,
        )
    else:
        schedule = optax.cosine_decay_schedule(
            init_value=args.lr,
            decay_steps=total_steps,
            alpha=0.01,
        )
    optimizer = optax.adamw(schedule, weight_decay=args.weight_decay)
    train_config = {"num_epochs": args.epochs, "loss_type": "cross_entropy"}

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = _REPO_ROOT / output_dir
    metrics_dir = output_dir / "metrics"
    ckpt_dir = output_dir / "checkpoints"
    plot_dir = output_dir / "plots"
    for directory in (metrics_dir, ckpt_dir, plot_dir):
        directory.mkdir(parents=True, exist_ok=True)

    tag = f"{args.mode}_{args.dataset}_seed{args.seed}"
    if use_pc and args.solver != "spc":
        tag = f"pc_{args.solver}_{args.dataset}_seed{args.seed}"
    split_file = metrics_dir / f"split_{tag}.npz"
    if (
        split_file.exists()
        or (ckpt_dir / f"ckpt_{tag}.pkl").exists()
        or (metrics_dir / f"metrics_{tag}.json").exists()
        or (ckpt_dir / f"ckpt_{tag}_last.pkl").exists()
    ):
        raise FileExistsError(f"Run {tag} exists. Choose a fresh --output-dir.")
    with split_file.open("xb") as handle:
        np.savez(handle, train=fit_idx, validation=val_idx, mean=mean, std=std)
    config_record = {
        "seed": args.seed,
        "split_seed": args.split_seed,
        "validation_fraction": args.validation_fraction,
        "train_count": len(fit_idx),
        "validation_count": len(val_idx),
        "train_probe_count": probe_size,
        "test_available": len(y_test),
        "max_train_batches": max_train_batches,
        "max_test_batches": max_test_batches,
        "selection": "max_validation_accuracy_then_min_ce_then_earliest",
        "evaluation": "feedforward",
        "logits_head": True,
        "mean_parameter_gradients": True,
        "numpy_version": np.__version__,
        "optax_version": optax.__version__,
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "mode": args.mode,
        "solver": args.solver if use_pc else None,
        "inference_config": dict(inference.config) if use_pc else None,
        "dataset": args.dataset,
        "depth": args.depth,
        "embed_dim": args.embed_dim,
        "num_heads": args.num_heads,
        "mlp_dim": args.mlp_dim,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "eta_infer": args.eta_infer,
        "infer_steps": args.infer_steps,
        "dropout_rate": args.dropout_rate,
        "augment": bool(args.augment),
        "warmup_frac": args.warmup_frac,
        "gaussian_precision": args.gaussian_precision,
        "output_precision": args.output_precision,
        "use_mupc": not args.disable_mupc,
        "max_norm": args.max_norm,
        "patch_size": patch_size,
        "ln_eps": args.ln_eps,
        "image_shape": list(spec["image_shape"]),
        "weight_decay": args.weight_decay,
        "n_devices": n_devices,
        "synthetic": bool(args.synthetic),
        "quick": bool(args.quick),
        "max_abs_batch_energy": args.max_abs_batch_energy,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
    }

    def save_failure(epoch_idx, batch_idx, last_params, last_os, batch, key, graph):
        path = ckpt_dir / f"failure_{tag}.pkl"
        save_checkpoint_atomic(
            path,
            {
                "params": jax.device_get(last_params),
                "optimizer_state": jax.device_get(last_os),
                "batch": jax.device_get(batch),
                "rng_key": jax.device_get(key),
                "epoch": epoch_idx + 1,
                "batch_index": batch_idx + 1,
                "config": config_record,
                "state": "before_rejected_batch",
            },
        )
        print(f"Saved last finite state and offending batch to {path}", flush=True)

    if use_pc:
        train_config["nonfinite_callback"] = save_failure
        train_config["max_abs_batch_energy"] = args.max_abs_batch_energy

    train_energy_hist: list = []
    train_loss_hist: list = []
    history_file = plot_dir / f"history_{tag}.json"
    ckpt_file = ckpt_dir / f"ckpt_{tag}.pkl"
    history = {
        "epochs": [],
        "train_energy": train_energy_hist,
        "train_loss": train_loss_hist,
    }
    best_score = (-np.inf, -np.inf)

    @jax.jit
    def predict(weights, inputs):
        state = compute_forward_pass(weights, structure, inputs, eval_key)
        return state.nodes[structure.task_map["y"]].z_mu

    batch_values: list = []
    start = time.time()

    def iter_callback(epoch_idx, batch_idx, value):
        batch_values.append(float(value))
        if args.verbose and (batch_idx + 1) % 20 == 0:
            kind = "Energy" if use_pc else "Loss"
            print(
                f"Epoch {epoch_idx + 1} | Batch {batch_idx + 1} | "
                f"{kind}: {float(value):.4f}"
            )
        return value

    def epoch_callback(epoch_idx, cb_params, cb_structure, cb_config, cb_rng):
        nonlocal best_score
        avg = float(sum(batch_values) / len(batch_values)) if batch_values else 0.0
        batch_values.clear()
        # Save before evaluation too: an evaluation failure must not lose an epoch.
        epoch_path = ckpt_dir / f"ckpt_{tag}_epoch{epoch_idx + 1:03d}.pkl"
        payload = {
            "params": jax.device_get(cb_params),
            "config": config_record,
            "epoch": epoch_idx + 1,
            "optimizer_state_included": False,
        }
        save_checkpoint_atomic(epoch_path, payload)
        save_checkpoint_atomic(ckpt_dir / f"ckpt_{tag}_last.pkl", payload)
        if use_pc:
            train_energy_hist.append(avg)
        else:
            train_loss_hist.append(avg)

        probe = evaluate_logits(predict, cb_params, probe_loader)
        val = evaluate_logits(predict, cb_params, val_loader)
        history["epochs"].append(epoch_idx + 1)
        for split, metrics in (("train_probe", probe), ("validation", val)):
            for field, value in metrics.items():
                history.setdefault(f"{split}_{field}", []).append(value)
        score = (val["accuracy"], -val["ce"])
        if score > best_score:
            best_score = score
            history["best_epoch"] = epoch_idx + 1
            save_checkpoint_atomic(ckpt_file, {**payload, "validation": val})
        history_file.write_text(json.dumps(jsonable(history), indent=2))
        print(
            f"  [epoch {epoch_idx + 1}/{args.epochs}] "
            f"train_probe_acc={probe['accuracy']:.2%} train_probe_ce={probe['ce']:.4f} "
            f"val_acc={val['accuracy']:.2%} val_ce={val['ce']:.4f} "
            f"val_conf={val['confidence']:.2%} val_ece={val['ece15']:.4f} "
            f"best_epoch={history['best_epoch']} wall={time.time() - start:.1f}s",
            flush=True,
        )
        return val["accuracy"]

    if use_pc:
        train_pcn(
            params,
            structure,
            train_loader,
            optimizer,
            train_config,
            train_key,
            verbose=args.verbose,
            use_tqdm=True,
            iter_callback=iter_callback,
            epoch_callback=epoch_callback,
        )
    else:
        train_backprop(
            params,
            structure,
            train_loader,
            optimizer,
            train_config,
            train_key,
            verbose=args.verbose,
            iter_callback=iter_callback,
            epoch_callback=epoch_callback,
        )

    train_seconds = time.time() - start
    print(f"Training completed in {train_seconds:.1f}s")

    with ckpt_file.open("rb") as handle:
        selected = pickle.load(handle)
    test = evaluate_logits(predict, selected["params"], test_loader)
    print(
        f"Selected epoch {selected['epoch']} | test n={test['count']}/{len(y_test)} "
        f"accuracy={test['accuracy']:.2%} CE={test['ce']:.4f}"
    )
    plot_curves(history, str(plot_dir / f"curves_{tag}.png"), tag)

    final_metrics = {
        "mode": args.mode,
        "dataset": args.dataset,
        "seed": args.seed,
        "n_params": n_params,
        "train_seconds": train_seconds,
        "final_train_energy": train_energy_hist[-1] if train_energy_hist else None,
        "final_train_loss": train_loss_hist[-1] if train_loss_hist else None,
        "best_epoch": selected["epoch"],
        "validation": selected["validation"],
        "test_accuracy": test["accuracy"],
        "test": test,
        "full_test": test["count"] == len(y_test),
        "config": config_record,
    }
    metrics_file = metrics_dir / f"metrics_{tag}.json"
    with open(metrics_file, "w") as handle:
        json.dump(jsonable(final_metrics), handle, indent=2)
    print(f"Saved metrics to {metrics_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
