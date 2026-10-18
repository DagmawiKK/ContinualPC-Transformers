"""PC-ViT image classification: predictive coding vs backpropagation.

Trains ``create_vit_classifier`` on MNIST or CIFAR-10 with the unified
``train(..., algorithm="pc"|"backprop")`` interface.

Architecture::

    image (NHWC)
      → PatchEmbedding
      → LearnedPositionEmbedding (owns CLS)
      → Pre-LN encoder × L  (bidirectional, no RoPE)
      → ClassTokenReadout
      → Linear head (Softmax + CE)

PC uses ``InferenceSGDNormClip`` by default, or ``--solver epc`` for
error-coordinate inference. The ePC rate needs separate tuning; a stable sPC
rate need not be stable for ePC. Evaluation is always feedforward: it never
optimizes an unconstrained categorical target.
Dropout masks are graph inputs injected by ``DropoutAwareLoader``.
``--diagnostics`` adds a small fixed-data PC probe, recording energy, latents,
and gradients under ``<output-dir>/diagnostics/`` without changing training.

Usage::

    # PC training on CIFAR-10
    PYTHONPATH=. python examples/vit_classification_demo.py --mode pc --dataset cifar10

    # Backprop baseline on CIFAR-10
    PYTHONPATH=. python examples/vit_classification_demo.py --mode backprop --dataset cifar10

    # Quick MNIST test
    PYTHONPATH=. python examples/vit_classification_demo.py --mode pc --dataset mnist --epochs 5

    # CPU / CI smoke (no dataset download)
    PYTHONPATH=. python examples/vit_classification_demo.py --quick --synthetic

    # Multi-seed sweep
    for s in 0 1 2; do
      PYTHONPATH=. python examples/vit_classification_demo.py --mode pc --seed $s
      PYTHONPATH=. python examples/vit_classification_demo.py --mode backprop --seed $s
    done
"""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from fabricpc import setup_jax

import jax
import jax.numpy as jnp
import numpy as np
import optax

import matplotlib

from fabricpc.core.inference import InferenceSGDNormClip
from fabricpc.core.inference_epc import EPCInference
from fabricpc.core.types import GraphParams, GraphStructure
from fabricpc.graph_initialization import initialize_params
from fabricpc.nodes.vit import create_vit_classifier
from fabricpc.training import EpochContext, IterContext, convert_batch, evaluate, train
from fabricpc.training.metrics import default_metrics
from fabricpc.utils.helpers import create_dropout_clamps

setup_jax()
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 -- select headless backend first

_REPO_ROOT = Path(__file__).resolve().parents[1]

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
    """Yield ``(images, labels)`` batches. Compatible with ``convert_batch``.

    Images are ``(B, H, W, C)`` float32 in ``[0, 1]``. Labels are ``(B, K)``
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
    dropout in train, ones in eval). The unified trainer looks up *task* names in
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
        rates = structure.config.get("dropout_rates", {})
        self._inject_masks = any(
            float(rates.get(task, self._dropout_rate)) > 0.0
            for task in self._dropout_tasks
        )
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
            batch = convert_batch(batch_data)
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

    # Per-channel standardization using train statistics. Zero-mean/unit-var
    # inputs matter for both backprop and PC (the Gaussian stem energy assumes
    # a well-scaled target). Stats are computed on train and applied to both.
    mean = x_train.mean(axis=(0, 1, 2), keepdims=True)
    std = x_train.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    y_train = _one_hot(y_train, spec["num_classes"])
    y_test = _one_hot(y_test, spec["num_classes"])
    return x_train, y_train, x_test, y_test


# Evaluation


def evaluate_pcn_classification(
    params: GraphParams,
    structure: GraphStructure,
    test_loader: Iterable,
    rng_key: jax.Array,
) -> Dict[str, float]:
    """Feedforward classification metrics for either training algorithm.

    Images/masks are clamped, labels are used only for scoring predictions.
    ``algorithm="backprop"`` selects the evaluator's feedforward path, not
    weight learning. Running a positive-step solve with a free CE target
    would instead optimize unconstrained pseudo-labels. Include internal
    energy separately from the label-scored ``target_energy``.
    """
    return evaluate(
        params,
        structure,
        test_loader,
        {},
        rng_key,
        algorithm="backprop",
        metrics=default_metrics(structure, "pc"),
    )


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
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = history["epochs"]
    axes[0].plot(epochs, [acc * 100.0 for acc in history["test_accuracy"]], "o-")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title(f"Test accuracy ({tag})")
    axes[0].grid(True)

    if history.get("train_energy"):
        axes[1].plot(epochs, history["train_energy"], "s--", color="tab:red")
        axes[1].set_ylabel("Train energy")
        axes[1].set_title("PC train energy")
    elif history.get("train_loss"):
        axes[1].plot(epochs, history["train_loss"], "s--", color="tab:orange")
        axes[1].set_ylabel("Train loss")
        axes[1].set_title("Backprop train loss")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True)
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
        help="PC inference step size (sanity tests: ~1e-3, not 0.02)",
    )
    parser.add_argument("--infer_steps", type=int, default=20)
    parser.add_argument(
        "--solver",
        choices=("spc", "epc"),
        default="spc",
        help="PC solver: clipped state updates (spc) or error updates (epc). "
        "ePC does not use --max_norm; tune --eta_infer separately.",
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
        help="Multiplier on the classifier-head CE energy. Raise it (e.g. 5, "
        "10, 20) to amplify the discriminative signal vs. internal Gaussian "
        "layer-energies.",
    )
    parser.add_argument(
        "--disable_mupc",
        action="store_true",
        help="Turn off muPC variance scaling (scaling=None). The ViT already "
        "has LayerNorms; muPC can crush the residual stream and starve the "
        "top-down error at depth.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max_norm",
        type=float,
        default=5.0,
        help="InferenceSGDNormClip per-node grad clip",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Save fixed-batch, label-clamped PC traces and bounded latent snapshots",
    )
    parser.add_argument(
        "--diagnostic-every",
        type=int,
        default=1,
        metavar="EPOCHS",
        help="Probe every N epochs (default: 1); initialization and final epoch always recorded",
    )
    parser.add_argument(
        "--diagnostic-batch-size",
        type=int,
        default=8,
        metavar="N",
        help="Fixed training-subset size (default: 8); raw snapshots keep one image",
    )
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
    args = parser.parse_args(argv)
    if args.mode == "backprop" and args.solver != "spc":
        parser.error("--solver epc requires --mode pc")
    if args.diagnostics and args.mode != "pc":
        parser.error("--diagnostics records PC inference; use --mode pc")
    if args.diagnostic_every < 1 or args.diagnostic_batch_size < 1:
        parser.error("diagnostic frequency and batch size must be positive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    use_pc = args.mode == "pc"
    spec = DATASET_SPECS[args.dataset]
    patch_size = int(
        args.patch_size if args.patch_size is not None else spec["patch_size"]
    )

    n_devices = jax.device_count()
    if args.batch_size % n_devices != 0:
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
        f"P={patch_size} solver={args.solver if use_pc else 'none'} | "
        "evaluation=feedforward"
    )

    if args.synthetic:
        n_train = max(args.batch_size * (max_train_batches or 2), args.batch_size)
        n_test = max(args.batch_size * (max_test_batches or 1), args.batch_size)
        x_train, y_train, x_test, y_test = make_synthetic_dataset(
            args.dataset, n_train=n_train, n_test=n_test, seed=args.seed
        )
        print(f"Synthetic {args.dataset}: train {x_train.shape} test {x_test.shape}")
    else:
        x_train, y_train, x_test, y_test = load_dataset(
            args.dataset, cache_dir=args.data_dir
        )
        print(f"Loaded {args.dataset}: train {x_train.shape} test {x_test.shape}")

    train_loader = ImageClassificationLoader(
        x_train,
        y_train,
        args.batch_size,
        shuffle=True,
        seed=args.seed,
        augment=args.augment and not args.synthetic,
    )
    test_loader = ImageClassificationLoader(
        x_test, y_test, args.batch_size, shuffle=False, seed=args.seed
    )
    if len(train_loader) == 0:
        raise ValueError(
            f"Not enough train samples ({x_train.shape[0]}) for "
            f"batch_size={args.batch_size}"
        )

    if args.solver == "epc":
        inference = EPCInference(
            eta_infer=args.eta_infer, infer_steps=args.infer_steps, latent_decay=0.0
        )
    else:
        inference = InferenceSGDNormClip(
            eta_infer=args.eta_infer,
            infer_steps=args.infer_steps,
            max_norm=args.max_norm,
            latent_decay=0.0,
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
    )
    train_loader, test_loader = wrap_loaders(
        train_loader,
        test_loader,
        structure,
        seed=args.seed,
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )

    master_key = jax.random.PRNGKey(args.seed)
    graph_key, train_key, eval_key = jax.random.split(master_key, 3)
    params = initialize_params(structure, graph_key)
    n_params = count_params(params)
    print(
        f"PC-ViT: {len(structure.nodes)} nodes, {n_params:,} params, "
        f"depth={args.depth}, dropout={args.dropout_rate}"
    )

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = _REPO_ROOT / output_dir
    mode_tag = "pc_epc" if use_pc and args.solver == "epc" else args.mode
    tag = f"{mode_tag}_{args.dataset}_seed{args.seed}"
    logger = None
    if args.diagnostics:
        from fabricpc.utils.vit_logger import ViTLogger

        count = min(args.diagnostic_batch_size, len(x_train))
        logger = ViTLogger(
            structure,
            output_dir / "diagnostics" / tag,
            (x_train[:count], y_train[:count]),
            jax.random.fold_in(eval_key, 1),
            every=args.diagnostic_every,
            metadata=vars(args),
        )
        logger.record(params, 0)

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
    train_config = {"num_epochs": args.epochs}

    train_energy_hist: list = []
    train_loss_hist: list = []
    test_acc_hist: list = []
    start = time.time()

    def iter_callback(ctx: IterContext):
        value = ctx.metrics["energy"]
        if (ctx.batch_idx + 1) % 20 == 0:
            kind = "Energy" if use_pc else "Loss"
            print(
                f"Epoch {ctx.epoch_idx + 1} | Batch {ctx.batch_idx + 1} | "
                f"{kind}: {float(value):.4f}"
            )
        return value

    def epoch_callback(ctx: EpochContext):
        avg = float(ctx.metrics["energy"])
        if use_pc:
            train_energy_hist.append(avg)
        else:
            train_loss_hist.append(avg)

        metrics = evaluate_pcn_classification(
            ctx.params, ctx.structure, test_loader, eval_key
        )
        acc = float(metrics["accuracy"])
        test_acc_hist.append(acc)
        elapsed = time.time() - start
        train_tag = "energy" if use_pc else "loss"
        print(
            f"  [epoch {ctx.epoch_idx + 1}/{args.epochs}] train_{train_tag}={avg:.4f}  "
            f"test_acc={acc * 100:.2f}%  wall={elapsed:.1f}s"
        )
        if logger is not None:
            logger.record(
                ctx.params,
                ctx.epoch_idx + 1,
                final=ctx.epoch_idx + 1 == args.epochs,
                test_metrics=metrics,
            )
        return acc

    mesh = jax.make_mesh((n_devices,), ("data",)) if n_devices > 1 else None
    result = train(
        params,
        structure,
        train_loader,
        optimizer,
        train_config,
        train_key,
        algorithm=args.mode,
        mesh=mesh,
        verbose=True,
        iter_callback=iter_callback if args.verbose else None,
        epoch_callback=epoch_callback,
    )
    trained_params = result.params

    train_seconds = time.time() - start
    print(f"Training completed in {train_seconds:.1f}s")

    if test_acc_hist:
        final_acc = test_acc_hist[-1]
    else:
        final_acc = float(
            evaluate_pcn_classification(
                trained_params, structure, test_loader, eval_key
            )["accuracy"]
        )
    print(f"Test accuracy: {final_acc * 100:.2f}%")

    metrics_dir = output_dir / "metrics"
    ckpt_dir = output_dir / "checkpoints"
    plot_dir = output_dir / "plots"
    for directory in (metrics_dir, ckpt_dir, plot_dir):
        directory.mkdir(parents=True, exist_ok=True)

    config_record = {
        "mode": args.mode,
        "solver": args.solver if use_pc else None,
        "evaluation": "feedforward",
        "seed": args.seed,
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
        "max_norm": args.max_norm if use_pc and args.solver == "spc" else None,
        "patch_size": patch_size,
        "ln_eps": args.ln_eps,
        "image_shape": list(spec["image_shape"]),
        "weight_decay": args.weight_decay,
        "n_devices": n_devices,
        "synthetic": bool(args.synthetic),
        "quick": bool(args.quick),
    }

    ckpt_file = ckpt_dir / f"ckpt_{tag}.pkl"
    with open(ckpt_file, "wb") as handle:
        pickle.dump(
            {
                "params": jax.device_get(trained_params),
                "config": config_record,
            },
            handle,
        )
    print(f"Saved checkpoint to {ckpt_file}")

    n_hist = len(test_acc_hist)
    history = {
        "epochs": list(range(1, n_hist + 1)),
        "test_accuracy": test_acc_hist,
        "train_energy": train_energy_hist if use_pc else [],
        "train_loss": train_loss_hist if not use_pc else [],
    }
    history_file = plot_dir / f"history_{tag}.json"
    with open(history_file, "w") as handle:
        json.dump(jsonable(history), handle, indent=2)

    plot_path = plot_dir / f"curves_{tag}.png"
    if n_hist:
        plot_curves(history, str(plot_path), tag)
        print(f"Saved curves to {plot_path}")

    final_metrics = {
        "mode": args.mode,
        "diagnostics_dir": str(logger.path) if logger is not None else None,
        "dataset": args.dataset,
        "seed": args.seed,
        "n_params": n_params,
        "train_seconds": train_seconds,
        "final_train_energy": train_energy_hist[-1] if train_energy_hist else None,
        "final_train_loss": train_loss_hist[-1] if train_loss_hist else None,
        "test_accuracy": float(final_acc),
        "config": config_record,
    }
    metrics_file = metrics_dir / f"metrics_{tag}.json"
    with open(metrics_file, "w") as handle:
        json.dump(jsonable(final_metrics), handle, indent=2)
    print(f"Saved metrics to {metrics_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
