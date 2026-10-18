# Compact ViT diagnostics

## Problem and scope

The stashed ViT demo added almost a thousand lines of diagnostic/probe machinery
to `examples/vit_classification_demo.py`. It depends on retired trainers and
`NodeState.pre_activation`. Restore useful observations without restoring those
interfaces or mixing experimental sweep runners into the demo.

Keep the implementation in `fabricpc/utils/vit_logger.py`, with a constructor and
one `record(params, epoch, ...)` method. The demo enables it with `--diagnostics`;
`--diagnostic-every` controls epoch frequency and `--diagnostic-batch-size`
controls the fixed training-data probe. Default behavior without logging stays
unchanged. No shared nodes, trainers, energy functionals, or inference code change.
The ViT-specific utility lives inside the installed package so the demo and
pytest do not depend on importing the repository's uninstalled `diagnostics`
namespace. It is not added to the public `fabricpc.utils` exports.

## Chosen design and alternatives

- Reuse the upstream solver's `begin_segment`, `inference_step`, and
  `finalize_state` methods in a scalar-collecting probe. Do not copy any update
  equations or start a new segment at sample boundaries. The alternative
  `make_inference_history` retains full states at every sample; reject that
  memory cost here. The configured demo solvers are sPC and ePC, not schedules.
- Use one label-clamped, identity-dropout probe at initialization and selected
  epochs (always the last epoch). Reject free categorical-target relaxation:
  its unconstrained pseudo-target optimization is not classification evaluation.
- Stream reduced summaries to JSONL and save one compressed final-state snapshot
  per probe, restricted to the first image. Keep a separate compressed copy of
  the fixed input/label/mask batch for reproducibility. Reject full-batch raw
  dumps at every step and repeated inference sweeps because of storage/cost.
- Keep it separate from the optional Aim integration; no new dependencies or
  tracking service are needed. Do not reuse stale-energy per-step summaries or
  add spectrum estimation to a default logger.

## Numerical and resource contracts

Initialize and trace inside one compiled program. Sample at most eleven
states, including step zero and the configured final step. Refresh predictions,
energies, and solver gradients at each sampled state; sPC's cached energy can
precede its last latent update. Under ePC report error-coordinate gradients;
under sPC report the implemented (possibly muPC-preconditioned) latent force.
Neither is mislabeled as the other's derivative.

Record stored error and reconstructed `z_latent - z_mu` separately, node energy,
latent/prediction RMS, drift, and normalized local PC parameter-gradient norm.
Record stable unweighted CE from the head's prediction `aux` logits alongside
clipped CE and the clipping fraction; do not change the training objective.
Head energy remains weighted by the graph's output precision. Nonfinite values
become JSON null with explicit finite flags, not invalid JSON NaN values.
Use scaled RMS/norm reductions so squaring a small but representable signal
does not make the logger itself report a false zero.

Diagnostics run synchronously at epoch boundaries and retain no parameter/state
buffers across training updates. Only one carried state, the initial reference,
transient measurement buffers, and the reduced scalar trace are needed, not
stacked raw histories. A unique diagnostic directory per invocation prevents
different runs from being silently mixed. Logging is
PC-only (sPC/ePC), not a backprop-gradient logger.

## Callers and verification

Only the ViT classification demo calls the logger. Select probe images directly
from the normalized training arrays, without consuming/shuffling the loaders or
changing training RNG keys. The old stash remains untouched.

Use tiny deterministic graph probes to check both solvers, final-step inclusion,
current-state energy, normalization, immutability, bounded snapshots, scheduling,
and strict JSON output. Demo wiring/output tests stub `train`; do not execute
training or download datasets for verification.

## Usage and saved files

Append `--diagnostics --diagnostic-every 5 --diagnostic-batch-size 8` to a
chosen PC demo command. The initial probe compiles before training starts.
Probing adds diagnostic work; timings with diagnostics enabled are not pure
training throughput measurements.

Each invocation prints its unique directory under
`<output-dir>/diagnostics/<run-tag>/probe_*/`. The final metrics JSON also
records that path in `diagnostics_dir`. It contains:

- `metadata.json`: configuration, key, solver/gradient conventions, trace steps.
- `probe_batch.npz`: the fixed input, one-hot label, and identity-mask clamps.
- `trace.jsonl`: one row per sampled inference state, grouped by epoch;
  separately named test metrics come from the demo's feedforward evaluation.
- `state_epoch_*.npz`: first-image final latents, predictions, stored errors,
  and refreshed solver gradients, keyed as `<node>__<field>`.

These snapshots are diagnostic states, not parameter checkpoints. The demo's
existing final model checkpoint remains unchanged. Old multi-run probe scripts
and stashed result archives are not restored or modified.

## Verified checks

```sh
.venv/bin/python -m pytest tests/test_vit_graph.py tests/test_vit_epc.py \
  tests/test_vit_logger.py tests/test_vit_classification_demo.py -q
```

Result: 78 passed. The combined run emits the existing `setup_jax` warning
when tests import the demo after JAX backend initialization. Demo tests replace
the trainer with a stub; logger tests only run tiny fixed-data inference and
gradient calculations. Black and Ruff checks pass on the four changed Python
modules/test modules. No training, dataset downloads, or remote pushes ran.
