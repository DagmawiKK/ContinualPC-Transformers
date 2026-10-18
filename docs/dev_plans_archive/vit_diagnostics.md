# Compact ViT diagnostics

## Problem and scope

The stashed ViT demo added almost a thousand lines of diagnostic/probe machinery
to `examples/vit_classification_demo.py`. It depends on retired trainers and
`NodeState.pre_activation`. Restore useful observations without restoring those
interfaces or mixing experimental sweep runners into the demo.

Keep the implementation in `diagnostics/vit_logger.py`, with a constructor and
one `record(params, epoch, ...)` method. The demo enables it with `--diagnostics`;
`--diagnostic-every` controls epoch frequency and `--diagnostic-batch-size`
controls the fixed training-data probe. Default behavior without logging stays
unchanged. No shared nodes, trainers, energy functionals, or inference code change.

## Chosen design and alternatives

- Reuse upstream `make_inference_history` for sPC/ePC segment semantics. Reject
  a copied inference loop: it would introduce another implementation to maintain.
- Use one label-clamped, identity-dropout probe at initialization and selected
  epochs (always the last epoch). Reject free categorical-target relaxation:
  its unconstrained pseudo-target optimization is not classification evaluation.
- Stream reduced summaries to JSONL and save one compressed final-state snapshot
  per probe, restricted to the first image. Keep a separate compressed copy of
  the fixed input/label/mask batch for reproducibility. Reject full-batch raw
  dumps at every step and repeated inference sweeps because of storage/cost.
- Keep it separate from the optional Aim integration; no new dependencies or
  tracking service are needed. Reuse its history function, not its stale-energy
  per-step summary. Do not add spectrum estimation to a default logger.

## Numerical and resource contracts

Initialize and trace inside one compiled program. Sample at most eleven
intervals, including step zero and the configured final step. Refresh predictions,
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

Diagnostics run synchronously at epoch boundaries and retain no parameter/state
buffers across training updates. Trace storage on device is bounded by a small
number of sampled states, not every inference step. A unique diagnostic directory
per invocation prevents different runs from being silently mixed. Logging is
PC-only (sPC/ePC), not a backprop-gradient logger.

## Callers and verification

Only the ViT classification demo calls the logger. Select probe images directly
from the normalized training arrays, without consuming/shuffling the loaders or
changing training RNG keys. The old stash remains untouched.

Use tiny deterministic graph probes to check both solvers, final-step inclusion,
current-state energy, normalization, immutability, bounded snapshots, scheduling,
and strict JSON output. Demo wiring/output tests stub `train`; do not execute
training or download datasets for verification.
