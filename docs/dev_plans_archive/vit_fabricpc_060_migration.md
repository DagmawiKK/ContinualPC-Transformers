# ViT migration to FabricPC 0.6.0

## Baseline and intended outcome

Replay the committed ViT work from `eyasu/vit` (`0a19dce`) onto the reviewed
FabricPC commit `8406e6a838442391fd3089958e1a2c1b44c57eda`. Preserve the
original branches and the separately stashed logger/results. The obsolete
`fd0cddb` fix to the removed `training/train_backprop.py` is not replayed.

The six ViT-related node modules must support upstream's base-owned
`forward` / `forward_from_error` templates through `predict`. Their prediction
equations, parameter keys, random-key splitting, and initialization defaults
must remain unchanged. ViT must run with either state-based PC or upstream
`EPCInference`, using the unified trainer rather than restoring retired trainers.
No dataset downloads, full training, remote pushes, or upstream ePC bug fixes
are part of this migration.

## Alternatives

- Copy only `EPCInference` into the old fork: rejected because it depends on
  the new node contract, solver dispatch, and graph schedule. It would create
  a second maintained inference implementation.
- Replace the ViT nodes with monolithic upstream transformer blocks: rejected
  because it changes the PC latent partition, initialization, and learned model.
- Rebase the ViT-only commits and migrate their callers: selected. This retains
  the existing decomposition and uses upstream's implementation unchanged.

## Migration inventory

1. `nodes/patch_embed.py`, `learned_position_embedding.py`, and
   `class_token_readout.py`: turn prediction bodies into `predict`, expose
   optional intermediates through `aux`, remove writes to retired
   `NodeState.pre_activation`, and migrate variance-factor overrides.
2. `nodes/mha_residual.py`, `ln_mlp1.py`, and `mlp2_residual.py`: the same
   contract migration, preserving projection equations and key splitting.
   `nodes/transformer_v2.py` keeps upstream Embedding/Vocab predictions and
   re-exports the extracted encoder classes for upstream model callers.
3. The six node test modules: use the five-field NodeState, the base-owned
   forward result, and `predict` aux where a pre-activation was tested.
   Keep validation, numerical predictions, initialization, and gradient tests.
4. `nodes/vit.py` and `tests/test_vit_graph.py`: use the upstream graph and
   training interfaces. Check feedforward predictions, masks, and small
   label-clamped ePC inference without optimizer updates. Keep batch mask
   generation in `utils/helpers.py`, not a replacement trainer; preserve
   sorted task/key assignment and support task-specific rate overrides.
5. `examples/vit_classification_demo.py` and its tests: replace retired trainer
   imports with the unified `train`/`evaluate` interface and packaged JAX setup.
   Keep image loaders, normalization, augmentation, output artifacts, and
   checkpoint metadata. Add an explicit ePC solver option; sPC remains default.
   `diagnostics/analyze_vit_results.py` groups by solver/evaluation settings
   but not by the newly checkpointed random seed, retaining seed aggregation.
6. Audit imports of extracted nodes and retired trainer/state APIs. Do not add
   compatibility trainers or restore the removed `pre_activation` state field.

## Evaluation and mathematical scope

Use feedforward classification evaluation by default. The upstream free CE
readout must not introduce unconstrained pseudo-target optimization into our
reported classification predictions. Keep errors label-clamped for inference
checks. Record the chosen solver and inference settings in checkpoints.

Preserving node equations does not promise identical training trajectories:
the unified trainer supplies mean-per-prediction gradients for both algorithms,
and backprop now uses the graph's own weighted CE energy rather than a separate
loss equation. Feedforward evaluation also replaces the old positive-step
free-target evaluation. Historical run metrics are not direct regression
baselines for those changed experiment definitions.

The upstream ePC review found limitations in tiny-error weight gradients,
free-CE evaluation, history sampling, and regime diagnostics. This migration
does not claim to repair them or prove a trained-model accuracy improvement.
Use zero error decay, do not equate a regime label with demonstrated convergence,
and keep any future numerical fixes separate from this interface migration.

## Verification

Run existing node prediction/initialization/gradient tests, transformer consumer
tests, graph assembly tests, and selected upstream ePC/node-contract checks.
Add tiny, fixed-data ViT checks for error-based inference and the unified demo
interface. Stub trainer calls in demo artifact tests; do not launch training.
Report commands and outcomes actually executed, rather than inherited benchmark
claims. Commit the migration in small groups of related modules and tests.

### Verified on the migration branch

The following CPU checks passed: **314 tests**, with two transformer
weight-update tests deliberately deselected. Demo artifact tests stub `train`;
the ePC checks relax states and calculate gradients without optimizer updates.

```sh
.venv/bin/python -m pytest \
  tests/test_patch_embed.py tests/test_learned_position_embedding.py \
  tests/test_class_token_readout.py tests/test_ln_mlp1.py \
  tests/test_mha_residual.py tests/test_mlp2_residual.py \
  tests/test_vit_graph.py tests/test_vit_epc.py \
  tests/test_vit_classification_demo.py tests/test_node_contract.py \
  tests/test_inference_epc.py tests/test_transformer_v2_mupc.py \
  tests/test_transformer_nodes.py -k 'not learning' -q
```

The combined run emitted one expected `setup_jax` warning because the tests
import the demo after initializing JAX. The final demo-only rerun passed all
14 tests after the solver/seed report-grouping check was added. Black 26.1.0
and Ruff 0.15.19 checks pass on the migrated modules and tests.

The shared `fabricpc/core/`, `fabricpc/training/`, graph initializers,
`nodes/base.py`, and `nodes/identity.py` match upstream `8406e6a` exactly.
No training, dataset downloads, or remote pushes were performed.

Original `eyasu/vit` and `codex/vit-before-fabricpc-060` remain at `0a19dce`.
Stash `06c2dc50da25ef43809b040c9ca38950e6108ac8` retains the old logger,
logger tests, local configuration, and diagnostic results. It has not been
applied: those diagnostic extensions require their own migration to the new
node/trainer interfaces. The older `feat/vit` stash is also retained.
