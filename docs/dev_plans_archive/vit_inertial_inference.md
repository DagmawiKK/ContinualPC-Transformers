# Plain inertial inference for the original ViT branch

## Scope

Add the heavy-ball update from the supplied inertial-PC manuscript, Eq. (8):

    v_next = momentum * v - eta_infer * latent_force
    z_next = z + v_next

Velocities start at zero for every `run_inference` call and exist only for
unclamped nodes. Reuse the original `InferenceBase.zero_grads` and
`forward_value_and_grad` so node equations, local gradients, and muPC force
scaling are unchanged. The new solver does not add look-ahead, one-hop
preconditioning, decay, clipping, or differentiation through inference.

This changes transient inference dynamics, not the energy or weight-learning
rule. It preserves zeros of the implemented force; with muPC disabled that is
the original energy gradient. It does not bypass local propagation delay,
guarantee convergence, or establish an accuracy improvement.

## Module and alternatives

Use `fabricpc/core/inference_inertial.py` with `InferenceInertial`, imported
explicitly by the ViT demo. Override the existing outer inference interface
and carry `(GraphState, velocity_dict)` through `lax.fori_loop`.

- Adding velocity to `NodeState`: rejected; it changes every initializer and
  existing consumer for a solver-specific concern.
- Reconstructing velocity from consecutive rounded latents: rejected; updates
  below the latent's floating-point spacing would lose their momentum.
- Editing shared `core/inference.py`: unnecessary; its dispatch already calls
  a solver's `run_inference` override.
- Returning an ordinary SGD update from a stateless momentum call: rejected;
  legacy history utilities call `inference_step` without velocity. Raise a
  descriptive error instead of silently reporting non-inertial trajectories.

The old `momentum_sgd_inference_plan.md` is retained as historical context;
this implementation deliberately does not follow its shared-core edits or
ordinary-SGD fallback.

## ViT integration and compatibility

Only `examples/vit_classification_demo.py` needs integration changes:

- Add `--solver {spc,inertial}` (default `spc`) and `--momentum` (default 0.9).
- Keep the original `InferenceSGDNormClip` construction for existing calls.
- Inertial inference is unclipped; `--max_norm` belongs to sPC only.
- Record the effective solver and momentum in checkpoints/metrics. Use a
  `pc_inertial` artifact tag so experiments do not overwrite sPC outputs.
- Reject inertial selection under backprop rather than ignore it.

The builder already accepts an inference object. No ViT node, state schema,
energy functional, initializer, shared inference implementation, or training
file needs editing. Unclipped `InferenceSGD` is the exact zero-momentum
reference; the clipped demo default is equivalent only when clipping is
inactive. Inertial results need their own rate/momentum tuning.

## Verification without training

Check the scalar quadratic recurrence against a separate calculation, zero
momentum versus ordinary SGD, first-step equality for any momentum, zero-step
identity, clamps (including dropout sources), JIT, repeat-call velocity reset,
and accumulation of an update initially smaller than latent spacing. Check
local PC weight gradients remain finite on a tiny label-clamped ViT.

Demo wiring/artifact checks replace both trainers with stubs. Existing demo
smoke tests that actually train are excluded. Do not download datasets, run
training, restore stashes, or change dependencies for this implementation.
