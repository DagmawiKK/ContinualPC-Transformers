# Where does credit become useful in a vision transformer?

**Gap analysis for FabricPC** · Companion to the [scoping review](training-review.md)

The strongest open question is whether **accumulating local prediction errors improves the features a ViT learns at a fixed computational budget**. FabricPC already demonstrates signal arrival at the patch projection under one PC-ALM configuration. The next experiment should determine how much of that result comes from the multiplier and whether using the signal improves classification.

This analysis treats the 43 publications as external evidence and the saved FabricPC runs as exploratory internal evidence. The two sets have different sources and do not contribute to a common study count.

## 1. Which claims remain open?

| Proposed contribution | Closest prior evidence | What FabricPC adds so far | Remaining gap |
|---|---|---|---|
| Applying PC to transformers | [P05](https://arxiv.org/pdf/2211.03481) and [P06](https://arxiv.org/pdf/2212.00720) train language transformers. [P24](https://arxiv.org/pdf/2103.04689) checks a synthetic transformer. | An image classifier with trainable patch and positional embeddings, non-causal attention and class readout. | The broad transformer claim has precedent. The [full-text and project audit](direct-evidence.md#neurovit-hert-and-fabricpc) identifies NeuroViT as a class-token comparator and HERT as an unresolved training precedent. |
| Applying augmented Lagrangian learning | [P09](https://arxiv.org/pdf/2605.31022v2) introduces PC-ALM. [P04](https://doi.org/10.21203/rs.3.rs-11059245/v2) reports stage-boundary PC-ALM on a transformer. | An implementation with local multipliers, RMS scaling and temporal averaging. | Isolate the multiplier's incremental effect under the same scaling, update order and compute. Check P04's full method before comparing locality. |
| Demonstrating early credit | [P07](https://arxiv.org/pdf/2602.07697#page=8) tracks PC/BP agreement in a language transformer. [P11](https://arxiv.org/pdf/2506.23800) studies residual-path imbalance. | Training-time label contrasts and actual parameter gradients across four visual blocks. | Establish where credit goes inside attention. A factor-level cosine can be dominated by a few large parameter tensors. |
| Demonstrating useful features | [P12](https://arxiv.org/pdf/2609.00686) links update order to early-layer changes in MLPs. | A synthetic task requires a learned patch direction. Natural-image frozen controls remain competitive. | Find conditions where changing the projection improves held-out accuracy or sample efficiency. |
| Scaling reliably | [P09, Appendix G](https://arxiv.org/pdf/2605.31022v2#page=24) improves ResNet-18 accuracy. [P10](https://arxiv.org/abs/2505.13124) shows the importance of scaling. | A four-block MNIST comparison and separate CIFAR-10 diagnostics. | Establish the depth–budget dependence and determine why long-run CIFAR performance deteriorates. |

**Novelty assessment.** The best candidate is an empirical characterization of when credit reaches individual visual parameters, when the optimizer uses it, and when it benefits the task. A claim of inventing PC-ALM or first measuring PC/BP alignment would conflict with existing work. Priority for a locally trained ViT remains unresolved because the HERT implementation and several other full methods remain unavailable. See the [access ledger](papers.csv).

## 2. What the saved experiments actually establish

### A. Signal arrival is measurable. Its cause remains confounded.

The [seed and factor summary](mnist-credit-summary.csv) covers a four-block ViT with 7 × 7 patches, width 32, two heads and MLP width 64. Each method trained for four epochs on 8,192 MNIST images with batch size 32. Final feedforward accuracy uses the same 8,976-image test subset. Each seed contributed 15 sampled optimizer batches. The paired-label trace compared eight images per sample with the same images under shifted labels.

| Seed | Standard PC test | PC-ALM test | Difference | Nonzero patch gradients, PC / ALM | Median ALM patch cosine with BP |
|---|---:|---:|---:|---:|---:|
| 0 | 68.09% | 80.66% | +12.57 pp | 0 / 15 | 0.902 |
| 1 | 45.89% | 81.33% | +35.44 pp | 0 / 15 | 0.880 |
| 2 | 47.63% | 81.82% | +34.19 pp | 0 / 15 | 0.858 |
| Mean accuracy or total counts | 53.87% | 81.27% | +27.40 pp | 0 / 45 | — |

Each method had 15 opportunities per seed. Incoming label-dependent patch messages were also detectable in 0 of 45 standard PC probes and 45 of 45 PC-ALM probes. This is stronger evidence than weight movement alone. A zero here means exactly zero in the saved computation. Other schedules, precision levels or scaling choices may yield different results. Three seeds are the independent training units.

| Setting | Standard PC | PC-ALM |
|---|---:|---:|
| Inference steps | 360 | 120 |
| Activity learning rate | 0.001 | 0.1 |
| Output loss weight | 1.0 | 0.1 |
| Solver settings | Maximum norm 5 | RMS coordinates, no displacement cap |
| Local weight gradient | Final iterate | Average over final half |
| Dual rate | No multiplier | 0.5 |

This is a comparison of two complete configurations. The **27.40-point advantage** cannot be assigned to the multiplier alone. Different output weights also change the scale of the BP reference. Each ratio below uses the corresponding method's own weighted BP gradient on the same batch and weights. Training trajectories diverge after initialization.

### B. Nonzero gradients can still carry little useful information.

The following medians pool 45 observations per method from the original gradient logs. Cosine is undefined for zero vectors. A norm ratio of one means equal magnitude to the BP reference.

| Factor | PC median norm ratio | PC median cosine | ALM median norm ratio | ALM median cosine |
|---|---:|---:|---:|---:|
| Patch projection | 0 | Undefined | 0.815 | 0.881 |
| Attention block 1 | 6.15 × 10⁻¹⁰ | 0.078 | 1.111 | 0.899 |
| Attention block 2 | 4.88 × 10⁻⁹ | 0.175 | 1.008 | 0.918 |
| Attention block 3 | 1.68 × 10⁻⁶ | 0.836 | 0.985 | 0.935 |
| Attention block 4 | 1.86 × 10⁻⁴ | 0.873 | 1.007 | 0.975 |

Standard PC produced a nonzero first-attention gradient on every sampled batch, yet 20 of 45 pointed against BP. The third block illustrates a different failure mode. Its median cosine exceeded 0.83 while its median magnitude was about one millionth of the BP scale. Under ALM, two patch gradients exceeded five times the BP norm with cosines of only 0.099 and 0.135. A single average hides both attenuation and occasional amplification.

The [attention factor](../../fabricpc/nodes/mha_residual.py) combines normalization, query, key, value and output projection with a residual connection. The current logger flattens factor parameters. A strong aggregate result leaves the individual projections unresolved. The residual path can carry an input message while bypassing the attention computation. It has no trainable projection of its own in this addition. Separate path messages from parameter gradients.

### C. Patch learning is demonstrably possible. Its practical value depends on the task.

The earlier detailed report provides three complementary controls. These experiments use different endpoints from the training-time logger.

| Existing control | Observation | Inference |
|---|---|---|
| Synthetic nullspace task, E07 | ALM 99.78% ± 0.13 pp over three seeds, BP 100%, standard PC and frozen-patch ALM 50%. Reset returned ALM to chance. | ALM learned a necessary direction initially invisible to the projection. This establishes capacity under a constructed task. |
| MNIST, E07, seed 0 | Frozen at initialization 83.31% versus trainable 80.98%. Reset after training cost 25.79–32.09 pp across three seeds. | Later layers can adapt to a fixed basis. Reset disrupts that adaptation and answers a different question from freezing before training. |
| CIFAR-10, section 9, 256 updates, three seeds | Trainable vs frozen means were 36.78% vs 39.13% for original ALM and 38.93% vs 39.00% for row-bound ALM. | These short comparisons give little support for an early accuracy advantage from patch learning. Longer paired runs remain informative. |

A useful next test varies how much class information the initial projection discards. Hold token width and downstream parameters fixed. Construct paired initial projection subspaces with different overlap with a known synthetic teacher direction, preserving singular values. Compare frozen and trainable arms at each overlap. If the advantage grows only as information is removed, that defines a boundary condition for patch plasticity. Assess natural images separately because their task-relevant subspace is unknown.

### D. Long-run stability is a separate problem.

In the earlier row-bound CIFAR-10 run (E12), test accuracy reached 52.20% at epoch 6 and fell to 33.27% at epoch 15. No test target probability crossed the clipping threshold through epoch 9. The decline began before widespread test clipping. Training-time clipping could follow a different timeline. This one trajectory cannot identify the cause.

Measure raw gradients, actual parameter displacements after Adam, training target probabilities, validation cross-entropy, calibration and feature probes at the same checkpoints. Compare stable logits cross-entropy and the existing loss with all other settings fixed. Test optimizer step size in a separate intervention. If gradients remain aligned while the optimizer displacement worsens the supervised loss on a held-out probe batch, investigate optimizer dynamics before changing the credit rule.

## 3. Experiment sequence and decisions

### First priority — isolate the multiplier

1. **Verify the control.** On a small deterministic ViT, compare ordinary unclipped SGD PC and [the ALM solver](../../fabricpc/core/inference_alm.py) with zero dual rate, unit penalty, no normalization, no averaging and matched activity updates. Compare state and gradient paths. The [existing tests](../../tests/test_local_alm.py) cover solver identities and a label-sensitive ViT example. Verify the specific training configuration as well.
2. **Perform a paired intervention.** Starting from identical weights, run the ALM solver with dual rates 0 and 0.5. Preserve RMS normalization, final-half averaging, output weight, initialization, activity rate and inference steps. The zero-rate arm here is a scaled penalty control. Keep the ordinary PC baseline separately. Include BP as a performance reference.
3. **Separate immediate from accumulated effects.** At saved checkpoints from both training arms, run both inference rules on the same weights and batches without updating the model. This tests immediate credit transport without confounding it with learned representations. In parallel, compare full training trajectories for the accumulated effect.
4. **Measure each link.** Record paired-label signal arrival, per-tensor gradient norm and cosine, and the optimizer displacement. For a displacement Δθ, a negative dot product with the BP loss gradient predicts a first-order decrease in that loss. Check the realized change on a separate probe batch. Never feed diagnostic BP gradients into PC training.
5. **Test usefulness.** Cross dual rate with frozen versus trainable patches. Estimate the paired difference between the two trainable-minus-frozen accuracy gaps. This interaction measures whether the value of patch plasticity changes with the multiplier. It does not by itself establish mediation through a particular gradient.

Use at least five paired training seeds for a first estimate and plan further replication from seed-level uncertainty. Select settings on validation data. Prior test curves are exploratory. For confirmation, lock a previously untouched evaluation split or use a new dataset. Report failed runs, per-seed results, uncertainty and actual runtime.

### Second priority — test depth and compute

Use 2, 4 and 8 blocks and sweep budgets around the shortest supervised message distance. A zero-initialized multiplier cannot integrate label information before it reaches a factor. Distinguish the first detectable message from the time to a sustained useful update. Compare equal inference steps, equal factor evaluations and equal elapsed time. If a gain disappears at matched runtime, report the computational trade-off. Hold architecture fixed until the solver comparison is understood.

### How the result changes the paper

| Observation under matched conditions | Defensible contribution |
|---|---|
| Dual rate zero reproduces the credit improvement | Identify which scaling, averaging or schedule changes recover early gradients through separate ablations. |
| Multiplier improves coverage but direction remains weak | Characterize propagation and stability limits. |
| Direction improves but frozen and trainable outcomes remain similar | Establish a separation between credit recovery and task benefit. |
| The trainable advantage grows with information loss and replicates on natural images | Demonstrate conditions under which local credit improves representation learning. |
| Gains persist across depth and matched wall time | Support a bounded scaling claim over the tested architectures and budgets. |

## Evidence provenance

- The [review](training-review.md) contains the database search, screening limitations and quantitative literature synthesis. Internal results above are outside the review corpus.
- The new [summary CSV](mnist-credit-summary.csv) aggregates the existing local files under `vit-credit-report/mnist-seed{0,1,2}/`. Each row groups `gradients.csv` by seed, method and factor. Nonzero means norm greater than zero. Medians use defined values only. The patch trace counts update indices where any step in `trace.csv` had positive incoming label RMS. Final accuracy comes from epoch 4 of `training.csv` and repeats across factors. Count each seed once. Pooled medians require the original logs.
- Logger reference: branch `codex/vit-credit-transport`, commit `12f6244`, file `diagnostics/vit_credit_trace.py`. Model and solver reference: `b311a94`. The logger uses the full training batch for parameter gradients and an eight-image subset for label contrasts.
- Historical controls: local `reports/vit_research_2026_11_13/ViT_Predictive_Coding_Research_Report_Revised_2026-11-25.docx`, sections 7, 9 and 10. Original logs, checkpoints and report files remain outside this review commit. No model training was performed for this analysis.
