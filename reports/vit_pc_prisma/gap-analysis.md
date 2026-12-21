# ViTPC research gap: recovering visual evidence during inference

**Can an end-to-end predictively coded Vision Transformer use local prediction errors and iterative inference to recover representations affected by corrupted visual patches?**

The [expanded review](manuscript.md) supports a narrower, testable version of this question. A classifier receives one corrupted image. It has no clean reference, class label, damage map, retrieved neighbors or previous video frames. Can it infer which patch observations are unreliable, restore their image-specific hidden representations, and use that information to classify the image more accurately?

The blind setting is a proposed primary experiment. A known-mask experiment measures completion separately. Both keep parameters fixed at test time and reset all activities and auxiliary states between images.

## 1. Where the literature leaves room

| Research gap | What prior work already covers | Decisive extension |
|---|---|---|
| Learning throughout a visual transformer | [NeuroViT](https://doi.org/10.1109/ICIMCIS68501.2025.11326933) transforms a class token after encoding. [HERT](https://amolkelkar.me/projects/hierarchical-predictive-coding-transformer/) explores local prediction, with gradient boundaries unverified. | Document the local update for every trainable factor, including any new feedback predictor. Trace label-dependent credit separately from label-free visual inference. |
| Predictive correction in visual recognition | [Predify, Fig. 2d](https://proceedings.neurips.cc/paper_files/paper/2021/file/75c58d36157505a600e0695ed0b3a22d-Paper.pdf) already measures hidden-feature recovery in CNNs. [Local generative PC](https://doi.org/10.3389/fncom.2023.1207361) measures occluded-region reconstruction over sequences. | Track corresponding damaged and intact tokens separately during single-image ViT inference. Test whether the corrected representation belongs to this image. |
| Identifying missing evidence | [Energy Transformer](https://arxiv.org/abs/2302.07253) and [Convergent Energy Transformer](https://openreview.net/pdf?id=Qrfml76eWJ) demonstrate masked completion using energy dynamics. | Compare the same weights with the damage map supplied, withheld and deliberately misplaced. This separates detection quality from conditional reconstruction. |
| Context and reliability | [ORFormer](https://arxiv.org/pdf/2412.13174) compares a patch with its context, while [RCFormer](https://doi.org/10.5244/c.40.235) refines visibility-aware recovery. | Compare a one-pass contextual estimator, a suppression-only gate and repeated error-driven state updates at matched cost. Disagreement-based attention weighting already has close precedents. |
| Robustness versus restoration | [RSPC](https://ieeexplore.ieee.org/document/10204027/) explicitly aligns clean and corrupted features during training. [PhiJEPA](https://arxiv.org/abs/2611.27516) uses clean teacher targets for latent denoising. | Separate initial robustness from additional test-time recovery. Match corruption exposure and disclose clean targets or teacher supervision. Intervene on repaired states to test whether they affect recognition. |

The most defensible contribution would be evidence that **locally learned contextual predictions drive useful, spatially selective correction in a ViT when damage locations are unknown**. The map establishes precedents for the constituent ideas. It leaves their combined effect unresolved.

### What the two closest projects change about the experiment

**NeuroViT provides a control for the location of feedback.** Its PCFL changes the class token after all patch interactions. For a single saved forward pass, this operation leaves every upstream patch state unchanged. Add the published class-token transform before our classifier as an isolated PCFL-style control, holding the backbone fixed. Compare it with contextual updates to the patch states. Report any accuracy change alongside the patch trajectory. The control reproduces one equation, not the full retinal classifier. Match training durations in any retrained comparison.

**HERT raises a question about learning dynamics.** A predictor can learn its neighbor's representation with one local loss. Iterative PC additionally revises latent activities in response to neighboring errors. HERT's public figures cannot distinguish those possibilities. An independently specified one-pass local predictor would test whether recurrent correction adds value. Label it as our comparator unless HERT's actual training procedure becomes available.

**FabricPC gives us the training mechanism.** Our [source comparison](direct-evidence.md#neurovit-hert-and-fabricpc) traces both standard PC and PC-ALM through patch, attention and readout factors. Test the additional visual mechanism on the same trained weights with feedback enabled and disabled. This separates the effect of learning a ViT locally from the effect of correcting it during recognition.

## 2. What has to change in a discriminative PC classifier?

Consider a hidden factor with prediction $f_l$ and residual $r_l=h_l-f_l(h_{l-1})$. A feedforward initialization sets every hidden state equal to its prediction. Even a badly corrupted input can satisfy every equation. With no label clamp, external prior or independent prediction, squared residuals have zero gradient there. Multipliers initialized at zero also receive zero residual. More iterations alone cannot discover that the visual evidence is wrong.

The [current ViT graph](../../fabricpc/nodes/vit.py) and [local ALM solver](../../fabricpc/core/inference_alm.py) provide ingredients for training. The [earlier credit analysis](credit-analysis.md) concerns signals from supervised labels. It does not establish label-free restoration. Treat the solver as a training choice and separately test what causes corrections at inference.

### A candidate mechanism to falsify

Let $o_i$ be the observed embedding of patch $i$, $z_i$ its revisable state and $c_i$ a contextual prediction of that state. Begin with a predictor that cannot read patch $i$ directly. Use positional information and other patch observations to construct $c_i$. Verify isolation by changing only patch $i$ and checking that its initial contextual prediction stays fixed. Masking a single attention diagonal after tokens have already mixed may still leak the target.

For fixed predictions, introduce two local error terms,

$$
E_i=\frac{a_i}{2}\lVert z_i-o_i\rVert^2+
     \frac{b_i}{2}\lVert z_i-c_i\rVert^2,
\qquad a_i,b_i>0.
$$

The observation weight $a_i$ measures trust in the patch. The context weight $b_i$ measures trust in its prediction. At initialization $z_i=o_i$, the contextual term supplies the first correction $b_i(c_i-o_i)$ under negative-gradient dynamics. This can occur without a label. Initially use fixed weights to isolate the effect of feedback. Later test learned reliability using local prediction statistics. A rare but valid object detail can also disagree with context.

**An essential baseline follows from the equation.** Holding both weights and context fixed gives the exact optimum

$$
z_i^*=\frac{a_i o_i+b_i c_i}{a_i+b_i}.
$$

A single weighted blend solves this problem. To justify iteration, test whether refreshing contextual predictions from revised neighboring states produces additional information beyond that blend. Compare against an exact frozen-context update as well as the same number of repeated updates with frozen messages.

This is a proposed local subproblem. If $c_j$ depends on $z_i$, differentiation of a joint energy also produces messages from the other affected factors. A solver claiming full energy descent must include them. A method that stops derivatives through refreshed targets should disclose that approximation and check stability empirically. For learned weights, prevent trivial collapse of both precisions, for example through bounded normalized gates. Train each feedback predictor from a local target, document whether it sees clean paired data, and block differentiation through the sequence of inference steps.

## 3. Minimum experiment that can answer the question

### Stage A. Test repair with the same trained model

Use paired clean and corrupted images. Run a conventional feedforward pass and store the initial state. With identical parameters and corrupted input, compare the following interventions. Clean images and true masks are available to the evaluator only, except for the explicitly marked oracle.

| Arm | Intervention | What it isolates |
|---|---|---|
| Initial pass | Zero refinement steps | Robustness already present before inference |
| PCFL-style readout | Apply the NeuroViT residual equation to the final class representation only | A change in classification with identical upstream patch states |
| Suppression | Downweight suspicious tokens without replacing their content | Ignoring damage |
| One-pass blend | Apply the analytic fixed-context optimum | Contextual replacement without iteration |
| Frozen feedback | Repeat updates without refreshing predictions | Numerical relaxation and extra steps |
| Live feedback | Refresh local predictions and correct states for 1, 2, 4, 8 and 16 steps | Incremental effect of recurrent context |
| Shuffled feedback | Exchange context across images at matched positions | Dependence on the specific image |
| Oracle mask | Supply true locations to the same repair mechanism | Effect of knowing which observations to trust |

Keep state initialization, attention capacity, readout, data and parameter values fixed wherever possible. If an ablation changes the inference-time distribution substantially, also train the corresponding control separately. Measure latency, memory, factor evaluations and clean accuracy. Compare with an equal-time feedforward alternative.

### Stage B. Separate learning from feedback

Cross **training rule** (BP or end-to-end PC) with **feedback** (off or on) using the same backbone and supervision. Include a frozen BP backbone with locally trained feedback as a Predify-style control. Add a corruption-trained ViT or RSPC-style alignment baseline. An advantage shared by BP and PC supports the feedback mechanism. A claim that PC training adds value requires a comparison of the feedback gains across training rules.

Within the PC arms, compare scaled penalty-only inference with PC-ALM while holding normalization, schedule and gradient averaging fixed. Run the simpler comparison first. Local training and label-free visual refinement answer different questions.

### Stage C. Stress-test the visual assumption

Start on CIFAR-10 with multiple nonoverlapping patches per image. Generate noise, opaque occlusion and plausible patches copied from unrelated images at predeclared area fractions such as 10%, 25% and 50%. Compare scattered patches with a compact region of the same area. Include patch-grid offsets so the model cannot rely on perfectly aligned boundaries. Keep clean controls and hold out at least one corruption family from tuning.

If the mechanism survives these controls, repeat on a higher-resolution dataset such as Tiny ImageNet. Use CIFAR-10-C as a separate test of common corruptions. Global blur and noise have no naturally defined untouched subset. Report whole-image metrics there. Evaluate adversarial robustness separately if claimed.

## 4. How to tell whether the model actually recovered information

For image $x$, let $h_{li}^{t}(x)$ denote the representation of patch $i$ in layer $l$ after $t$ iterations. Let $M$ denote genuinely corrupted patch locations and $U$ untouched locations. For clean image $x$ and its damaged counterpart $x'$, use a fixed clean reference and compute, for $S=M$ or $U$,

$$
D_{l,S}(t)=\frac{1}{|S|}\sum_{i\in S}
\left[1-\cos\left(h_{li}^{t}(x'),h_{li}^{0}(x)\right)\right].
$$

Define recovery as $D_{l,M}(0)-D_{l,M}(t)$. Positive values indicate movement toward the clean representation. Report initial and final distances, the change for untouched tokens, and clean-image drift across the same steps. Repeat with a clean reference at step $t$ to account for ordinary recurrent changes. Exclude class tokens from patch averages, report undefined zero-vector cases, and compare only corresponding states within a model.

| Alternative explanation | Diagnostic |
|---|---|
| Features collapse toward an average | Compare similarity to the correct clean image and shuffled clean images of the same class. Track embedding variance, norms and position-only similarity. |
| The model only learns a damage detector | Measure detection precision–recall against true masks and compare recovery with the suppression-only arm. |
| The classifier only uses intact patches | Revert corrected damaged tokens to their pre-refinement values at a chosen layer and recompute the downstream prediction with further feedback disabled. Compare with reverting a matched number of intact tokens. |
| Accuracy improves by chance or selection | Lock the layer, step budget and corruption mix on validation data. Use paired seeds and paired images. Report both corrected and newly introduced errors. |
| Recovery uses extra supervision or capacity | Match clean targets, augmentation, parameter budget and inference time. Report separately any teacher, pretrained weights or mask labels. |

A state intervention can create unusual combinations of hidden values. Treat reversal as evidence of dependence alongside suppression and shuffled-feedback controls. Complete occlusion can make a patch's exact content unidentifiable. Report plausible completion and image-specific recovery separately.

### Proposed decision rule

Fix the first block's patch outputs and four iterations as the initial primary measurement, subject to validation before locking a fresh evaluation. Compare live feedback with both the one-pass blend and suppression. Estimate paired changes in damaged-token distance and corrupted-image accuracy across at least five training seeds, with uncertainty over seeds. Show clean performance and untouched-token damage alongside both outcomes. Specify a tolerable clean-accuracy cost before testing. Keep full trajectories as secondary results.

| Observed result | Supported conclusion |
|---|---|
| Better performance only with known locations | Conditional completion works. Blind localization remains open. |
| Higher accuracy with no image-specific recovery | The model is more robust. Suppression or redistribution of attention remains a possible cause. |
| Correct features return but recognition does not change | The model can restore information that the current readout may not need. |
| One-pass blending matches live feedback | Context predicts missing evidence, with little reason to pay for recurrent inference. |
| Live feedback improves recovery and recognition, and reverting repaired tokens erodes the gain | Evidence that iterative restoration contributes to recognition in the tested conditions. |
| The last result holds equally under BP and PC | Local PC supports the mechanism. The benefit may generalize across learning rules. |

## 5. Publication boundary

A positive paper could report **blind, patch-resolved recovery through iterative predictive inference in a locally trained ViT**. Report the precise factor boundaries, any within-factor autodifferentiation and all external signals. Until full methods are verified for the closest candidates, priority remains open. The strongest contribution would be a controlled demonstration of how inference changes the evidence used for recognition.
