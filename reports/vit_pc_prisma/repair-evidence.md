# Prior art on transformer recovery of corrupted visual features

Supplementary search · 21 December 2026 · Qualitative source checks. Entries overlap the numbered database sample. Web-only leads are counted separately from database records.

## Closest mechanisms

**Contextual error and reliability already appear in a visual transformer.** [Chiang et al., ORFormer, WACV 2025, Fig. 3 and Eq. 8](https://arxiv.org/pdf/2412.13174) assign a messenger token to each patch. It pools context from the other patches. A learned function of the squared difference between the patch and its messenger estimates occlusion. Subsequent cross-attention suppresses contributions from suspect patches. The final map guides recovery using the two representations and a codebook. [The authors evaluate facial landmarks](https://arxiv.org/abs/2412.13174). A novelty claim based solely on contextual disagreement, reliability weighting or feature replacement would overlap this work. Compare a learned feedforward recovery path at equal cost against repeated updates of the same hidden activities by local PC errors.

**Paired clean and corrupted transformer features already serve as a training signal.** [Guo, Stutz and Schiele, RSPC, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Guo_Improving_Robustness_of_Vision_Transformers_by_Reducing_Sensitivity_To_Patch_CVPR_2023_paper.pdf) identify patch perturbations that destabilize attention, learn damaging corruptions adversarially, and train the network to align intermediate features across clean and damaged inputs. A trained model can therefore be close to its clean representation on its initial pass. Measure both this starting distance and the extra recovery during inference. Report whether any method saw paired clean targets during training.

**Energy descent and local transformer-like completion have precedents.** [Hoover et al., Energy Transformer](https://arxiv.org/abs/2302.07253) minimize a token-interaction energy for image completion. [Høier, Kerjan and Scellier, ICLR 2026 associative memory workshop, abstract](https://openreview.net/forum?id=Qrfml76eWJ) train a convergent variant by equilibrium propagation for masked image completion. The latter is especially close to local training. The reported task concerns masked inputs, the learning rule is equilibrium propagation, and the abstract does not establish blind patch localization and recovery of a classifier's clean hidden states through factor-local PC. Evaluate known-mask completion separately from blind repair.

## Other competing explanations

| Source | What is recovered or updated? | Experimental distinction |
|---|---|---|
| [Feature Completion Transformer, IEEE](https://ieeexplore.ieee.org/abstract/document/10476722/) | A completion decoder uses paired occluded and holistic features for person re-identification. | Include a learned decoder control and report training supervision. |
| [Xu et al., Feature Recovery Transformer](https://arxiv.org/abs/2301.01879) | Features from retrieved gallery neighbors supply missing identity information. | Specify whether inference uses only the current image. |
| [Gandelsman et al., Test-Time Training with Masked Autoencoders](https://arxiv.org/abs/2209.07522) | The model adapts its parameters to individual test samples through self-supervision. | Freeze all weights during PC evaluation and reset latent states between images. Report adaptation separately. |
| [Sun et al., Mask and Restore](https://arxiv.org/abs/2303.15564) | A masked autoencoder identifies suspicious backdoor regions and combines restored images for classification. | Distinguish pixel purification, hidden-state repair and backdoor defense. |

## A test that distinguishes recovery from suppression

Create a clean and damaged version of the same image. Only the damaged image enters the blind inference run. Hold learned parameters fixed. Keep the clean image and true damage locations exclusively for scoring. Save each patch representation at every refinement step. Compare it to the corresponding clean representation both at the initial pass and at the same step on a separately run clean image. Report distance change on damaged patches, collateral drift on intact patches and change in classification. Because all tokens could collapse toward a common representation, also measure separation between different clean images and clean accuracy.

Compare no refinement, removal of suspected tokens, contextual replacement in one pass, and repeated local error correction. Match compute and available information where feasible. A drop in internal prediction energy alone can reflect self-consistency with an incorrect hypothesis. An accuracy gain without recovery at damaged locations can result from ignoring bad patches. The intersection worth testing is local PC learning throughout a visual classifier plus label-free, fixed-weight refinement that restores damaged representations while preserving intact ones.

## Search record

Selected ranked web queries are reproduced below. Discovery was followed by targeted checks of primary papers or author abstracts. ORFormer and RSPC were checked in indexed paper passages. The other leads above are scoped to abstract-level descriptions. This is a supplementary mechanism search, without a separately enumerated screening denominator.

- `ViT "patch" "reconstruction" robustness corrupted patch vision transformer test-time token repair classification`
- `recurrent transformer occlusion recognition reconstruct occluded patch features vision transformer occlusion robust classification`
- `energy transformer masked patch reconstruction iterative corrupt classification attention predictive coding`
- `"Training a Convergent Energy Transformer" classification CIFAR`
- `"predictive coding" "transformer" occluded denoising "patches" vision iterative inference robust vision transformer`
- `site:openaccess.thecvf.com ORFormer "layers" occlusion token stages iterative reliability replacement`
- `site:openaccess.thecvf.com Guo Improving Robustness Vision Transformers Patch Corruptions attention TTT`
- `site:arxiv.org "test-time training" "masked autoencoders" ImageNet-C ViT test image`
- `site:arxiv.org "purification" "masked autoencoder" adversarial defense vision transformer patch reconstruction`
- `site:arxiv.org refinement "occlusion" "feature recovery" occluded vision transformer iterative occluded patches recognition`
