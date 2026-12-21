# Predictive feedback and recovery of corrupted visual representations

Supplementary prior-art checks · 21 December 2026

**The recovery mechanism has precedents.** Predify measured restoration of hidden features under noise, PC graphs completed missing image regions, and the Energy Transformer iteratively reconstructed masked patches. The open question across these sources is whether a ViT trained throughout with local predictive coding can use its own label-free inference dynamics to restore corrupted patch representations and improve recognition when the corruption locations are unknown.

## What the experiments actually establish

| Study and evidence checked | Mechanism and observation | Boundary for the ViTPC claim |
|---|---|---|
| [Choksi et al., Predify, NeurIPS 2021, training procedure and Fig. 2](https://proceedings.neurips.cc/paper_files/paper/2021/file/75c58d36157505a600e0695ed0b3a22d-Paper.pdf) | Feedforward parameters of pretrained VGG16 and EfficientNetB0 were frozen during feedback training. Learned deconvolutions predict lower representations. On ImageNet validation images with Gaussian noise, the authors measured recognition accuracy, reconstruction error and the distance between clean and noisy representations. Figure 2d reports decreasing correlation distance relative to timestep zero across encoders. | Strongest direct precedent for the recovery metric. A comparison with a frozen-backbone feedback variant separates the value of local backbone learning from feedback alone. |
| [Alamia et al., Neural Networks 2023, abstract](https://doi.org/10.1016/j.neunet.2022.10.020) | A shallow CNN, ResNet-18 and EfficientNetB0 relied more on feedback as noise increased on CIFAR-100-C. In deeper models the effect was strongest in lower layers. | Vary severity and measure each layer. Noise-dependent feedback alone cannot demonstrate that damaged patches recover the correct features. |
| [Local minimization of prediction errors, Frontiers in Computational Neuroscience 2023, §3.4, Fig. 8](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1207361/full) | A generative hierarchy trained on moving digits inferred content behind occluders. The authors evaluated mean squared error within the occluded region over ten sequences and compared continuous and static training. | Local error learning and spatially selective visual completion already coexist. Sequential inputs provide evidence unavailable in a single corrupted image. |
| [Salvatori et al., Learning on Arbitrary Graph Topologies via Predictive Coding, reconstruction experiments](https://arxiv.org/pdf/2201.13180) | PC graphs infer missing pixels from the visible half of a held-out image. The paper distinguishes conditioning on observed variables from initialization by a corrupted image and includes a separate label-assisted condition. | Clamping known pixels, refining an unknown corruption and supplying a class label answer different questions. Evaluate them separately. |
| [Hoover et al., Energy Transformer, NeurIPS 2023, Figs. 1 and 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/57a9b97477b67936298489e3c1417b0a-Paper-Conference.pdf) | A recurrent attention block descends a shared token energy. ImageNet validation examples show decoded images after 12 steps with 50% of patch tokens replaced by an explicit learned mask. | Repeated energy-based transformer patch completion is established. The example supplies missing locations and evaluates decoded content. State dynamics alone do not identify a local weight-learning rule. |
| [Guo et al., CVPR 2023, patch-corruption study](https://openaccess.thecvf.com/content/CVPR2023/papers/Guo_Improving_Robustness_of_Vision_Transformers_by_Reducing_Sensitivity_To_Patch_CVPR_2023_paper.pdf) | Patch corruption destabilizes self-attention in the studied vision transformers. | Establishes a competing ViT robustness approach. Better classification could result from ignoring damaged patches. Test whether the representations themselves recover. |

[NeuroViT](https://doi.org/10.1109/ICIMCIS68501.2025.11326933) computes a residual on the final class vector. Figure 4 plots residual magnitude under noise. No feedback path to earlier patches is specified. [HERT](https://amolkelkar.me/projects/hierarchical-predictive-coding-transformer/) shows attention and similarity plots without a paired patch-repair experiment. See the [method audit](direct-evidence.md#neurovit-hert-and-fabricpc).

## A test that distinguishes restoration from suppression

For each image and corruption draw, save the clean forward features before inference. Feed only the damaged image to the model. At each step, compute the distance from each evolving patch token to its corresponding clean feature at the same layer. Report damaged and intact regions separately, using the corruption mask only in the evaluator for the primary test. Keep positions aligned and exclude the class token from regional averages.

- **Recovery.** Report absolute distance and its change from step zero. Compare with a clean image run for the same number of steps, following Predify, to quantify ordinary recurrent drift. Report raw values when the initial distance is near zero.
- **Specificity.** Compare against shuffled clean-image targets at matched positions. Check feature variance and clean accuracy. Uniform smoothing can reduce distances without recovering the correct image. Compare a simple token rejection baseline with learned refinement.
- **Utility.** Measure accuracy and calibration alongside recovery. Freeze parameters at test time. Control for iteration count, latency and feedback parameters. Give the model an explicit mask only in a separate oracle experiment.
- **Attribution.** Compare local PC training and conventional training crossed with feedback enabled and disabled. Train equivalent feedback paths where applicable. Check that disabling feedback does not inadvertently change the initial prediction. Report which factors use local errors and whether any gradients cross factor or iteration boundaries.

## Supplementary search log

Selected web queries used for discovery, with primary paper checks above. Ranked results overlap the main database and one another. This note makes no change to the original OpenAlex denominator. It establishes relevant precedents within the material inspected and cannot establish priority.

- `"predictive coding" "occlusion" object recognition feedback image restoration occluded deep representations cortex predify`
- `"predictive coding" "vision transformers" feedback refinement noise corruption robustness PCN recurrent`
- `"predictive coding" feedback denoising representations image corruption freezing clean representations Predify VGG Alamia noise`
- `"predictive coding" "ViT" transformer feedback top down robustness patches prediction errors reconstruction recurrent networks vision arxiv`
- `"predictive coding" robust degraded feedback representations CIFAR10 Alamia adversarial noise role feedback`
- `"predictive coding" occluded objects recognition feedback predictive coding occlusion 2025 recognition representations deep networks occluded PCNs`
- `site:arxiv.org "predictive coding" robustness occluded patch masked inputs predictive coding reconstruction corrupted image pattern completion inference local learning`
- `site:arxiv.org "predictive coding" recurrent feedback occlusion recognition occluded corruption visual transformers denoising`
- `"Energy Transformer" masked patches denoising associative memories CIFAR occlusion image token reconstruction energy transformer paper 2023 NeurIPS`
- `"predictive coding" feedback "reconstruction" corrupted images partial vision PC graph partial images CIFAR predictions reconstruction associative memory model PCNs`
- `"vision transformer" feedback "predictive coding" "occlusion" robust attention model mask recurrent transformer recurrent ViT repair restoration features`
- `"predictive coding" "occlusion" feedback generative predictive deep networks robust representation completion MNIST CIFAR restoration feedback network`
