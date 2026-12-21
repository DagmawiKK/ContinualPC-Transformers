# Does the paper actually train a ViT by predictive coding?

Targeted evidence checks · 21 December 2026

This supplement tests an important distinction for FabricPC. A direct demonstration needs a vision transformer, iterative inference on internal states driven by prediction errors, and weight updates generated from local errors in the transformer itself. A feedback module may change image representations while the rest of the network learns through conventional backpropagation. That design answers a different question. None of the records checked **in this supplement** establishes all three conditions. The result leaves priority open.

## Closest architectural match

**[NeuroViT, ICIMCIS 2025](https://doi.org/10.1109/ICIMCIS68501.2025.11326933)** combines ViT-Base/16 with saliency guidance, a predictive coding feedback loop, dynamic routing and a prototype classifier. The [authors’ abstract reproduced under citing papers, search for NeuroViT](https://www.researchgate.net/publication/323164927_Deep_Predictive_Coding_Network_for_Object_Recognition) reports 94.67% accuracy for four retinal classes and 94.91% in an ablation involving saliency guidance and predictive feedback. The abstract alone cannot isolate the effect of feedback or establish the learning rule. The [conference record on SINTA](https://sinta.kemdiktisaintek.go.id/authors/profile/6766164) confirms the title and venue. **Awaiting full text** to locate the state update, identify trainable backbone parameters and check whether gradients traverse multiple transformer blocks. Treat this as prior work on incorporating PC into vision transformers.

## Closest learning rules

- **[Pinchetti et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/08f9de0232c0b485110237f6e6cf88f1-Abstract-Conference.html)** train a causal language transformer using PC. [Section 4.3 and Figure 7](https://arxiv.org/pdf/2211.03481#page=8) use a single block, one head, width 128 and a subset of the One Billion Word Benchmark. Categorical modeling of softmax outputs and KL-based PC yielded test perplexity around 176 versus 590 for conventional PC and 163 for BP. The authors tune the methods individually and allow repeated weight updates for KL-based PC. This motivates testing attention error models under matched budgets. Perplexity does not translate into image accuracy.
- **[Augmented Lagrangian Predictive Coding, 2026 preprint](https://arxiv.org/html/2605.31022v1)** compares residual MLPs on MNIST and Fashion-MNIST. Figure 3 shows layerwise transport at initialization for one Fashion-MNIST example. Its nonlinear width and depth sweeps and linear-network convergence analysis answer distinct questions. The [revised paper, Table 2](https://arxiv.org/pdf/2605.31022#page=24) additionally tests ResNet-18 on CIFAR-10 and Tiny ImageNet. A direct extension would trace credit throughout ViT training, reporting attention and patch projection separately.
- **[μPC, first posted 2025](https://arxiv.org/html/2505.13124v1)** studies residual-network scaling and identifies transformer extension as future work. Include a depth-aware standard PC baseline before attributing early-layer gains solely to multiplier dynamics.

## Why a keyword match can mislead

| Record | What the methods or results show | Screening decision |
|---|---|---|
| [Closed-form feedback-free learning with forward projection, Nature Communications 2026, Table 1](https://nul.repository.guildhe.ac.uk/id/eprint/2728/1/s41467-026-69161-1.pdf#page=4) | The CIFAR2 ViT row reports forward projection, random features and BP. The CIFAR-10 PC value of 28.5% belongs to a CNN. | Exclude as evidence of PC-trained ViT accuracy. |
| [NeuralVisionNet, 2026, methods](https://doi.org/10.3389/fncom.2026.1781080) | Video Swin supplies features for a probabilistic anticipation model trained with a variational objective and reconstruction. | Related visual prediction architecture. The objective alone does not establish local PC training. |
| [PixelPrune, 2026, abstract and §4](https://arxiv.org/pdf/2604.00886) | A training-free compression step reduces visual token counts in document and interface tasks. | Exclude from local learning evidence. |

## Supplementary search log

The following targeted searches supplemented the main review. Discovery used ranked results and full-text snippets. These overlapping searches supply leads only and should not be added to database counts. The OpenAlex site query used a web index and is separate from any API export. Years were screened manually. Versions of the same paper are discussed together.

**Web discovery, selected queries as submitted**

- `"predictive coding" "vision transformers" local learning predictive coding networks ViT`
- `"predictive coding" "vision transformer" PCN training backpropagation transformer predictive coding algorithm local`
- `"predictive coding transformer" visual ViT predictive coding`
- `"PC-Transformer" "predictive coding" local learning attention transformer arxiv`
- `"predictive coding" "vision transformer" predictive feedback attention "predictive coding networks" site:openreview.net`
- `"predictive coding" transformer "vision" predictive neural coding backpropagation ViT site:openalex.org`
- `"PC-ALM" transformers predictive coding`
- `"NeuroViT" predictive coding 10.1109/icimcis68501.2025.11326933`
- `"NeuroViT" "Predictive Coding" retinal "Neuro-Adaptive" accuracy ODIR abstract module`

**arXiv full-text discovery**

- `"predictive coding" AND "vision transformer"`
- `"predictive coding" AND "transformer" AND "local learning"`
- `"predictive coding" AND "ViT" AND "backpropagation"`
