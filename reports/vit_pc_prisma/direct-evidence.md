# Does the paper actually train a ViT by predictive coding?

Targeted evidence checks · 21 December 2026

This supplement tests an important distinction for FabricPC. A direct demonstration needs a vision transformer, iterative inference on internal states driven by prediction errors, and weight updates generated from local errors in the transformer itself. A feedback module may change image representations while the rest of the network learns through conventional backpropagation. That design answers a different question. None of the records checked **in this supplement** establishes all three conditions. The result leaves priority open.

## NeuroViT, HERT and FabricPC

The three systems use the word *prediction* at different points in the computation. The question for local learning is which error updates the patch projection and attention weights. The question for visual repair is what can change an already computed patch representation when the label is unavailable.

| Criterion | NeuroViT (P01) | HERT (supplementary project) | FabricPC ViT, PC mode |
|---|---|---|---|
| Evidence inspected | Published full text, figures and tables | Author's description, site metadata and two analysis figures | Graph, training entry point, solver and test source |
| Prediction target | Transform of the final 768-dimensional class token | Next layer's representation, according to the author | Each hidden factor predicts its own output from current parent activities |
| Inference | One residual transformation after the encoder in Figure 1 | Iteration schedule and state equations unavailable | Repeated local state updates with standard PC or PC-ALM |
| Weight learning | Pretrained ViT-B/16 fine-tuning. No local backbone learning rule specified | Several experimental variants. Gradient paths unresolved | Local derivatives for patch, position, attention, MLP, readout and head factors |
| Visual recovery | Gaussian noise versus residual magnitude | Public plots cover attention and representation similarity | Label-dependent training credit measured. Blind test-time correction remains proposed |
| Review decision | Architectural comparator. Does not meet the direct learning criterion as published | Related exploratory work. Insufficient evidence for direct eligibility | Internal implementation reference, outside the literature count |

### NeuroViT — evidence from the full paper

[Imran et al., ICIMCIS 2025](https://doi.org/10.1109/ICIMCIS68501.2025.11326933), printed pp. 754–759. The supplied full text supersedes the initial abstract assessment. We found no matching public training repository. The following assessment applies to the published algorithm.

**Position of the operation.** Section III.C and Figure 1 place a saliency mask before an ImageNet-pretrained ViT-B/16. The 12 encoder blocks produce a class-token vector $f$. A Predictive Coding Feedback Loop (PCFL) transforms it before dynamic routing and prototype classification. Equations 2–3 define the feedback as $\tanh(f)$ and the update as

$$
g(f)=f+\alpha[f-\tanh(f)],\qquad \alpha=0.05\text{ in Figure 1}.
$$

Both terms come from the same vector. The diagram gives no return path to earlier patch states or learned higher-level predictor of those states. Section IV.A describes layer-wise learning rates and AdamW. The choice of optimizer alone cannot identify how gradients were generated. The published method gives neither a hidden-state relaxation schedule nor factor-local parameter derivatives for the encoder. Conventional fine-tuning is consistent with the text. The precise differentiation graph remains unavailable.

**Our mathematical check.** For any coordinate $x$, $g'(x)=1+0.05\tanh^2(x)$. Thus $1\leq g'(x)<1.05$ for finite real inputs. By the mean value theorem each coordinate difference has magnitude at least as large after the same transform is applied to both inputs. Summing squares gives $\lVert g(f)-g(f')\rVert_2\geq\lVert f-f'\rVert_2$. This result applies only to the isolated PCFL, a fixed positive coefficient, two transformed vectors and Euclidean distance. It says nothing conclusive about cosine distance, comparison to an untransformed target, downstream routing or classification. A change in the residual can reflect activation magnitude alone.

**What the experiments establish.** Figure 4 (p. 756) tracks residuals under Gaussian noise. It does not compare corresponding clean and damaged patch representations over iterations. Table II (p. 758) reports separate component removals.

| Configuration | Accuracy | Difference from full model |
|---|---:|---:|
| Full NeuroViT | 94.67% | — |
| Without saliency pathway (SGAP) | 94.91% | +0.24 pp |
| Without feedback (PCFL) | 94.91% | +0.24 pp |
| Without prototypes | 94.31% | −0.36 pp |
| Without routing | 94.55% | −0.12 pp |

Figure 5 totals 844 images, with 799 correct. The observed feedback difference corresponds to roughly two images on that denominator. Section IV.A reports eight epochs for the full model, six for ablations and five for baselines, despite the matched-setup wording in IV.F. Training-seed uncertainty and paired error counts are unavailable. The table supports neither a reliable gain nor a reliable penalty from PCFL.

**Replication cautions.** Equation 6 uses a batch mean, so other images can affect a prediction and the routing operation becomes the identity at batch size one. Equation 4 multiplies by temperature while Figure 1 divides by it. At 0.1 the scales differ by a factor of 100 for the same inner product. Figure 5 contains one diabetic-retinopathy image classified as normal despite the zero-error example in the discussion. These discrepancies warrant checking the implementation before treating it as an exact baseline.

### HERT — public evidence and limits

[Amol Kelkar's project description](https://amolkelkar.me/projects/hierarchical-predictive-coding-transformer/) describes a PyTorch exploration of predicting the next layer's representation and passing residuals. It discusses confidence-gated early exit, difference target propagation, Hebbian updates and locality constraints across variants. Initial staged HERT+CAE runs are reported. The listed CIFAR-10, ImageNet and GLUE pipelines establish the intended scope. They do not supply a completed benchmark comparison.

The [public website source](https://github.com/amolk/amolk.github.io/blob/192a4e5b77794986544eab6a6e73f5f245c354c6/data/projects/hierarchical-predictive-coding-transformer.mdx) labels the project exploratory, sets `is_public: false` and supplies no repository URL. The [attention plots](https://github.com/amolk/amolk.github.io/blob/192a4e5b77794986544eab6a6e73f5f245c354c6/public/images/projects/hierarchical-predictive-coding-transformer/attention-analysis.png) and [biological proxy comparisons](https://github.com/amolk/amolk.github.io/blob/192a4e5b77794986544eab6a6e73f5f245c354c6/public/images/projects/hierarchical-predictive-coding-transformer/hero.png) describe four layers. They cannot establish which gradients crossed layer boundaries. The website snapshot contains no HERT trainer. Searches of the author's GitHub account and project name, Crossref, OpenAlex, DataCite and arXiv located no matching public implementation or paper DOI. This is an access finding, not a judgment about the private algorithm.

To classify HERT, obtain the variant-specific state updates, the source of each local target, the boundaries where differentiation stops, and the parameter update paths from patch embedding through classification. In particular, predicting a neighboring representation does not establish iterative inference, and staged training does not establish simultaneous local correction throughout a ViT. Keep HERT as supplementary project evidence outside the 57 indexed records.

### FabricPC — implementation boundary

At the research branch's implementation base `b311a94`, the [ViT graph](../../fabricpc/nodes/vit.py#L276-L406) includes the patch projection, learned positions and class token, non-causal attention with a residual, two MLP factors, a class-token readout and a weighted classifier. The [demo selects PC and BP separately](../../examples/vit_classification_demo.py#L961-L980). In PC mode the [training entry point](../../fabricpc/training/train.py#L136-L166) passes clamped data and labels to the solver. The optimizer consumes its gradients.

- [Standard PC](../../fabricpc/core/inference.py#L273-L287) infers activities and then evaluates [each factor's parameter partial](../../fabricpc/core/learning.py#L32-L70) at those activities.
- [PC-ALM](../../fabricpc/core/inference_alm.py#L35-L131) forms local residuals, sends derivatives to immediate parents, and stops gradients through activities, duals and scales for parameter learning. Its [iteration loop](../../fabricpc/core/inference_alm.py#L200-L242) updates beliefs and optionally averages local parameter gradients before dual updates.
- [Attention](../../fabricpc/nodes/mha_residual.py#L96-L145) differentiates through normalization, projections, softmax and token mixing inside a factor. The locality claim is at declared factor boundaries. Individual synapses and spatial positions do not operate independently.
- [Existing tests](../../tests/test_local_alm.py#L126-L207) check derivative isolation on a small problem and label-sensitive patch credit in a four-block ViT. These are different tests from recovering damage without labels. The [saved experimental analysis](credit-analysis.md) also separates nonzero gradients from useful features.

The distinguishing evidence in FabricPC is the traceable local learning path through the backbone. Under feedforward initialization, an unclamped output and zero initial residuals, the current classifier can remain stationary even on damaged input. Contextual predictions that can initiate correction without labels are an experimental extension, as described in the [gap analysis](gap-analysis.md).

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
