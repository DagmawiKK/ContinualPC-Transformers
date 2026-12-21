# Can predictive coding restore corrupted patch representations in vision transformers?

*ViTPC · A scoping review of local learning, visual feedback and image robustness, 2020–2026*

## Abstract

**Objective.** Can an end-to-end predictively coded Vision Transformer use local prediction errors and iterative inference to recover representations affected by corrupted visual patches?

**Methods.** We combined a search for locally trained vision transformers with a targeted extension on predictive feedback, visual robustness, occlusion and energy-based completion. Fourteen OpenAlex queries produced 941 hits and 828 distinct identifiers. The resulting evidence map contains 57 records. We checked additional primary sources through proceedings, journal and preprint searches. We distinguished what each system learns, which information is supplied during inference, and whether it measures recovery of the original image's features.

**Results.** Predictive feedback in convolutional networks has reduced the distance between noisy and clean representations over successive iterations. Energy-based transformers have reconstructed masked patches. Visual transformers have also estimated patch reliability from disagreement with context and recovered occluded features. We found no verified demonstration combining local predictive coding throughout a ViT classifier with blind, fixed-weight restoration of its damaged patch states and a test of their contribution to recognition. NeuroViT applies a residual transformation after the encoder. HERT describes layer-local prediction, but its training code was unavailable for verification.

**Interpretation.** The critical test is whether local inference restores image-specific evidence that the classifier uses. Accuracy alone cannot distinguish this mechanism from ignoring suspicious tokens. The literature supports testing this question and supplies several strong alternatives against which to evaluate it.

## 1. Research question

A damaged image patch can affect both its own token and the other tokens that attend to it. [Guo et al., CVPR 2023](https://ieeexplore.ieee.org/document/10204027/) show that selected patch corruptions can disrupt self-attention. A [related ICCV study](https://openaccess.thecvf.com/content/ICCV2023/papers/Guo_Robustifying_Token_Attention_for_Vision_Transformers_ICCV_2023_paper.pdf) links sensitivity to concentration on a few tokens. A classifier can become more robust by relying on other evidence. Whether it can recover the representation of the damaged region is a separate question.

We use **ViTPC** as a working name for a proposed model. The review asks three subsidiary questions.

1. Which components of a visual transformer have been trained by local predictive coding (PC)?
2. What evidence shows that iterative inference recovers visual features when the model receives an incomplete or misleading observation?
3. Which experiments distinguish specific recovery from attention suppression, generic smoothing, stronger augmentation or extra computation?

We treat a single image with undisclosed corruption locations as the primary task. Providing a mask gives a useful upper-information comparison. It removes the need to identify unreliable observations, which is part of the blind task.

## 2. Methods

### Scope and evidence criteria

We used [PRISMA 2020](https://www.prisma-statement.org/prisma-2020) for selection reporting and [PRISMA-ScR](https://www.prisma-statement.org/scoping) to organize this scoping review. The original question concerned local ViT training. We expanded it after reviewing the first sample, so the extension is exploratory. No protocol was preregistered.

We sought evidence along five dimensions. A direct demonstration would document all five in the same system.

| Dimension | Evidence sought |
|---|---|
| Architecture | An image classifier learns patch projections and uses transformer attention. |
| Learning | Local PC errors update the trainable patch, attention, MLP and classifier factors. Any learned feedback path discloses its update rule. |
| Inference | Repeated updates revise hidden states with weights fixed, using only the damaged image and internal predictions. |
| Recovery | Paired clean and corrupted images allow a comparison of corresponding hidden states at damaged locations before and after inference. |
| Functional value | Restored states improve recognition beyond discarding suspect tokens or spending the same computation elsewhere. |

We use **factor-local** to mean that an update may differentiate the operations within a declared factor, with other factors' states held fixed. Global self-attention still connects spatial positions. Factor-local credit assignment therefore does not establish spatial or synaptic locality. This distinction matters for [P07](https://arxiv.org/pdf/2602.07697), which explicitly discusses the all-token interactions of attention.

Adjacent studies were retained when they supplied a mechanism, measurement, or comparator. We distinguished contrastive predictive coding, prediction of masked content, equilibrium propagation, test-time parameter adaptation, and local PC training. These approaches can solve similar tasks through different learning rules.

### Search and selection

We searched 1 January 2020 through 21 December 2026 in OpenAlex on 21 December 2026. The original [Q1–Q6 search](searches.csv) covered predictive coding, local learning and transformers, including an indexed full-text query. The extension used [Q7–Q14 title and abstract filters](refinement-searches.csv). The linked logs give exact Boolean filters, API requests and per-query counts.

| Extension | Concepts | Hits |
|---|---|---:|
| Q7 | PC and visual transformer variants, including Swin | 9 |
| Q8 | PC and visual occlusion, noise, denoising or attacks | 21 |
| Q9 | ViT and corrupted or occluded patches or tokens | 13 |
| Q10 | ViT and feedback, predictive processing or energy minimization | 12 |
| Q11 | ViT, degradation and feature recovery or test-time refinement | 3 |
| Q12 | Energy transformers and completion or associative memory | 13 |
| Q13 | Transformers and visual occlusion, patch or token recovery | 20 |
| Q14 | Predictive coding or processing with attention and robustness terms | 174 |

**Figure 1. Selection flow for the two linked searches**

~~~mermaid
flowchart TD
    A["Original search · 676 hits"] --> B["624 distinct IDs"]
    C["Extension · 265 hits"] --> D["255 distinct IDs"]
    B --> E["Union · 828 IDs after 51 shared IDs"]
    D --> E
    E --> F["57 mapped records"]
    E --> G["771 outside the targeted sample"]
    F --> H["43 original records"]
    F --> I["14 additions · 11 new IDs and 3 reconsidered"]
~~~

The [first ledger](screening.csv) records automated tags and targeted selection. In the [extension ledger](refinement-screening.csv), five records were already mapped, 14 were added, and 236 remained outside the focused sample, including 38 with title-only information. Three additions had appeared in the original search and became relevant under the expanded question. We deduplicated database IDs. A distinct ID does not guarantee an independent experiment.

We extracted the training rule, input information, state or parameter changes, and outcome where available. After full-text assessment of NeuroViT (P01), the original 43 records comprise 33 PDF searches, one full-paper review, one publisher methods check and eight abstract-level assessments. The 14 additions include three PDF methods checks and eleven abstract-level entries. Metadata and individual access levels appear in [P01–P43](papers.csv) and [R01–R14](refinement-papers.csv). The updated ledgers therefore contain 19 abstract-level entries across 57 records. A public project page and its figures were reviewed separately for HERT.

We separately followed ranked web leads and checked primary sources. [Training](direct-evidence.md), [visual feedback](feedback-evidence.md) and [transformer repair](repair-evidence.md) notes document these searches. ORFormer and the Convergent Energy Transformer are important supplementary comparisons outside the numbered database sample. We did not pool outcomes or calculate an overall treatment effect because training supervision, tasks, damage and metrics differ.

## 3. Findings

### 3.1 The closest training precedents

[NeuroViT, P01](https://doi.org/10.1109/ICIMCIS68501.2025.11326933) uses a pretrained ViT-B/16 for retinal classification. Figure 1 places the feedback operation after the 12 encoder blocks. Equations 2–3 transform the final class-token vector $f$ into $f+0.05(f-\tanh f)$ using the coefficient shown in the diagram. This operation has no independent prediction of a patch and no specified return path to earlier activities. Section IV.A describes fine-tuning with AdamW and layer-wise rates. The published method supplies no iterative PC learning rule for the backbone. The optimizer alone cannot determine the differentiation path.

Table II reports 94.67% accuracy for the full model and 94.91% in each of two separate ablations, one removing PCFL and one removing saliency guidance. The full and ablated models trained for eight and six epochs respectively. The 0.24-point difference, about two images on the reported split, cannot establish a reliable effect. Figure 4 measures residual magnitude under Gaussian noise. A trajectory of clean-versus-damaged patch distances would answer a different question.

[HERT](https://amolkelkar.me/projects/hierarchical-predictive-coding-transformer/) explores next-layer prediction and residual propagation. The author's public materials describe multiple variants and staged training. They leave the iterative state equations and gradient boundaries unresolved. We treat HERT as supplementary project evidence outside the indexed sample.

FabricPC provides a concrete implementation comparison outside the literature sample. Its PC path iteratively updates hidden states and computes local parameter derivatives throughout the backbone. In PC-ALM, the state, dual and scale are held fixed during each local weight derivative. Attention still mixes tokens and differentiates its internal operations. This establishes the scope of the implementation's factor locality. The [method audit](direct-evidence.md#neurovit-hert-and-fabricpc) distinguishes these training operations from the proposed label-free correction of damaged features.

[PixelPrune, P02](https://arxiv.org/abs/2604.00886) removes redundant patches before encoding. [NeuralVisionNet, P03](https://doi.org/10.3389/fncom.2026.1781080) uses visual features for probabilistic anticipation. Neither operation by itself establishes PC learning of visual attention.

Transformer PC learning has precedents in [language modeling, P05](https://arxiv.org/pdf/2211.03481), [incremental PC, P06](https://arxiv.org/pdf/2212.00720) and [gradient-alignment experiments, P07](https://arxiv.org/pdf/2602.07697#page=8). The [PC-ALM paper, P09](https://arxiv.org/pdf/2605.31022v2#page=24) reports 74.18% versus 55.93% standard PC accuracy on CIFAR-10 using ResNet-18. These findings concern learning. A multiplier that helps a label reach early weights during training does not supply a missing visual observation at test time. The [training review](training-review.md) details the evidence for credit transport.

### 3.2 Visual refinement already has direct precedents

**Hidden-state recovery under noise.** [Predify, P41, Figure 2d](https://proceedings.neurips.cc/paper_files/paper/2021/file/75c58d36157505a600e0695ed0b3a22d-Paper.pdf) compared representations from clean and noisy versions of ImageNet images at successive timesteps. Normalized correlation distance decreased across encoders in VGG16 and EfficientNetB0. Feedforward weights were frozen during feedback training. This is direct prior art for measuring iterative recovery. [Alamia et al., P42](https://doi.org/10.1016/j.neunet.2022.10.020) also report stronger reliance on feedback with increasing noise, particularly in lower layers of deeper convolutional models.

**Recovery from partial evidence.** [R02, Figure 8](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1207361/full) measured the reconstruction error inside occluded regions in moving-digit sequences using a generative hierarchy trained by local prediction errors. [ProcNet, R01](https://arxiv.org/pdf/2310.18009) studied transient occlusion in pose estimation and segmentation with convolutional recurrence and backpropagation. Temporal context can supply information missing from one frame. [PC graphs, P23](https://arxiv.org/pdf/2201.13180) also show that observed pixels can constrain missing ones. These designs motivate a single-image test with a separate known-mask condition.

**Energy-based patch completion.** [Energy Transformer, R04, Figure 3](https://arxiv.org/pdf/2302.07253) shows ImageNet reconstructions after 12 iterations with 50% of patch tokens explicitly masked. [Høier et al., ICLR 2026 workshop](https://openreview.net/pdf?id=Qrfml76eWJ) report training a convergent variant by equilibrium propagation for masked image completion. This is a close precedent for energy-based visual inference with local learning. Its abstract establishes a different learning rule and a masked completion task. An image reconstruction can be plausible without restoring the particular hidden state used by a classifier.

### 3.3 The strongest transformer alternatives

| Comparator | Demonstrated mechanism | Question it forces ViTPC to answer |
|---|---|---|
| [RSPC, R03](https://ieeexplore.ieee.org/document/10204027/) | Learns challenging patch corruptions and aligns clean and corrupted intermediate ViT features during training. | Does inference add recovery beyond a strong first pass trained for invariance? |
| [ORFormer, Fig. 3 and Eq. 8](https://arxiv.org/pdf/2412.13174) | Compares each patch with a context messenger, estimates occlusion, gates suspect sources and recovers features for facial landmarks. | Do repeated PC corrections outperform one learned context-based recovery pass? |
| [RCFormer, R05](https://doi.org/10.5244/c.40.235) | Uses visibility-aware context, gating and spatial residual correction for landmark recovery. | Does error-driven refinement improve on a reliability-aware correction mechanism? |
| [PhiJEPA, R06](https://arxiv.org/abs/2611.27516) | Predicts hidden tokens from degraded context and maps predictions to clean teacher tokens. | How much benefit requires paired clean targets or a teacher during training? |
| [Test-Time Training with Masked Autoencoders](https://arxiv.org/abs/2209.07522) | Adapts parameters using a self-supervised test-image loss. | Can revising states alone recover features with unchanged parameters? |

Additional records cover adversarial purification and defense [R07–R09], recovery for person and vehicle identification and facial expression recognition [R10–R12], energy-based reconstruction [R13] and robot detection [R14]. See the [annotated extension](README.md#added-readings-on-robustness). They highlight differences in output task and auxiliary information. A gain against random patch noise does not establish robustness to adaptive adversarial perturbations.

## 4. Interpretation

**The proposed contribution is a test of a mechanism.** Existing work already supports contextual patch prediction, error-dependent reliability, recurrent restoration and local learning in related settings. The unresolved question is whether a locally PC-trained visual classifier can use its own inference dynamics to restore image-specific representations at unknown damaged locations, and whether the classifier benefits from those restored states.

The comparison must separate prevention, suppression and recovery. A model trained to ignore noise can begin close to the clean representation. A token gate can prevent contamination elsewhere without reconstructing anything. A recurrent model can move towards a generic class prototype and still lose image-specific information. Each can raise accuracy. Only paired feature trajectories, specificity checks and interventions on recovered states can distinguish these explanations.

A discriminative PC model initialized at its own forward predictions may have zero hidden error with an unclamped output. Repeating this computation alone supplies no evidence about corruption. A candidate extension learns an independent contextual prediction of a patch from other observations. The [gap analysis](gap-analysis.md) specifies how to test that extension, its locality, and the risk of self-copying.

## 5. Limitations

OpenAlex was the only enumerated database. Query Q14 was broad enough to retrieve unrelated uses of predictive processing. The sample was selected through keyword and targeted relevance checks, without independent duplicate screening, complete full-text adjudication or a formal bias assessment. Several close comparisons rely on abstracts. The search cannot establish priority or the absence of another implementation. Before a priority claim, seek HERT's variant-specific training code and any NeuroViT implementation, check full workshop and preprint versions, follow forward and backward citations, and repeat screening in additional databases. The proposed ViTPC recovery experiment has yet to be run.

## 6. Conclusion

The literature supports testing local predictive refinement in vision transformers. The strongest evidence would be recovery of the correct damaged patch features with limited drift elsewhere, followed by a demonstrable contribution of those recovered states to recognition. If the model succeeds only when given a mask, the finding concerns completion. If it improves recognition by downweighting unreliable tokens, the finding concerns robust attention. Each outcome answers a different question.
