> Original training-focused review, Q1–Q6. See the [expanded review of visual refinement](manuscript.md).

# Local credit assignment in vision transformers trained with predictive coding

*A scoping review of evidence from 2020–2026 and implications for FabricPC*

## Abstract

**Objective.** We asked whether published work demonstrates local predictive coding (PC) updates to both patch embeddings and attention weights in a vision transformer (ViT), and what evidence supports using augmented Lagrangian predictive coding (PC-ALM) for that purpose.

**Methods.** We mapped records indexed by OpenAlex from 1 January 2020 through 21 December 2026. Six queries covered vision transformers, predictive coding, local learning, and credit assignment. Targeted publisher and proceedings searches supplemented the database search. We classified evidence by architecture, learning rule, and the extent of source verification. We used narrative synthesis because the studies measured different outcomes.

**Results.** The searches yielded 676 records and 624 distinct OpenAlex identifiers. We selected 43 records for a targeted evidence map. Three concerned visual transformer candidates, five focused on transformer learning, and 35 addressed related mechanisms or controls. NeuroViT applied a residual transformation after the encoder and specified no local backbone learning rule. PC studies demonstrated transformer learning on language tasks. In a separate ResNet-18 comparison, PC-ALM improved CIFAR-10 test accuracy by 18.25 percentage points over standard PC and remained 16.26 points below backpropagation (BP).

**Conclusion.** The mapped evidence leaves open whether a fixed number of local inference steps can deliver useful credit to both patch and attention weights in a ViT. A decisive comparison should isolate the multiplier, measure the direction of parameter updates throughout training, and test whether early features contribute to held-out performance.

## 1. Introduction

A [vision transformer](https://arxiv.org/abs/2010.11929) divides an image into patches, projects them into tokens, adds positional information, and repeatedly mixes information across tokens through attention. A classifier reads the resulting representation. An improvement in classification can arise from a better readout even when the initial patch projection changes little. This makes the patch projection a particularly informative place to study how the label influences learning.

In predictive coding, an internal activity can move during inference. Its discrepancy from a local prediction contributes to a weight update. In a deep graph, a classification error must influence several intermediate activities before it can change the earliest weights. Residual connections complicate the interpretation. A message can travel through an identity connection while providing little information to the attention parameters in the parallel branch [P11, P22].

The literature uses *predictive coding* for several distinct operations. A model may compress predictable patches, forecast future frames, refine activations through feedback, or learn weights by minimizing local prediction errors. Only the last use directly addresses the training question. We therefore ask three questions.

1. Which visual transformers demonstrate iterative PC inference and local updates to the patch projection and attention weights?
2. What do transformer and residual-network experiments establish about credit assignment under finite inference budgets?
3. Which comparisons can distinguish a multiplier effect from changes in scaling, update order, or computation?

Paper identifiers P01–P43 refer to the [annotated bibliography](README.md#annotated-reading-list). The [evidence table](papers.csv) links each record to its source and marks the level of access.

## 2. Methods

### 2.1 Review design and eligibility

We used the [PRISMA 2020 flow framework](https://www.prisma-statement.org/prisma-2020-flow-diagram) to report record counts and the [PRISMA extension for scoping reviews](https://www.prisma-statement.org/scoping) to organize the questions, selection process, and synthesis. This is a retrospective account of a targeted evidence map. No protocol was registered.

Direct evidence required a transformer operating on visual patches, iterative correction of internal states by prediction errors, and evidence that local error signals train both the patch and attention projections. We defined locality at the factor boundary. A factor can compute a derivative through its own operations using its inputs, parameters, and incoming messages. Differentiating the classification loss through a chain of transformer blocks would violate this definition. Attention can mix information across tokens within one factor, so factor locality alone establishes no claim about synaptic locality.

We retained related studies when they informed the architecture, inference dynamics, credit measurement, or interpretation of a comparator. We also kept close keyword matches to show why feedback, compression, or forecasting alone cannot establish the learning rule. We allowed preprints, conference papers, and journal articles. A record could inform more than one question but received one primary topic for counting.

### 2.2 Sources and search strategy

We searched OpenAlex on 21 December 2026. The [search log](searches.csv) contains the filters, dates, API URLs and pagination. We also checked selected papers through arXiv, OpenReview, conference proceedings and publisher records, including MIT Press, PLOS and Nature. The [supplementary log](direct-evidence.md#supplementary-search-log) describes targeted discovery. These checks informed interpretation and supplied context outside the numbered corpus. We did not add ranked web results to the OpenAlex denominator.

| Search | Scope | Hits | Records in map |
|---|---|---:|---:|
| Q1 | Predictive coding and ViT terms in titles or abstracts | 7 | 2 |
| Q2 | Predictive coding and transformers or self-attention | 164 | 7 |
| Q3 | Predictive coding and deep learning, credit assignment or PC networks | 263 | 39 |
| Q4 | Predictive coding, visual processing and neural networks | 60 | 4 |
| Q5 | Predictive coding networks and ViT terms in indexed full text | 182 | 0 |
| Q6 | Alternative PC terms, vision transformers and local training | 0 | 0 |

The last column counts membership in each query. A single record can occur in several rows. Q3 supplied 39 of the 43 mapped records, showing how strongly the final sample reflects the broader PC literature.

### 2.3 Selection and data collection

We merged repeat OpenAlex identifiers, used automated keyword tags and selected records for targeted review. We recorded title, authors, year, indexed venue, source links, access level, topic and an interpretive note. For the closest candidates we checked architecture, task, learning rule, and what the experiment actually measured. PDF searches included *vision transformer*, *ViT*, and *patch embedding*. We inspected relevant passages, tables and appendices where available. The process did not include independent duplicate screening or a complete eligibility assessment of every report.

**Figure 1. Record selection and source access**

~~~mermaid
flowchart TD
    A["OpenAlex hits across six searches · 676"] --> B["Unique OpenAlex IDs · 624"]
    A --> C["Repeated IDs removed · 52"]
    B --> D["Selected for evidence map · 43"]
    B --> E["Outside targeted map · 581"]
    D --> F["PDF searched · 33"]
    D --> I["Full paper reviewed · 1 (NeuroViT)"]
    D --> G["Publisher methods checked · 1"]
    D --> H["Abstract-level assessment · 8"]
~~~

The 581 records outside the map comprise 329 outside the targeted shortlist, 139 other PC titles, 55 unresolved title-only records, 36 contrastive PC tags, 18 other vision keyword matches, and four individual cases concerning weather, a broad synthesis, segmentation, and diffusion. These are [screening tags](screening.csv). The 55 unresolved titles and the separate weather record without an abstract illustrate the limits of this screening. The flow counts records. Distinct records can describe overlapping studies or publication versions.

### 2.4 Synthesis

We grouped findings by the mechanism being tested. We preserved reported endpoints, evaluation splits, and training budgets when quoting quantitative results. Percentage-point differences use subtraction of reported means. No estimate combines results across studies. We did not conduct a formal risk-of-bias or certainty assessment. Source access describes what we could verify, independently of study quality.

## 3. Results

### 3.1 Visual transformer candidates

The narrow title and abstract query returned seven records. Three concerned contrastive predictive coding, one concerned weather forecasting, and one was a broad synthesis. The two remaining records were NeuroViT and PixelPrune. A broader search identified NeuralVisionNet.

| Candidate | Role of prediction | Evidence for local ViT learning |
|---|---|---|
| [NeuroViT, P01](https://doi.org/10.1109/ICIMCIS68501.2025.11326933) | Residual transformation of the final class token | The full paper describes fine-tuning and gives no local PC updates for encoder weights. |
| [PixelPrune, P02](https://arxiv.org/abs/2604.00886) | Predictable patches are removed before visual encoding | The reported operation changes the token stream. It does not demonstrate local updates to the encoder. |
| [NeuralVisionNet, P03](https://doi.org/10.3389/fncom.2026.1781080) | Video Swin features support probabilistic visual anticipation | The described forecasting objective leaves local training of patch and attention projections unestablished. |

NeuroViT Table II reports 94.67% for the full model and 94.91% separately without PCFL and without SGAP. Section IV.A gives eight epochs for the full model and six for ablations. This limits attribution of the small difference to either module.

[HERT](https://amolkelkar.me/projects/hierarchical-predictive-coding-transformer/) explores next-layer prediction and residual propagation. The author's public materials describe multiple variants and staged training. They leave the iterative state equations and gradient boundaries unresolved. We treat HERT as supplementary project evidence outside the indexed sample. See the [comparison with FabricPC](direct-evidence.md#neurovit-hert-and-fabricpc).

### 3.2 What transfers from transformer studies?

The five transformer learning records [P04–P08] span different mechanisms. A related graph study [P24](https://arxiv.org/pdf/2103.04689) tested a single transformer layer on randomly generated inputs. This provides a precedent for checking derivatives before studying image classification.

[Pinchetti and colleagues, P05, Figure 7](https://arxiv.org/pdf/2211.03481#page=8) reported mean test perplexities of 590.08 for conventional PC, 175.90 for distribution-aware PC, and 162.64 for BP over ten seeds. Lower perplexity indicates better language prediction. The comparison motivates studying how a normalized attention distribution is modeled. Differences in tuning and repeated weight updates leave the size of the independent distributional effect uncertain.

Incremental PC [P06] changed when parameters were updated and included BERT-style language models. [Innocenti and colleagues, P07, Figure 4](https://arxiv.org/pdf/2602.07697#page=8) measured agreement between PC and BP gradients during training of a 12-block, eight-head transformer on Tiny Shakespeare. Circular PC [P08] repeatedly applied a causal transformer block. These studies distinguish three quantities that can otherwise be confused in reports of depth — the number of parameterized blocks, the number of times a block executes, and the number of inference steps.

The [stage-boundary PC-ALM preprint, P04](https://doi.org/10.21203/rs.3.rs-11059245/v2) is especially relevant. Its abstract describes an exploratory 12-layer transformer comparison with three inference rounds. It reports a relative validation-loss gap of +0.142% versus BP at 2.78 times the serial training time. Penalty-only inference retained much of the benefit. The granularity of the stages matters because a large stage can perform substantial internal differentiation. The result motivates an explicit local-boundary audit and a matched penalty-only control.

### 3.3 Credit transport in residual networks

Of the remaining 35 records, 13 concern transport and scaling [P09–P21], 13 concern locality and inference theory [P22–P34], and nine concern vision and alternative dynamics [P35–P43].

[Seely and Gould, P09, version 2, Table 2](https://arxiv.org/pdf/2605.31022v2#page=24) provide the closest quantitative comparison of the two solvers on natural images. The backbone was ResNet-18. Values below are percentages, with standard deviation across seeds.

| Outcome | Standard PC | PC-ALM | BP | ALM minus PC |
|---|---:|---:|---:|---:|
| CIFAR-10 test, mean over epochs 46–50, three seeds | 55.93 ± 1.85 | 74.18 ± 0.71 | 90.44 ± 0.28 | +18.25 pp |
| Tiny ImageNet validation top-1, epoch 50, five seeds | 12.00 ± 0.95 | 19.72 ± 0.33 | 44.93 ± 0.19 | +7.72 pp |

The gains show that a multiplier can improve an existing PC training procedure on a residual convolutional model. Appendix H also reports sensitivity to displaced initialization. Appendix I limits the convergence argument to linear networks without biases and leaves attention architectures open. The nonlinear ViT question therefore remains empirical.

Several other mechanisms can change early updates. Scaling affects the stability of deep PC networks [P10, P18]. Residual shortcuts can transport error faster than the parameterized branch [P11]. Boundary-first inference changed CIFAR-10 MLP accuracy by 9.77 percentage points in one standard-parameterization comparison [P12]. Meta-PCN uses frozen prediction and feedback operators [P13]. These mechanisms can all change gradient magnitudes while answering different questions about locality and computation.

## 4. Discussion

### 4.1 Why residual energy alone cannot identify learning

Consider one factor with prediction $f_θ(x)$, activity $h$, and signed residual $r=h-f_θ(x)$. Let $C(h)$ represent the downstream cost. With scalar precision $ρ>0$, the augmented objective is

$$
L(h,λ,θ)=C(h)+λ^T r+\frac{ρ}{2}\lVert r\rVert^2.
$$

Holding the current activities and multiplier fixed during the local parameter update gives

$$
\nabla_θ L=-J_θ f_θ(x)^T(λ+ρr).
$$

Here the Jacobian describes how that factor’s prediction changes with its own parameters. Setting the multiplier to zero recovers the quadratic penalty signal. In the augmented method the update $λ_{t+1}=λ_t+αr_{t+1}$ accumulates signed discrepancies within inference [P09].

This distinction matters even in one dimension. Let $x=1$, $f_θ(x)=θx$, $θ=2$, $C(h)=(h-3)^2/2$, and $ρ=1$. For standard PC the derivative with respect to activity is $(h-3)+(h-2)$. It vanishes at $h=2.5$, where the local weight gradient is $-0.5$. At the augmented stationary solution $h=2$ and $λ=1$, the derivative is $-1+1+0=0$. The residual energy is zero, yet the weight gradient is $-1$. A plot of energy alone would hide that signal.

This example separates two questions. A nonzero residual at a standard PC equilibrium is consistent with its objective. Whether a label-dependent signal arrives at an early layer within a short inference budget is a separate dynamical question. A multiplier initialized to zero cannot accumulate a supervised signal before any label-dependent mismatch reaches its factor.

### 4.2 What would establish useful early-layer credit?

A nonzero update establishes activity in the learning rule. Its direction, size and functional effect require separate measurements. A high cosine with BP can coexist with a negligible norm. A large norm can point in a harmful direction. An aggregate gradient at a residual addition can conceal a weak attention branch. The literature on graph inference, equilibrium assumptions and divergence [P22–P29] motivates reporting all three measurements at individual parameter groups.

The proposed experiment below uses BP as a reference on identical weights and inputs. BP agreement measures correspondence to a particular supervised objective. A local method may learn useful features through a different trajectory, so image accuracy and representation controls remain necessary.

### 4.3 Implications for a FabricPC experiment

The following design is a proposal derived from the review. The [companion gap analysis](credit-analysis.md) compares these questions with exploratory FabricPC results and ranks the remaining experiments. No FabricPC training results enter the literature counts.

| Question | Matched comparison | Primary observation |
|---|---|---|
| Does the multiplier help? | Standard PC, PC-ALM with zero dual rate and zero initial multiplier, full PC-ALM, BP | Check that the two penalty-only paths agree before assessing the multiplier. |
| Does credit reach attention? | Separate patch projection, query, key, value, attention output, MLP and readout parameters | First signal arrival, zero-gradient frequency, relative norm and directional agreement with BP. |
| Is the result specific to the budget? | Vary block depth and inference rounds. Match factor evaluations, then compare elapsed time. | Accuracy and agreement as functions of compute and graph distance. |
| Do early changes help classification? | Frozen patch projection, trained projection, post-training reset and a separately fitted linear probe | Held-out accuracy, feature separability and sensitivity to disrupting learned representations. |

Start with MNIST to check numerical behavior and use CIFAR-10 for the main comparison. Pair initialization and minibatch order across at least five training seeds. Match activity normalization, update order, optimizer, loss weights, inference budget, gradient averaging and clipping for the mechanism comparison. Give each method the same tuning budget in a separate practical comparison.

At fixed training checkpoints, evaluate the PC and BP gradients on the same batch at the same parameters. Keep diagnostic BP gradients out of the PC optimizer. Record the gradient before clipping and the realized optimizer step. Define a numerical threshold before analysis, report the proportion below it, and leave cosine undefined when either vector vanishes. Summarize measurements by seed before estimating uncertainty. Repeated batches from one training run are dependent observations.

Use validation data for model selection. Evaluate locked settings on held-out data and report unsuccessful runs alongside completed ones. If the multiplier improves signal arrival alone, the finding concerns transport. An improvement in alignment concerns direction. Claims about generalization require an improvement on held-out images.

### 4.4 Limitations

OpenAlex was the only database with an enumerated retrieval set. The supplemental searches were selective. The broad PC query dominated the sample, and the indexed full-text query yielded no selected records. Keyword filtering may have missed relevant methods described under different terminology or confined to an appendix. Eight records rely on abstracts, including the stage-boundary preprint. HERT also lacks a verifiable public training implementation. The record counts describe this search and cannot estimate the prevalence of local training across all ViTs.

Before asserting priority, the highest-value checks are to seek the HERT trainer and full stage-boundary methods, resolve title-only candidates, follow citations in both directions, and independently repeat screening in additional bibliographic databases. A second reviewer should verify study versions and adjudicate ambiguous learning rules.

## 5. Conclusion

The reviewed literature establishes that predictive coding can train transformer models in language settings and that PC-ALM can improve image classification in residual convolutional networks. The available visual transformer evidence leaves the update path through patch and attention projections unresolved. The clearest contribution for FabricPC would be a controlled demonstration of where label-dependent credit arrives, how the multiplier changes it, and whether those changes improve image classification at a stated computational cost.

## References and supporting data

The [annotated bibliography](README.md#annotated-reading-list) lists all 43 records in citation order. The same identifiers appear in the [evidence table](papers.csv) and [BibTeX library](papers.bib) with the prefix FabricPC. The [search log](searches.csv), [record ledger](screening.csv), and [source checks](direct-evidence.md) document the selection process. The original ViT paper and reporting guidelines linked in the text are contextual references outside the 43-record count.
