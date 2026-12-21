# Can predictive coding train a vision transformer locally?

**FabricPC literature review • 21 December 2026 • PRISMA 2020–informed evidence map**

The strongest research question is whether **local multipliers improve credit to the patch projection and attention branches at a fixed inference budget**, and whether those changes help image classification. The search located prior work on each ingredient. **No paper in this map verified all three together** — a patch-based vision transformer, iterative predictive coding (PC) inference inside its backbone, and local weight updates to the patch and attention projections. NeuroViT transforms the class token after encoding. HERT remains a [supplementary lead](direct-evidence.md#neurovit-hert-and-fabricpc). A claim of being first would be premature.

[Read the review manuscript](training-review.md) · [Research gaps and FabricPC evidence](credit-analysis.md) · [Annotated records](papers.csv) · [BibTeX](papers.bib) · [Search queries](searches.csv) · [Screening ledger](screening.csv) · [Additional source checks](direct-evidence.md)

## What has already been demonstrated?

| Evidence | Finding | Implication for FabricPC |
|---|---|---|
| [NeuroViT, ICIMCIS 2025](https://doi.org/10.1109/ICIMCIS68501.2025.11326933) | A residual transform follows ViT-B/16. Full model 94.67%, without PCFL 94.91%, separately without SGAP 94.91%. | No local encoder training rule appears in the paper. The ablations used fewer epochs. |
| [Salvatori et al., AAAI 2022, appendix](https://arxiv.org/pdf/2103.04689) | The transformer check uses one layer and randomly generated data. | Derivative agreement on synthetic inputs is a useful implementation check. Image learning requires another experiment. |
| [Pinchetti et al., NeurIPS 2022, Fig. 7](https://arxiv.org/pdf/2211.03481#page=8) | On conditional language modeling, test perplexity was 590.08 for conventional PC, 175.90 for KL-based PC and 162.64 for BP across ten seeds. Lower is better. | The error model matters for softmax. The training schedules also differed. Test the error model and update count independently. |
| [Salvatori et al., ICLR 2024](https://arxiv.org/pdf/2212.00720) and [Innocenti et al., Fig. 4](https://arxiv.org/pdf/2602.07697#page=8) | Incremental PC includes BERT-style models. The width–depth study measured gradient alignment during training on a 12-block Tiny Shakespeare transformer. | Transformer training and gradient logging both have precedents. Analyze the specific visual pathways, including patch credit and residual branches. |
| [Lex, Research Square v2](https://doi.org/10.21203/rs.3.rs-11059245/v2) | An exploratory stage-boundary PC-ALM study reports a relative validation-loss gap of +0.142% versus BP at 2.78 times the serial cost. The abstract says penalty alone retained much of the benefit. | High-priority preprint to verify. Stage-level updates can hide substantial within-stage BP. Include an otherwise identical zero-multiplier arm. |
| [Li, hidden-state update order](https://arxiv.org/pdf/2609.00686) | On CIFAR-10 MLPs, the paper reports a 9.77 percentage point gain for boundary-first PC under standard parameterization. The separate 5.51-point result uses a PC–BP hybrid under μ-parameterization. | Update order is a competing explanation. Keep schedules matched in the first comparison. |
| [Chang et al., deeper PC](https://arxiv.org/pdf/2506.23800) and [Meta-PCN, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/319e084cd710c3db50a9f9dd7a02a9a8-Paper-Conference.pdf) | Residual routes and main branches can propagate errors at different speeds. Meta-PCN instead fixes forward predictions and feedback operators in its inference rule. | A strong signal at a residual sum can coexist with a weak attention update. Inspect each branch and document what remains fixed. |

### The PC-ALM result to compare against

[Seely and Gould, revised November 2026, Appendix G, Table 2](https://arxiv.org/pdf/2605.31022v2#page=24) report the following results on **ResNet-18**. Each entry is a percent, mean ± standard deviation across training seeds.

| Endpoint | Standard PC | PC-ALM | BP | ALM gain over PC |
|---|---:|---:|---:|---:|
| CIFAR-10 test, last five epochs averaged, 3 seeds | 55.93 ± 1.85 | 74.18 ± 0.71 | 90.44 ± 0.28 | 18.25 pp |
| Tiny ImageNet validation top-1, epoch 50, 5 seeds | 12.00 ± 0.95 | 19.72 ± 0.33 | 44.93 ± 0.19 | 7.72 pp |

PC-ALM improved both endpoints, while CIFAR-10 accuracy remained 16.26 points below BP. [Appendices H–I](https://arxiv.org/pdf/2605.31022v2#page=25) identify initialization sensitivity, finite inference time and the scope of the convergence proof. The proof covers linear, bias-free networks. The authors leave attention architectures to future work. The results justify a ViT experiment without predicting its accuracy.

With residual r = h − f(parent), the local signal in the unit-scale quadratic model is ρr for standard PC and λ + ρr for PC-ALM. Updating λ by adding αr lets a past mismatch influence the next update even when the current residual becomes small. This suggests a measurable distinction. **Residual energy alone cannot show whether a parameter receives useful credit.** Record the multiplier, the combined signal, and the actual weight gradient. The BP correspondence is an equilibrium result. At finite time a large signal can still point the wrong way.

## Recommended first experiment

1. **Isolate the multiplier.** Use identical ViTs, batches, initial parameters, activity initialization, optimizer, normalization, gradient averaging, loss weights and inference schedule. Compare standard PC, the ALM implementation with α = 0 and λ initialized to zero, full PC-ALM, and BP. Verify the first two agree numerically under identical settings before interpreting a gain. Separately allow equal tuning budgets for each method.
2. **Vary distance and time.** Start with MNIST for correctness and CIFAR-10 for the main test. Use 2, 4 and 8 transformer blocks. Count synchronous factor-to-factor hops D along the shortest supervised route to each parameter. Try budgets near D/2, D and 2D. If a synchronous solver cannot yet transmit information to the patch projection, both methods may give zero. Compare matched factor evaluations and then matched wall time.
3. **Measure the learning path.** At initialization and regular training checkpoints, compute a BP reference on the same weights and batch solely for diagnosis. For patch projection, Q/K/V, attention output, both MLP projections and head, record first nonzero step, fraction below a declared threshold, gradient norm relative to BP, cosine and actual update size. Leave cosine undefined for zero vectors. Log residual, multiplier and branch-specific message norms separately. Recompute in higher precision on a subset to check underflow.
4. **Check whether the features matter.** Include frozen-patch training, a post-training patch reset and a separately trained linear probe on fixed representations. Reset sensitivity alone can reflect feature co-adaptation. Keep probes outside the training loop. Audit that gradients never cross detached factor boundaries during PC training. State how much autograd occurs inside each factor.
5. **Decide in advance.** Pair at least five seeds, use validation for selection, and reserve test evaluation for locked settings. Report paired seed differences, uncertainty, failed runs, total time and full accuracy curves. Primary endpoints are CIFAR-10 test accuracy and patch-gradient alignment with zero coverage reported beside it. If only coverage improves, claim earlier signal arrival. If alignment also improves, claim better directional agreement. A generalization claim requires held-out gains.

These are proposed experiments. This review did not launch training.

## Search and selection

Reporting follows the structure of the [PRISMA 2020 statement](https://www.prisma-statement.org/prisma-2020) and [flow diagram](https://www.prisma-statement.org/prisma-2020-flow-diagram). This is a targeted scoping pass. The 43 records include comparator methods, theory and boundary cases. They are not 43 direct implementations.

**Population and rule.** Image or video patches must enter a vision transformer. For direct evidence, the paper must demonstrate iterative hidden-state error correction plus updates to trainable backbone weights from local PC signals. Require details of gradients through attention and patch embedding. Classify frozen encoders, feedback-only modules, compression, contrastive predictive coding, masked prediction, energy transformers trained with equilibrium propagation and language transformers separately. Include adjacent work for experimental controls, stability, scheduling, locality or model design. No publication-status filter. Preprints and indexed proceedings versions can differ.

**OpenAlex, 1 January 2020 through 21 December 2026.** The [exact filters and API links](searches.csv) include both pages of Q3. The first four searches use title and abstract. Q5 searches indexed full text and Q6 broadens the terminology.

| Query | Concepts | Records |
|---|---|---:|
| Q1 | Predictive coding with vision transformer variants or ViT | 7 |
| Q2 | Predictive coding with transformers or self-attention | 164 |
| Q3 | Predictive coding with BP, credit, local learning, deep networks or PCNs | 263 |
| Q4 | Predictive coding with vision and deep or recurrent networks | 60 |
| Q5 | Full text containing predictive coding networks and ViT terms | 182 |
| Q6 | Alternative PC terms with vision transformers and local training terms | 0 |

**Selection flow.** 676 hits → 52 repeat OpenAlex IDs removed → 624 unique records tagged → 581 outside the targeted map → 43 mapped. Of those, 33 PDFs were searched, NeuroViT was reviewed in full, one publisher methods section was checked, and eight records rely on abstracts. Full-text checks included searches for vision transformer, ViT and patch embedding, plus targeted reading of key experiments. The 581 comprise 329 outside the shortlist, 139 other PC titles, 55 unresolved title-only records, 36 contrastive PC hits, 18 other vision keywords and four individually tagged cases. These are screening tags, not adjudicated full-text exclusions. IDs deduplicate database records only. The final bibliography has distinct titles and links.

**Supplementary checks.** Targeted web searches covered arXiv, OpenReview, NeurIPS, ICLR, Nature, MIT Press and PubMed. See the [additional log](direct-evidence.md). Examples include [Nature Neuroscience on prospective configuration](https://www.nature.com/articles/s41593-023-01514-1), [Neural Computation on compute and locality](https://doi.org/10.1162/neco_a_01620), and [PLOS ONE on gradient equivalence](https://doi.org/10.1371/journal.pone.0266102). Supplementary leads do not change the OpenAlex counts. The Nature Neuroscience study provides context outside the 43-record export.

**Remaining uncertainty.** Selection used automated tags and a targeted relevance review. There was no registered protocol, independent duplicate screening, complete full-text eligibility assessment or formal risk-of-bias rating. The full-text index can miss architecture names in appendices. Before a priority claim, seek HERT training code and the full stage-boundary preprint, screen the unresolved titles, perform backward and forward citation chasing, and repeat searches independently in IEEE Xplore, Scopus or Web of Science. Results span incompatible datasets, budgets and estimands, so no pooled accuracy was calculated.
