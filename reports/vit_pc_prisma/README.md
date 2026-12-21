# Can predictive coding train a vision transformer locally?

**FabricPC literature review • 21 December 2026 • PRISMA 2020–informed evidence map**

The strongest research question is whether **local multipliers improve credit to the patch projection and attention branches at a fixed inference budget**, and whether those changes help image classification. The search located prior work on each ingredient. **No paper in this map verified all three together** — a patch-based vision transformer, iterative predictive coding (PC) inference inside its backbone, and local weight updates to the patch and attention projections. One especially relevant paper, NeuroViT, needs full-text verification. A claim of being first would be premature.

[Read the review manuscript](manuscript.md) · [Research gaps and FabricPC evidence](gap-analysis.md) · [Annotated records](papers.csv) · [BibTeX](papers.bib) · [Search queries](searches.csv) · [Screening ledger](screening.csv) · [Additional source checks](direct-evidence.md)

## What has already been demonstrated?

| Evidence | Finding | Implication for FabricPC |
|---|---|---|
| [NeuroViT, ICIMCIS 2025](https://doi.org/10.1109/ICIMCIS68501.2025.11326933) | ViT-Base/16 with predictive feedback on retinal images. The abstract reports 94.67% accuracy and 94.91% for an ablation involving saliency and feedback. | Closest architectural match. Multiple components change, and the abstract leaves the backbone learning rule open. |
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

**Selection flow.** 676 hits → 52 repeat OpenAlex IDs removed → 624 unique records tagged → 581 outside the targeted map → 43 mapped. Of those, 33 PDFs were searched, one further publisher methods section was checked, and nine records rely on abstracts. Full-text checks included searches for vision transformer, ViT and patch embedding, plus targeted reading of key experiments. The 581 comprise 329 outside the shortlist, 139 other PC titles, 55 unresolved title-only records, 36 contrastive PC hits, 18 other vision keywords and four individually tagged cases. These are screening tags, not adjudicated full-text exclusions. IDs deduplicate database records only. The final bibliography has distinct titles and links.

**Supplementary checks.** Targeted web searches covered arXiv, OpenReview, NeurIPS, ICLR, Nature, MIT Press and PubMed. See the [additional log](direct-evidence.md). Examples include [Nature Neuroscience on prospective configuration](https://www.nature.com/articles/s41593-023-01514-1), [Neural Computation on compute and locality](https://doi.org/10.1162/neco_a_01620), and [PLOS ONE on gradient equivalence](https://doi.org/10.1371/journal.pone.0266102). Supplementary leads do not change the OpenAlex counts. The Nature Neuroscience study provides context outside the 43-record export.

**Remaining uncertainty.** Selection used automated tags and a targeted relevance review. There was no registered protocol, independent duplicate screening, complete full-text eligibility assessment or formal risk-of-bias rating. The full-text index can miss architecture names in appendices. Before a priority claim, resolve NeuroViT and the stage-boundary preprint, screen the unresolved titles, perform backward and forward citation chasing, and repeat searches independently in IEEE Xplore, Scopus or Web of Science. Results span incompatible datasets, budgets and estimands, so no pooled accuracy was calculated.

## Annotated reading list

The links lead to papers or publication records. Each note pairs the finding with its experimental relevance. The CSV identifies evidence access for each row.

### Vision transformer candidates

**P01** [NeuroViT: A Neuro-Adaptive Vision Transformer with Predictive Coding for Interpretable Multi-Class Ocular Disease Classification](https://doi.org/10.1109/icimcis68501.2025.11326933) (2025). ViT-Base/16 retinal classification with feedback plus three other modules. Obtain the training equations before concluding that PC trains attention. The combined ablation cannot isolate feedback.

**P02** [PixelPrune: Pixel-Level Adaptive Visual Token Reduction via Predictive Coding](https://doi.org/10.48550/arxiv.2604.00886) (2026). Prunes patches before the visual encoder. A smaller token budget changes compute and gives no evidence of local parameter credit.

**P03** [NeuralVisionNet: a probabilistic neural process model for continuous visual anticipation](https://doi.org/10.3389/fncom.2026.1781080) (2026). Video Swin features support probabilistic anticipation. The variational forecasting objective does not demonstrate local ViT credit assignment.


### Transformer training and credit

**P04** [Local Credit Assignment for CPU Transformers: Readout Consensus and the Cost of Predictive Coding](https://doi.org/10.21203/rs.3.rs-11059245/v2) (2026). Exploratory stage-boundary PC-ALM on a 12-layer transformer. The abstract reports a +0.142% relative validation-loss gap versus BP at 2.78× serial time. Compare penalty alone and disclose stage size.

**P05** [Predictive Coding Beyond Gaussian Distributions](https://doi.org/10.52202/068431-0094) (2022). Conditional language modeling with distribution-specific errors. Test categorical versus Gaussian error at attention softmax while keeping the classifier loss fixed.

**P06** [A Stable, Fast, and Fully Automatic Learning Algorithm for Predictive Coding Networks](https://doi.org/10.48550/arxiv.2212.00720) (2024). Incremental PC changes when weights move. Includes BERT-style language experiments and separate CNN image experiments. Count parameter steps separately from inference steps.

**P07** [On the Infinite Width and Depth Limits of Predictive Coding Networks](https://doi.org/10.48550/arxiv.2602.07697) (2026). Figure 4 tests a 12-block, eight-head character transformer on Tiny Shakespeare. Width affects gradient agreement. Vary width separately from depth.

**P08** [Circular Predictive Coding Unlocks Effective Depth](https://doi.org/10.48550/arxiv.2611.27610) (2026). Circular PC reuses a causal transformer block on TinyStories and WikiText-103. Separate repeated computation from the number of distinct trained blocks.


### Credit transport and scaling

**P09** [Augmented Lagrangian Predictive Coding](https://doi.org/10.48550/arxiv.2605.31022) (2026). PC-ALM integrates signed residuals. Appendix G tests ResNet-18. Appendix I restricts the proof to linear bias-free networks. Measure finite-time alignment and divergence.

**P10** [μPC: Scaling Predictive Coding to 100+ Layer Networks](https://doi.org/10.52202/085713-2923) (2025). Depth-aware scaling for deep residual networks. Check a tuned standard PC baseline under the same initialization.

**P11** [Towards the Training of Deeper Predictive Coding Neural Networks](https://doi.org/10.48550/arxiv.2506.23800) (2026). Residual paths can carry energy faster than main branches. Log each branch before summing messages at an addition.

**P12** [A Study of Hidden-State Optimization Order in Predictive Coding Networks](https://doi.org/10.48550/arxiv.2609.00686) (2026). Boundary-first updates in MNIST and CIFAR-10 MLPs. Compare inference order at matched factor evaluations and track feature change.

**P13** [Stable and Scalable Deep Predictive Coding Networks with Meta-Prediction Errors](https://proceedings.iclr.cc/paper_files/paper/2026/hash/319e084cd710c3db50a9f9dd7a02a9a8-Abstract-Conference.html) (2026). Meta-PCN uses frozen predictions and feedback operators on VGG and ResNet. Distinguish its error recurrence from updating predictions at moving states.

**P14** [ePC: Fast and Deep Predictive Coding in Digital Simulation](https://doi.org/10.48550/arxiv.2505.20137) (2026). Error-based PC changes the numerical representation to combat decay. Use as a computational comparator outside a strict local-state protocol.

**P15** [Error Highways: Scaling Predictive Coding to Very Deep Networks](https://doi.org/10.48550/arxiv.2606.22744) (2026). Explicit routes deliver signals to deep MLPs. Check route lengths and train the main path with and without shortcuts.

**P16** [Accelerated Predictive Coding Networks via Direct Kolen-Pollack Feedback Alignment](https://doi.org/10.48550/arxiv.2602.15571) (2026). Direct Kolen–Pollack feedback targets early-layer attenuation. Direct feedback changes which nodes exchange information.

**P17** [Error-Based Bidirectional Predictive Coding Enables Deep, 4-Bit Predictive Coding Networks](https://doi.org/10.48550/arxiv.2610.15933) (2026). Combines bidirectional PC with error optimization at low precision. Separate arithmetic underflow from true absence of credit.

**P18** [Local Loss Optimization in the Infinite Width: Stable Parameterization of Predictive Coding Networks and Target Propagation](https://doi.org/10.48550/arxiv.2411.02001) (2025). Studies stable local-loss scaling at infinite width. Include representation movement alongside cosine similarity.

**P19** [Faster Predictive Coding Networks via Better Initialization](https://doi.org/10.48550/arxiv.2601.20895) (2026). Activity initialization affects convergence and final performance. Match initial states across methods.

**P20** [Benchmarking Predictive Coding Networks -- Made Simple](https://doi.org/10.48550/arxiv.2407.01163) (2025). PCX benchmarking spans multiple image datasets. Align data splits, compute and reporting conventions.

**P21** [Predictive Coding as a Neuromorphic Alternative to Backpropagation: A Critical Evaluation](https://doi.org/10.1162/neco_a_01620) (2023). Complexity analysis of PC variants. Distinguish parallel depth from serial compute and wall time.


### Locality and inference theory

**P22** [Predictive Coding Approximates Backprop Along Arbitrary Computation Graphs](https://doi.org/10.1162/neco_a_01497) (2022). Graph-based PC approximates BP under stated conditions. Check all outgoing messages at residual forks.

**P23** [Learning on Arbitrary Graph Topologies Via Predictive Coding](https://doi.org/10.52202/068431-2770) (2022). General PC graph topologies allow different observation patterns. Specify which inputs and labels are clamped.

**P24** [Reverse Differentiation via Predictive Coding](https://doi.org/10.1609/aaai.v36i7.20788) (2022). Single-layer transformer on random inputs, in addition to other architectures. Use a small graph to test scheduling and derivative identities against BP.

**P25** [On the relationship between predictive coding and backpropagation](https://doi.org/10.1371/journal.pone.0266102) (2022). Examines fixed predictions and the relationship to BP. Record exactly when each Jacobian is evaluated.

**P26** [Predictive Coding Can Do Exact Backpropagation on Convolutional and Recurrent Neural Networks](https://doi.org/10.48550/arxiv.2103.03725) (2021). Exact BP constructions for convolutional and recurrent models depend on the update schedule. Treat equivalence as algorithm-specific.

**P27** [Backpropagation at the Infinitesimal Inference Limit of Energy-Based Models: Unifying Predictive Coding, Equilibrium Propagation, and Contrastive Hebbian Learning](https://doi.org/10.48550/arxiv.2206.02629) (2023). Infinitesimal inference connects energy-based models to BP. Distinguish this limit from finite relaxation.

**P28** [A Theoretical Framework for Inference and Learning in Predictive Coding Networks](https://doi.org/10.48550/arxiv.2207.12316) (2023). Convergence to critical points under theoretical conditions. Track activity stationarity separately from test risk.

**P29** [(Non-)Convergence Results for Predictive Coding Networks](https://proceedings.mlr.press/v162/frieder22a.html) (2022). A small PCN can diverge. Log oscillations and failures across seeds even if the best run improves.

**P30** [Understanding and Improving Optimization in Predictive Coding Networks](https://doi.org/10.1609/aaai.v38i10.28954) (2024). Inference learning optimizer analysis. Hold the weight optimizer fixed when isolating multiplier effects.

**P31** [JPC: Flexible Inference for Predictive Coding Networks in JAX](https://doi.org/10.48550/arxiv.2412.03676) (2024). JPC treats inference as numerical integration. Compare solvers by function evaluations.

**P32** [Relaxing the Constraints on Predictive Coding Models](https://doi.org/10.48550/arxiv.2010.01047) (2020). Studies constraints on cortical implementations. Document feedback weights and derivative requirements.

**P33** [Tightening the Biological Constraints on Gradient-Based Predictive Coding](https://doi.org/10.1145/3477145.3477148) (2021). Biological constraints change activity and weight updates. Specify the locality boundary of each operation.

**P34** [Predictive Coding Graphs are a Superset of Feedforward Neural Networks](https://doi.org/10.48550/arxiv.2603.06142) (2026). PC graphs generalize feedforward models. Expressivity alone does not establish learnability in finite inference.


### Vision, alternative dynamics and controls

**P35** [Training a Predictive Coding Network on ImageNet using Equilibrium Propagation](https://doi.org/10.48550/arxiv.2606.03584) (2026). Nudging versus clamping with equilibrium propagation on PC networks, including 32×32 ImageNet. Identify dataset resolution and training rule.

**P36** [Difference Predictive Coding for Training Spiking Neural Networks](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aa31dc84098add7dd2ffdd20646f2043-Abstract-Conference.html) (2026). Difference PC sends sparse ternary signals. Compare communication volume and effective numerical precision.

**P37** [Effective methods and framework for energy-based local learning of deep neural networks](https://doi.org/10.3389/frai.2025.1605706) (2025). Energy-based local learning framework with image benchmarks. Benchmark implementation cost independently of accuracy.

**P38** [A Predictive-Coding Network That Is Both Discriminative and Generative](https://doi.org/10.1162/neco_a_01311) (2020). Combines discriminative and generative PC. Separate classification credit from reconstruction improvement.

**P39** [Hybrid predictive coding: Inferring, fast and slow](https://doi.org/10.1371/journal.pcbi.1011280) (2023). Hybrid inference combines fast and iterative paths. Test initialization effects independently of learning.

**P40** [Deep predictive coding with bi-directional propagation for classification and reconstruction](https://doi.org/10.1016/j.neunet.2025.107785) (2025). Bidirectional PC combines classification and reconstruction with shared weights. Report both objectives separately.

**P41** [Predify: Augmenting deep neural networks with brain-inspired predictive coding dynamics](https://doi.org/10.48550/arxiv.2106.02749) (2021). Predify augments convolutional models with recurrent predictive feedback. Compare test-time refinement with training-time credit.

**P42** [On the role of feedback in image recognition under noise and adversarial attacks: A predictive coding perspective](https://doi.org/10.1016/j.neunet.2022.10.020) (2022). Studies visual feedback under noise and adversarial perturbations. Clean accuracy and robustness need separate evaluations.

**P43** [Learning Stable Deep Predictive Coding Networks with Weight Norm Supervision](https://doi.org/10.1109/icpr48806.2021.9412189) (2021). Weight norm supervision targets stability in recurrent visual prediction. A stability intervention can coexist with conventional backpropagation.
