# ViTPC · Predictive coding for robust vision transformers

**Can an end-to-end predictively coded Vision Transformer use local prediction errors and iterative inference to recover representations affected by corrupted visual patches?**

The strongest test is blind recovery. Give a locally trained ViT one damaged image. Freeze its weights, withhold the class label and the damage map, and measure whether repeated local updates restore the correct patch features while preserving reliable ones. Test whether those restored features help the classifier.

- [Scoping review](manuscript.md) and [research gaps and experimental priorities](gap-analysis.md)
- [Predictive feedback precedents](feedback-evidence.md) and [transformer recovery precedents](repair-evidence.md)
- [Training review](training-review.md), [original research map](training-map.md), [FabricPC credit analysis](credit-analysis.md) and [saved results](mnist-credit-summary.csv)

| OpenAlex search | Queries | Screening | Mapped records | References |
|---|---|---|---|---|
| Training and locality | [Q1–Q6](searches.csv) | [624 IDs](screening.csv) | [P01–P43](papers.csv) | [BibTeX](papers.bib) |
| Robustness and recovery | [Q7–Q14](refinement-searches.csv) | [255 IDs](refinement-screening.csv) | [R01–R14 additions](refinement-papers.csv) | [BibTeX](refinement-papers.bib) |

Across both searches there are **828 distinct OpenAlex IDs and 57 mapped records**. The two searches overlap by 51 IDs. The web-only comparisons linked in the manuscript are additional context. The counts describe a targeted scoping review, with unresolved eligibility and access limits described in the methods.

## Closest comparisons

[NeuroViT, HERT and FabricPC side by side](direct-evidence.md#neurovit-hert-and-fabricpc). NeuroViT transforms the final class token. HERT describes layer-local prediction, with the training algorithm still unavailable. FabricPC exposes both state inference and local parameter updates across its ViT. Blind patch recovery remains an experimental question.

NeuroViT is P01, upgraded from abstract to full-text assessment. HERT is supplementary project evidence. These changes leave the search and mapping totals unchanged.

## Added readings on robustness

**R01** [ProcNet: Deep Predictive Coding Model for Robust-to-occlusion Visual Segmentation and Pose Estimation](https://doi.org/10.48550/arxiv.2310.18009) (2023, PDF methods). ProcNet tests transient occlusion for pose and segmentation. Its convolutional recurrent network uses backpropagation.

**R02** [Local minimization of prediction errors drives learning of invariant object representations in a generative network model of visual perception](https://doi.org/10.3389/fncom.2023.1207361) (2023, PDF methods). A generative PC hierarchy learns with local errors and fills occluded digit regions. Temporal context differs from a single still image.

**R03** [Improving Robustness of Vision Transformers by Reducing Sensitivity to Patch Corruptions](https://doi.org/10.1109/cvpr52729.2023.00400) (2023, Publisher abstract). RSPC aligns intermediate clean and corrupted ViT features during adversarially constructed patch corruption training.

**R04** [Energy Transformer](https://doi.org/10.52202/075280-1197) (2023, PDF methods). Energy Transformer reconstructs images from explicitly masked patches with recurrent token energy descent.

**R05** [RCFormer: Reliability-aware Context Transformer for Occlusion-Robust Facial Landmark Detection](https://doi.org/10.5244/c.40.235) (2026, Indexed abstract). RCFormer estimates visibility, suppresses unreliable sources and corrects recovered patch features for facial landmarks.

**R06** [PhiJEPA: Denoising Latent Predictions for Visual Representation Learning](https://doi.org/10.48550/arxiv.2611.27516) (2026, Abstract). PhiJEPA maps masked, degraded context to clean teacher tokens and evaluates partial observations.

**R07** [Protecting Feed-Forward Networks from Adversarial Attacks Using Predictive Coding](https://doi.org/10.48550/arxiv.2411.00222) (2024, Abstract). Generative PC preprocessing reduces adversarial perturbations before feedforward classification.

**R08** [Humans Don’t Get Fooled:Does Predictive Coding Defend Against Adversarial Attack?](https://doi.org/10.21428/594757db.1a0d2332) (2024, Indexed abstract). Evaluates PC robustness against adversarial attacks. An attack score alone cannot demonstrate latent recovery.

**R09** [SAFER-AiD: Saccade-Assisted Foveal-peripheral vision Enhanced Reconstruction for Adversarial Defense](https://doi.org/10.1109/wacv61042.2026.00173) (2026, Indexed abstract). Saccade-assisted reconstruction protects downstream classifiers without retraining them.

**R10** [Occ-MoE: Occlusion-Aware Mixture of Experts for Occluded Person Re-Identification](https://doi.org/10.1142/s0218001426500199) (2026, Indexed abstract). Occ-MoE uses routing and feature restoration for occluded person re-identification.

**R11** [Text-Guided Feature Completion in the CLIP Embedding Space for Occlusion-Robust Facial Expression Recognition](https://doi.org/10.3390/s26206551) (2026, Indexed abstract). A frozen CLIP backbone receives text-conditioned feature completion. Additional semantic information changes the task.

**R12** [Vehicle Re-Identification in Occluded Scenes Based on Vision Transformer](https://doi.org/10.1109/iccea65460.2025.11103153) (2025, Indexed abstract). Vehicle re-identification combines token removal and recovery. Include a token rejection control.

**R13** [ET-KAN: an energy-based transformer model with Kolmogorov–Arnold network for image reconstruction](https://doi.org/10.1007/s40747-026-02233-3) (2026, Indexed abstract). ET-KAN modifies an Energy Transformer for image reconstruction.

**R14** [A Fusion Model for Robot Target Detection and Occlusion Recovery Based on Visual Transformer](https://doi.org/10.1145/3804601.3804696) (2026, Indexed abstract). A Swin-based detection pipeline locates occlusion and completes features. Check detection separately from restoration.

## Annotated reading list

The links lead to papers or publication records. Each note pairs the finding with its experimental relevance. The CSV identifies evidence access for each row.

### Vision transformer candidates

**P01** [NeuroViT: A Neuro-Adaptive Vision Transformer with Predictive Coding for Interpretable Multi-Class Ocular Disease Classification](https://doi.org/10.1109/icimcis68501.2025.11326933) (2025). PCFL transforms the final class token after 12 pretrained ViT blocks. No local encoder update is specified. Removing PCFL alone yielded 94.91% versus 94.67% for the full model under different training durations.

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
