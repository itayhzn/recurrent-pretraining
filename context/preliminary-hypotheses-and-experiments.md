# Preliminary Hypotheses and Experiments

**Project:** Curvature-Aware Acceleration in Latent Reasoning  
**Version:** 0.1 — 10 December 2026  
**Purpose:** implement a reproducible feasibility study before committing to a full method.  
**Companion:** `curvature-aware-acceleration-in-latent-reasoning.md`.

No experiments have been run for this document. Sample sizes, thresholds and compute configurations are proposed defaults, not observed results. Model availability and license evidence were checked against public pages; checkpoint downloads and inference were not executed.

## 1. Research strategy

The first study should answer three questions in order:

1. **Predictability:** Can we predict future native latent states from the last few observations, better than simply copying the current state?
2. **Selectivity:** Can we predict *when* extrapolation will work, using past-only geometry, better than trivial predictors such as iteration number or speed?
3. **Utility:** Does replacing real transitions with predictions preserve reasoning quality while reducing actual computation or serial latency?

Do not start by optimizing an acceleration algorithm. Capture reference trajectories, evaluate predictors retrospectively, and perform a small causal intervention study before implementing cache-aware acceleration. Geometry is necessary for the proposed mechanism but not sufficient for speedup or reasoning preservation.

## 2. Models and benchmarks

### 2.1 Recommended models (all below 10B total parameters)

| Priority | Model / official release | Size | Latent axis | Code / weights license | Why use it |
|---|---|---:|---|---|---|
| A — first | Huginn-0125 (2025 release; recurrent-depth) | 3.5B | Repeated core block | Apache-2.0 / Apache-2.0 | Long controllable recurrence; many valid horizons; straightforward intervention without inserting latent token positions. |
| A — first, direct continuous CoT | Dilgren & Wiegreffe 2026 CODI-GPT2 and Coconut-GPT2 checkpoints | ~124M backbone | Sequential continuous feedback embeddings | MIT / MIT for verified GPT2 CODI ProsQA and PrOntoQA cards; audit each additional checkpoint separately | Exact formulation of the original latent-thought hypothesis, very cheap, matched control checkpoints and logical reasoning datasets. |
| B — modern validation | NVIDIA Dory1.0-4B BF16 (Oct 2026) | 4B | Elastic recurrent depth | Transformers Apache-2.0 inference implementation / OpenMDW-1.1 weights | Recent general-purpose model, configurable loop count, shared last-loop KV option; stronger modern validation. |
| B — additional architecture | ByteDance Ouro-2.6B (2025 release) | 2.6B | Looped shared transformer | Official HF inference code and weights in Apache-2.0 repository | Independent recurrent-depth design; standard four-loop horizon is short, so focus on one-step prediction and matched early exit. |

These are recent or representative models within their architectural families, not a verified global SOTA ranking. A recent model with a genuine sequential latent axis is preferable to a stronger standard text-CoT model with no such axis. Use total parameters (including auxiliary trainable modules), not active-parameter count, for the 10B constraint.

### 2.2 Exact release links, implementation and caveats

**Huginn-0125 — primary long-horizon geometry model**

- Paper: <https://arxiv.org/abs/2502.05171>
- Official code: <https://github.com/seal-rg/recurrent-pretraining> (Apache-2.0).
- Official weights: <https://huggingface.co/tomg-group-umd/huginn-0125> (Apache-2.0, 3.5B).
- Use the official HF modeling code / core loop, not a stock Transformer hidden-state tuple as a proxy for recurrence. Inspect the prelude, recurrent-state initialization, core, coda and custom KV cache. Pin a reviewed revision before enabling remote code.
- Sweep logical loop budgets 8, 16, 32, optionally 64. Use 16 and 32 as primary reference horizons; check reference model behavior versus reported configurations. The effective compute is much larger than the parameter count at long recurrence.
- Fix initial recurrent state randomness per prompt/prefix and reuse it across interventions. Check seed sensitivity separately. Start with last-token logits and no-cache full-prefix replay, then implement cache-aware generation.

**Dilgren & Wiegreffe (2026) — primary direct continuous-thought model**

- Paper: <https://arxiv.org/abs/2604.04902>; code README identifies COLM 2026.
- Official MIT code: <https://github.com/connordilgren/are-lrms-easily-interpretable>.
- Official checkpoint collection: <https://huggingface.co/collections/connordilgren/are-latent-reasoning-models-easily-interpretable-6a46a3c39b0045c223b15a89>.
- Directly verified MIT-labeled weights: <https://huggingface.co/connordilgren/gpt2-prosqa-codi>, <https://huggingface.co/connordilgren/gpt2-prontoqa-codi>.
- Repository includes Coconut, CODI, no-CoT, explicit-CoT and multi-mode variants; use `model_paths.yaml`, the documented checkpoint download instructions, and each card's license and base-model terms. Start with the verified two CODI checkpoints. Add matched Coconut and multi-mode models once their individual licenses and files are checked. Llama-3.2-1B variants are optional (Meta Llama license and access requirements apply, not simply MIT).
- The original CODI release, <https://github.com/zhenyi4/codi>, lists <https://huggingface.co/zen-E/CODI-gpt2> (MIT weights) and Llama1B variants. The original repository's code license was not confirmed during this review, so prefer the explicitly MIT 2026 reproduction code for the first experiment.
- Follow each checkpoint's native number of latent steps. If 6 thoughts, e.g., only a small number of k=2–4 anchors exist. Do not inflate the reference horizon to 32 just to manufacture data. A longer rollout is a separate OOD experiment, labeled as such.
- Capture the actual feedback embedding after any CODI projection / normalization and before the next embedding-input call. For Coconut, capture the actual substituted latent embedding. Keep the initial prompt boundary and begin/end-thought special tokens out of primary finite differences.

**Dory1.0-4B — recent 2026 general-purpose model**

- Paper: <https://arxiv.org/abs/2611.03998>.
- Official BF16 weights: <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16> (released October 16, 2026).
- Reference inference code: <https://huggingface.co/docs/transformers/model_doc/dory> and <https://github.com/huggingface/transformers/blob/main/src/transformers/models/dory/modeling_dory.py>. Pin the commit/release with Dory support. Model card also links its vLLM integration; use PyTorch first for instrumentation.
- Weight license: <https://raw.githubusercontent.com/OpenMDW/OpenMDW/refs/heads/main/1.1/LICENSE.OpenMDW-1.1>. It allows use and modification subject to terms (including notices on redistribution and patent/copyright litigation termination clauses). It is not Apache-2.0. The model card provides inference code access and identifies training frameworks, but a complete exact pretraining pipeline has not been verified; inference access is sufficient for this experiment.
- Model card recommends 2 loops as the default and 4 for higher compute. Use 4-loop native reference for one- and two-step prediction where valid, compare 1/2/3/4 loops. Longer loops (e.g., 8/16) only after checking supported behavior and baseline performance, reported separately as beyond the common operating regime. It may be impossible to accelerate the default two-loop case with a three-state warm-up; report this honestly.
- Compare `per_loop` and `last_loop` cache modes independently. The last-loop mode is a promising candidate for actual decode skipping; its output and cache must be populated correctly. Use BF16 weights and FP32 geometry, not quantized weights in primary runs. The vendor lists Hopper/Blackwell hardware; verify compatibility before using older GPUs.

**Ouro-2.6B — independent short-horizon control**

- Paper: <https://arxiv.org/abs/2510.25741>; project: <https://ouro-llm.github.io/>.
- Official weights and custom inference source: <https://huggingface.co/ByteDance/Ouro-2.6B/tree/main> (Apache-2.0; inspect `modeling` and config files). The official card recommends Transformers 4.54.1 or earlier; use separate pinned environment if needed. Training-source completeness is not verified.
- Use the base checkpoint first to avoid conflating internal loops with visible CoT; consider Thinking variant only after its own license/config check.
- Native four-loop budget limits order-2 warm-up and jump horizons. Do not present out-of-range extrapolation as normal operation.

**Other 2026 work screened but not required for v0**

| Candidate | Decision |
|---|---|
| Geometric Latent Reasoning (GLR, NeurIPS 2026), <https://github.com/idiap/GLR> | Highly relevant prior work. Official code trains a small transition head over Qwen3 0.6B/1.7B. A downloadable trained GLR checkpoint was not confirmed, so not a primary model. |
| Latent Recurrent Thoughts (EMNLP Findings 2026), <https://github.com/czl-david/latent-recurrent-thoughts> | Relevant iterative refinement; official README describes training on Qwen3-8B. Trained auxiliary checkpoints not confirmed; do not assume the base weights suffice. |
| Rethinking LLM Reasoning: From Explicit Trajectories to Latent Representations (ICLR 2026), <https://github.com/MobiusDai/LRT> | Reasoning network constructs latent embeddings jointly; not obviously a sequential expensive trajectory to skip. Exact trained-weight availability not confirmed. |
| Soft Thinking (NeurIPS 2025), <https://github.com/UCSB-AI/Soft-Thinking> | Good separate inference-only soft embedding baseline, but official demonstrated large checkpoints do not obviously meet the size cap; small backbone adaptations are not equivalent to verified paper results. |

### 2.3 Recommended model × benchmark matrix

| Benchmark | 2026 CODI-GPT2 | Huginn-3.5B | Dory-4B | Ouro-2.6B | Purpose |
|---|---|---|---|---|---|
| PrOntoQA | **P0** matched checkpoint | Optional | Optional | — | Controlled deductive chain length and distractors; causal analysis. |
| ProsQA | **P0** matched checkpoint | Optional | Optional | — | Planning/search-like reasoning; structural complexity and branch controls. |
| GSM8K | P1 if matching checkpoint verified | **P0** | P1 | P2 | Natural arithmetic; exact numeric score and annotated operation counts. |
| SVAMP | P1 if compatible checkpoint verified | P1 | P2 | — | Arithmetic transfer and rephrasing. |
| MATH-500 | — | P1 if baseline adequate | **P1** | P2 | Harder mathematical reasoning; problem-level difficulty metadata where available. |
| Synthetic arithmetic / graph traversal | P1 if task-format compatible | P1 | P1 | Optional | Controlled intervention and complexity variation; known solution traces. |

P0 = first iteration; P1 = follow-up; P2 = robustness. Do not force every model onto every task. First run 32–64 examples per P0 cell for instrumentation, then 256 per cell for exploratory plots; expand to full test sets or >=1,000 suitable examples for final paired quality estimates. If a model is at chance or has very low exact-answer baseline, do not use it to infer reasoning difficulty; adjust prompt using a separate calibration set or replace that cell.

Benchmark sources: [PrOntoQA](https://github.com/asaparov/prontoqa), [ProsQA via Coconut](https://github.com/facebookresearch/coconut), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [SVAMP](https://github.com/arkilpatel/SVAMP), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500). Use the authors' exact processed splits for checkpoint-specific logical tasks. Verify dataset licenses and redistribution conditions at setup; do not redistribute datasets by default. Record dataset revision, prompt template, split and preprocessing. Synthetic tasks should be generated locally with fixed seeds and an independent solver.

For depth models, use direct answer prompts (no explicit rationale requested) for the first study. Also evaluate a matched standard native reasoning prompt with visible CoT allowed later; recurrent depth and textual reasoning are separate axes. For direct continuous CoT, use the native answer-decoding template. Avoid comparing absolute accuracy across incompatible prompt protocols as evidence about architecture.

## 3. Reference trajectory extraction and unit tests (E0)

### 3.1 Notation and indexing

Let $h_0,\ldots,h_T$ be states at identical native boundaries. Logical iteration is counted by actual recurrence transitions, not every transformer layer. $h_0$ is the native initialization (may be random or prompt-derived). Analyze anchors $t\ge2$ and $k\ge1$ with $t+k\le T$; jerk analysis requires $t\ge3$. Primary analyses exclude prompt-to-latent boundary and special initialization transient; report separately. For depth models, include $h_0$ only in a sensitivity analysis if it is not distributed like later states.

For depth models, collect full prompt-position state tensors under fixed prefix and final non-pad token vector; then for a sample of free-decoded responses collect within-token trajectories. Use teacher-forced gold answer prefixes only as a separate analysis; a model may not see gold answers in the free-inference protocol. For direct latent CoT, collect each actual input embedding passed to the next thought call, plus exact cache snapshots at selected intervention points if needed. Save state in FP32 if storage permits; upcast before differencing and reductions regardless. No dropout; use inference/eval mode and deterministic seeds; retain native BF16 execution for performance comparisons.

### 3.2 Adapter API (design, not implemented)

```python
class LatentAdapter:
    def reference(self, example, budget, seed, capture): ...
    def replay(self, prefix_state, conditioning, logical_index): ...
    def continue_from(self, state, logical_index, end_index, cache_policy): ...
    def answer_logits(self, state, conditioning): ...
    def decode_answer(self, state, conditioning, decode_config): ...
    def count_work(self): ...
```

Adapter must identify native state boundary and any auxiliary cache/position state. A `continue_from` method must reproduce unmodified behavior from an exact recorded full state before accepting approximations. Capture with an explicit hook/loop wrapper, not with `output_hidden_states` unless verified to return actual recurrent iterations.

### 3.3 Required sanity checks

- Uninstrumented vs instrumented output logits, greedy answers and native baseline scores agree to numerical tolerance. Log max/mean absolute logit deviation and top-1 agreement; investigate differences instead of hiding them.
- Replay exact state at every valid index, including an exact checkpoint with a restored cache; compare final logits and answers with reference.
- For each proposed architecture intervention, inject the exact future tensor while intentionally keeping the same altered cache policy as predicted-state injection. If it fails, diagnose missing history/cache before attributing failure to approximation.
- Unit-test constant, linear, quadratic, cubic, turning, reversal and oscillatory trajectories. Linear predictor exact on linear, quadratic exact on quadratic; cubic jerk identity; zero speed is flagged. Tests should verify $D_{12}=\binom{k+1}{2}\|a_t\|$ and error identities numerically.
- If using no-cache full-prefix evaluation, ensure recurrence initialization is fixed and baseline is identical in cache mode. Test equivalent cached generation separately.

## 4. E1 — Offline geometry and prediction accuracy

For every valid example, anchor $t$ and horizon $k$ (primary $k\in\{1,2,3,4\}$; secondary $\{6,8\}$ only where native budget supports), compute:

$$v_t=h_t-h_{t-1},\quad a_t=v_t-v_{t-1},\quad j_t=a_t-a_{t-1},$$
$$p_0=h_t,\quad p_1=h_t+kv_t,\quad p_2=h_t+kv_t+\binom{k+1}{2}a_t.$$

Also evaluate damped quadratic ($\lambda\in\{0.25,0.5,0.75\}$), past-window least-squares linear fit (3–5 observations), and speed-adaptive persistence. Select any fitted/damped variant on calibration only. Main comparison is unmodified persistence, linear, quadratic.

### 4.1 Distance and geometry metrics

For $p\in\{0,1,2\}$:

- Raw L2 and RMS error: $E_p=\|h_{t+k}-p_p\|_2$, $E_p/\sqrt d$.
- Relative state error: $E_p/(\|h_{t+k}\|+\epsilon)$ (offline metric only because denominator uses the target).
- Relative motion error: $E_p/(\|h_{t+k}-h_t\|+\epsilon)$; excludes near-zero-displacement cases from aggregate ratios, reports their frequency, and evaluates them separately with absolute error.
- Past-scale error (online-calibratable target): $E_p/S_t$, where $S_t$ is a causal scale such as median last 2–4 speeds or median recent state norm, floored at a model-specific calibration percentile. Both state and motion scales should be reported; choose primary normalized error on calibration.
- Cosine distance, norm ratio $\|p_p\|/\|h_{t+k}\|$, and optional centered/normalized-coordinate errors; primary extrapolation remains native coordinates.
- Predictor disagreement $D_{12}=\|p_2-p_1\|$ and its normalized counterpart. Compare $D_{12}$ with each error but acknowledge its deterministic dependence on acceleration and horizon.
- Quadratic gain: $E_1-E_2$; relative gain $(E_1-E_2)/(E_1+\epsilon)$; paired win rate $P(E_2<E_1)$ and ties.
- Local features: speed, relative acceleration, turning angle, tangential and normal acceleration, curvature proxy, jerk, norm drift, recent speed trend, depth index and remaining budget. Definitions match manuscript.
- Offline future descriptors (never used in a deployable decision): mean/max future acceleration and jerk, cumulative arc length, path straightness $\|h_{t+k}-h_t\|/\sum_{i=1}^k\|v_{t+i}\|$, future turning, and exact error-bound tightness. Handle zero path length separately.

For tensor states, compute per-position distances and pooled Frobenius RMS over non-padding elements; report last token separately. Do not pool different hidden dimensions by raw L2 across models. For every result retain the common anchor intersection for competing predictors. For variable-length trajectories, use per-example averages or cluster weighting so long runs do not dominate; additionally show per-anchor statistics.

### 4.2 Required plots (all with real data only)

| ID | Plot | X axis / grouping | Y axis / encoding | Interpretation |
|---|---|---|---|---|
| F1 | Example trajectories in shared PCA projection | PC1 | PC2; chronological arrows, real/linear/quadratic points, same fitted PCA | Illustrative geometry only; select random seeded examples, plus predefined quantiles of error. Show explained variance, not proof from 2D. |
| F2 | Local geometry over time | t or t/T | speed, $\|a\|$, angle, $\|j\|$, norm, curvature in separate panels | Where do smoothness and turning occur? |
| F3 | **All three requested distances vs horizon** | k | $E_1$, $E_2$, $D_{12}$; persistence as control; median and 10–90% quantile band, bootstrap CI separately | Direct comparison of predictions and their disagreement. Use raw/RMS and normalized versions; show count per k. |
| F4 | Prediction error vs logical time | t (faceted by k) | $E_0,E_1,E_2,D_{12}$ | Does apparent smoothness arise only late in reasoning? |
| F5 | Error heatmaps | t × k | median error per cell and quadratic-minus-linear paired difference | Show feasible horizons and missing cells; annotate n. |
| F6 | Pairwise scatter | $E_1$ vs $E_2$; $D_{12}$ vs each error | log-scale where valid, identity line for $E_1/E_2$, density | How frequently does quadratic help? Is disagreement predictive? |
| F7 | Correlation heatmap | past features and offline future descriptors | Pearson, Spearman (separate), prompt-cluster CIs | Stratify by k/model/budget; mark deterministic and oracle features. |
| F8 | Conditional error by curvature / jerk | past feature quintile or decile | error distributions, median, CI, n | Test H2/H3 without cherry-picking favorable anchors. |
| F9 | Two-dimensional regime map | acceleration × jerk quantiles | quadratic win rate / error ratio and absolute risk | Low-curvature, stable-acceleration, and high-jerk regimes. |
| F10 | Distribution of per-example errors | $E_0,E_1,E_2$ per model / task | ECDF, box/violin, tail quantiles | Check skew and catastrophic tails, not just averages. |
| F11 | Error vs future acceleration/jerk bounds | empirical bound | realized error; identity line | Validate identities and quantify looseness; oracle only. |
| F12 | Norm & effective dimensionality | logical step / budget | state norm, trajectory participation ratio, covariance singular values | Identify norm drift and rank collapse; no semantic inference from geometry alone. |

F3, F6, F8, F9 are the most important first figures. Do not treat $D_{12}$ as a third error against truth. In addition, check predictor disagreement vs the absolute error *difference*, and verify triangle inequality. Fit PCA on reference states, transform all predictions with the same basis, and never report PCA-space errors as primary results.

### 4.3 Statistics and correlation controls

Primary comparisons: paired median/mean error difference $E_1-E_0$, $E_2-E_0$, $E_2-E_1$ at k=1,2,4 where supported. Report relative gain, win rate, p50/p90/p95, 95% prompt-cluster bootstrap CIs (2,000 resamples), and effective prompt count. For discrete logical tasks stratify bootstrap by complexity if helpful. If data are scarce, prioritize effect sizes and intervals over significance.

Calculate Pearson (including log errors with fixed offset) and Spearman correlations of each past feature with each error, and with future safe horizon (E2). Calculate partial rank correlations or regression residual association after controlling for t, k, speed, state scale, task, budget, and correctness (correctness only as an exploratory retrospective covariate, never an online feature). Include prompt random effects or cluster-robust inference where appropriate. Use held-out predictive metrics rather than significance alone.

Important confounds:

- $D_{12}$ is a deterministic function of $k$ and $\|a_t\|$; pooled correlation may be a trivial horizon effect. Analyze fixed k and compare incremental value over $\|a_t\|$.
- Normalized error and normalized curvature may share denominators; confirm association with absolute error and include scale/speed covariates.
- Depth trends, stationary regions, initial transients, state norm drift and changing answer positions can dominate correlations. Compare within-depth strata and remove stationary/initial segments as sensitivity analyses.
- Repeated anchors and horizons from one prompt are dependent; no naive IID p-values or row-level train/test split.
- If hypothesis tests are used, predeclare primary contrasts and apply BH/FDR to exploratory correlation families.

### 4.4 Compact implementation sketch

```python
# h: [T+1, ...], native recurrence states at one fixed boundary
h = h.float()
v = h[1:] - h[:-1]          # v[t-1] = v_t
acc = v[1:] - v[:-1]        # acc[t-2] = a_t
for t in range(2, len(h) - 1):
    vt, at = v[t-1], acc[t-2]
    for k in horizons:
        if t + k >= len(h):
            continue
        real = h[t+k]
        p0 = h[t]
        p1 = h[t] + k * vt
        p2 = p1 + k * (k+1)/2 * at
        # Reduce over identical non-padding state coordinates.
        E0, E1, E2 = [norm(real - p) for p in (p0,p1,p2)]
        D12 = norm(p2-p1)
        assert_close(D12, k*(k+1)/2 * norm(at))
        save_row(t, k, E0, E1, E2, D12, past_features(h[:t+1]))
```

Use a real assertion with dtype-appropriate tolerance (e.g., test in FP64 for algebra unit tests). For speed, vectorize after validating indexing on toy examples.

## 5. E2 — Smoothness and adaptive speculation

**Hypotheses H2–H4:** Smooth trajectories admit longer safe horizons; rapidly changing trajectories require more conservative speculation; stable nonzero acceleration may favor quadratic, while large jerk may make it unsafe.

### 5.1 Retrospective safe horizon

For a chosen predictor p, define a geometric success label $Z_{t,k}=1$ if past-scale normalized error $E_p/S_t\le\tau$. Define the contiguous oracle safe horizon as the largest $K$ for which *all* admissible steps $1,\ldots,K$ pass. This prevents isolated lucky endpoints from being interpreted as safe prefixes. For recurrent endpoint-only jumps, also report an endpoint-only safe horizon, because intermediate states are not inserted. For continuous CoT prefix use, evaluate maximum/RMS error over all inserted states, not just endpoint.

Tolerance sweep: $\tau\in\{0.05,0.1,0.25,0.5,1.0\}$ in recent-speed units (exploratory), and state-relative thresholds 0.1%, 0.5%, 1%, 2%, 5%. These are not validated functional tolerances. Use E4 to calibrate a meaningful functional threshold.

### 5.2 Past-only prediction and policies

Split by prompt ID / underlying problem template. For pilot use separate development/calibration and held-out test (e.g., 25/25/50 where sufficient); for final benchmark use official train/dev or disjoint generated problems for policy fitting, preserve all official test examples. Keep a frozen configuration after calibration. For synthetic tasks hold out graph shapes or complexity levels as an OOD test; no near duplicates across splits.

Compare these policies at matched average horizon/coverage:

| Policy | Information | Role |
|---|---|---|
| Uniform random or fixed k | Remaining budget only | Chance/fixed speculation control |
| Depth-only | t, T, remaining budget | Tests whether late steps explain all gains |
| Speed-only | Last speed and depth | Tests whether convergence explains all gains |
| Disagreement-only | $D_{12}$ / past scale | Simple causal proxy |
| Geometry heuristic | Acceleration/angle and jerk bins | Training-free proposed policy |
| Calibrated geometric quantile | Empirical upper error quantile by causal bins or regression | More flexible alternative; calibration separate from backbone training |
| Oracle | Future true errors | Offline ceiling, never deployable |

Start with low/high acceleration and jerk quintiles; predeclare comparison of lowest vs highest on held-out data. Conditional error quantiles may be computed in calibration strata defined by depth and speed; require minimum support (e.g., 30 distinct prompts per bin) or back off to coarser bins. Choose maximum k satisfying calibrated risk threshold, else abstain. Optional small logistic/quantile regression can test whether geometry adds predictive value beyond depth+speed; do not call a learned controller wholly training-free.

Metrics: AUROC/AUPRC for unsafe jump detection (include base rate); Brier score/calibration error for probabilities; MAE of predicted safe horizon; risk–coverage curves; mean safe accepted k; failure rate at matched average nominal savings; upper-tail errors. At varying k, compute risk per accepted jump and per example, not per latent row only. For held-out policy calibration check empirical coverage, not assumed exchangeability across domains. Report uncertainty by prompt-cluster bootstrap.

**Plots:** safe-horizon distributions by curvature decile; calibration reliability plot; geometric-error risk vs accepted latent steps; risk vs coverage; ROC and precision–recall; depth-only vs depth+speed vs full geometry; policy horizon heatmap over acceleration and jerk; OOD performance transfer.

**Decision:** evidence for a curvature-specific mechanism requires incremental held-out value over depth and speed baselines. A strong marginal curvature/error correlation alone is insufficient.

## 6. E3 — Reasoning difficulty and routine computation

Difficulty is external to the trajectory and cannot be inferred by definition from geometric error. Evaluate two levels independently.

### 6.1 Problem-level difficulty

- PrOntoQA: gold inference-chain length, number of distractors and alternative branches; use original metadata or an independent symbolic solver.
- ProsQA: shortest proof/path length, number of candidate branches or distractor structure where recoverable from generator/solver; do not invent labels if metadata unavailable.
- GSM8K: number of arithmetic operations in the reference rationale (parse `<<...>>` annotations where valid, flag missing or ambiguous), dependency depth and prompt length. Match on prompt length and operation type when feasible.
- MATH-500: available official difficulty metadata / topic and independent solver or external difficulty statistics; keep subject and answer format controlled.
- Synthetic pairs: generate matched templates varying operation count, carry/borrow, branch factor or distractor count independently; keep number format and prompt length approximately fixed. Use independent symbolic solutions.

Analyze per-example median/p90 acceleration, curvature, jerk, predictability and fraction of eligible safe anchors. Fit models with depth, state/speed scale, prompt length, task and budget covariates. Report correctly answered, incorrectly answered and all examples separately. Model accuracy by difficulty is a descriptive outcome, not the definition of difficulty.

### 6.2 Transition-level difficulty (harder, exploratory)

We cannot assume latent step t corresponds to gold reasoning operation t. On logical tasks with a known proof, try step-alignment using an independently validated decoder/probe, or a matched intervention experiment. Any probe is trained on disjoint problems and tested for out-of-distribution proof alignment. Without validated alignment, only claim problem-level associations.

Define an operational **causal importance** score independently of extrapolation: at state t inject a small perturbation with fixed RMS magnitude, chosen from random directions or a matched direction basis, then continue exactly and measure change in answer distribution / correctness over several seeds. Alternative: delete one loop (with valid auxiliary state) and compare with the same-budget control. Also measure exact next-step improvement in final-answer readout when available. High causal importance is not identical to semantic difficulty; the distinction must remain explicit.

Compare matched anchors at the same t, speed and scale with differing importance. Test if high-curvature segments are more sensitive, not merely if harder questions have worse overall performance. On tasks with genuinely aligned reference operations, compare branching/decision steps vs routine arithmetic applications. Include no-CoT / explicit-CoT or zero-recurrence controls using the same backbone where available, acknowledging that their latent axes may not be identical.

**Plots:** complexity vs geometric feature (stratified curves); matched easy/hard ECDF of error; depth-adjusted effect estimates with CIs; perturbation sensitivity vs curvature; accuracy vs curvature and complexity; heatmaps for externally validated transition classes. Correct for multiple exploratory comparisons. If the association disappears after matching, report this as a negative result.

## 7. E4 — Causal state substitution / functional tolerance

**Goal:** establish whether good extrapolation is actually good reasoning. Select 128–256 prompts per primary cell, sampled independently of outcomes. Select anchors/horizons before interventions (e.g., t=3,5,9 on long models, k=1,2,4; plus stratified low/high curvature anchors; only valid combinations). Use all anchors for the cheap offline study; restrict interventions to a fixed subset to control compute.

### 7.1 Intervention conditions

| Condition | At logical t+k | Purpose |
|---|---|---|
| Exact baseline | Compute all steps | Target behavior |
| Exact-state replay | Restore exact full state and continue | Adapter sanity check |
| Oracle state with skipped-state cache policy | Inject exact future h, treat missing cache as in actual jump | Isolate missing-state/cache effects |
| Persistence | Inject $h_t$ | Strong cheap convergence baseline |
| Linear / quadratic | Inject $p_1$ / $p_2$ | Main proposed predictors |
| Damped / norm-matched | Intervene with calibrated damping or projected state norm | Does scale mismatch explain degradation? Oracle true norm is diagnostic only. |
| Random perturbation | Exact future state + random vector of matched RMS prediction error | Directional importance vs magnitude |
| Early exit / fixed shorter budget | Decode earlier state, or use same number of real calls without jumping | Is extrapolation useful beyond doing less? |

For depth models, apply at native core boundary, resume at logical index t+k and execute remaining loops. Full-prefix no-cache replay is primary for controlled intervention; use native same-cache-policy baseline. If only a single token state is modified while other positions come from exact future computation, label it as oracle-assisted localization, not acceleration. For continuous CoT, compare exact future latent prefix vs predicted prefix processed in a causal block with correct positions. Also include endpoint-only deletion as a separate compression baseline; it changes history and is not equivalent to replay. Compare end-thought transition and cached state handling. No silent gold cache use in speed experiments.

### 7.2 Outcome metrics

- Exact task accuracy (numeric normalized exact match for GSM8K/SVAMP, official logical benchmark scorer, symbolic equivalence/official scorer for MATH); record parse failures.
- Reference agreement: exact normalized answer match, correct→incorrect and incorrect→correct transitions, paired accuracy delta and 95% CI; report all examples, not only baseline-correct ones.
- Readout: KL(reference || intervention), Jensen–Shannon divergence, top-1 flip, top-k overlap and logit margin at a common answer prefix; teacher-forced log-prob difference of reference answer tokens as a separate diagnostic. Compare distributions only at identical textual prefixes and positions.
- State recovery: downstream trajectory distance after each exact continuation step, error amplification/decay, cosine/norm drift. Use exact full-state reference; distinguish cache mismatch.
- Compute: target core calls / transformer passes, serial calls, processed latent positions, estimated FLOPs, and elapsed time (exploratory here; E5 is definitive).

For each predictor, fit risk of functional failure conditional on geometric error, depth, margin and curvature using calibration only. Generate accuracy/flip and KL vs error bin, two-dimensional error×margin plots, and safe-horizon curves with functional labels. Report whether geometry helps predict failure beyond margins/depth/speed. Low state error but high answer change is a critical counterexample; high state error with same answer may show functional invariance or insensitive benchmark. Do not assume raw logit-lens projection at intermediate latent positions is semantically calibrated.

Define a provisional functional safe jump as one preserving the reference greedy normalized answer and satisfying a calibrated first-answer-token distribution threshold (e.g., KL <= 0.1 nats, report sweep). Ground-truth accuracy remains the ultimate metric; reference agreement alone can preserve wrong answers. Use answer flip as a primary local risk label and separate correctness loss. No online policy may observe actual reference agreement or future true state.

## 8. E5 — Actual acceleration and closed-loop stability

Only proceed after E1–E4 demonstrate useful regions and a reproducible causal signal. Start with one jump per question (long recurrent model), then allow repeated jumps with consecutive target refresh. For continuous CoT start with one predicted block and compare serial decoding at equal latent positions. Use past-only policy and the same total logical budget, including all warm-up and final answer generation.

### 8.1 Baselines

- Full native reference at each loop/latent budget.
- Fixed reduced recurrence depth or fewer continuous thoughts; adaptive early exit using native stopping where available, or norm/logit stabilization.
- Fixed k with persistence, linear or quadratic; random anchor selection matched to accepted-jump count; speed-only and depth-only policies.
- Proposed geometry policy (linear and second order ablated), with and without verification; optional calibrated damped predictor.
- For continuous CoT: same number of latent positions processed in serial vs block, compare standard block verification and rollback; direct deletion control.
- For recurrent depth: compare cache mode, and relevant recent parallel/late-entry acceleration methods if publicly reproducible. See manuscript related work.

### 8.2 Accounting and performance measurement

Count native recurrence calls actually executed, target transformer forward passes, number of positions evaluated per pass, verification/rollback/reconstruction calls, and total FLOPs estimate. A block of k autoregressive latent inputs in one forward is not one token's FLOPs. Record time-to-first-answer-token, total answer latency, median/p90, throughput, peak allocated memory, cache size and answer length. Include prefill and decoding separately. Exclude model loading/compilation only after reporting cold-start separately. CUDA synchronize around timed regions, warm up 10–20 examples, run repeated paired batches (at least 3 repetitions), randomize method order, use identical kernels and batch size. Run batch=1 and a small fixed batch (e.g., 4 or 8) to see whether divergent horizons reduce throughput. No oracle calls, trajectory saving or debug hooks inside measured region unless equivalent across methods.

Main figure: quality vs actual latency/serial compute Pareto frontier, with accuracy CIs and a fixed-budget early-exit baseline. Also report speedup vs baseline, accepted jump length distribution, skip fraction, fallback count, and errors by number of consecutive jumps. At matched quality, use a preregistered noninferiority margin (initially 1–2 percentage points absolute, task-dependent) and paired bootstrap or paired test; report CIs and avoid claiming equivalence when sample size is too small. Reference correctness and output lengths must be included in the comparison.

## 9. Reproducibility and engineering plan

Suggested layout (future implementation, not created by this document):

```text
configs/{huginn,codi,dory,ouro}.yaml
src/adapters/{base,huginn,codi,dory,ouro}.py
src/{collect,geometry,predict,intervene,policy,evaluate,benchmark}.py
analysis/{plots,statistics}.py
tests/{test_geometry,test_adapter_replay,test_cache}.py
runs/<experiment_id>/{manifest.json,examples.parquet,anchors.parquet,states/}
figures/<experiment_id>/
```

Manifest: git SHA, upstream code/weights/dataset revisions, license URLs, checkpoint IDs, tokenizer/prompt template, dataset split and example IDs, seeds, GPU/CUDA/PyTorch/Transformers versions, dtype, cache mode, recurrent budget, hook boundary, sampling parameters, calibration split, thresholds, timings. Save raw traces for a seeded subset; for large runs compute aggregate features online and store per-anchor Parquet rows. Avoid saving full KVs for every step/example. For a state of n×d elements, FP32 storage is 4 n d bytes per step, so long-context full-tensor traces can be costly; estimate from actual dimensions before launching. Use compressed chunked arrays for state slices only if precision suffices; keep primary calculations in FP32. Never silently drop outliers/failed runs.

Row schema (one row per prompt × token/prefix × anchor × horizon × state scope):

```text
run_id, model_id, checkpoint_revision, benchmark, split, example_id,
seed, decode_token_index, state_scope, T, t, k, hidden_dim, n_valid_positions,
correct_ref, answer_ref, problem_complexity, prompt_len,
speed, accel_norm, accel_parallel, accel_perp, angle, curvature,
jerk_norm, state_norm, norm_drift, near_stationary, causal_scale,
E0, E1, E2, D12, E0_rms, E1_rms, E2_rms, E1_rel_state, E2_rel_state,
E1_rel_motion, E2_rel_motion, E1_past_scale, E2_past_scale,
cos_dist0, cos_dist1, cos_dist2, future_accel_max, future_jerk_max,
future_path_straightness, predictor, policy, accepted, actual_target_calls,
answer_intervened, correct_intervened, kl, js, top1_flip, latency_ms
```

Keep absent intervention fields null for offline rows. Store per-run aggregate files separately. All future/oracle columns must be excluded explicitly from policy feature lists; add a unit test for leakage.

Compute starting point: one A100/H100 40–80 GB GPU per model process if compatible. GPT2 pilot fits a much smaller GPU; Dory vendor lists Hopper/Blackwell so use H100 for it first. BF16 weight-only estimates are ~7 GB Huginn, ~8 GB Dory, ~5.2 GB Ouro before activations/cache; actual memory is larger and grows with sequence/loop configuration. No runtime estimates without measuring. Use one GPU per Slurm array shard, prompt ID sharding, per-shard manifests, and merge by unique IDs. Begin with batch size 1, `torch.inference_mode`, and disable dropout. Increase only after replay tests. Model environments may need different versions; no need to force all models into one environment.

## 10. First run checklist and go/no-go criteria

### Stage 0 (smoke test)

- [ ] Pin and download verified Huginn-0125 and GPT2 ProsQA/PrOntoQA CODI checkpoints, preserving licenses. Review custom code.
- [ ] Run 32–64 examples per cell. Confirm exact replay and capture h0…hT. Generate unit-test trajectories and confirm formulas.
- [ ] Run a baseline depth sweep on Huginn (8/16/32) and native fixed horizon on CODI. Verify task scoring, greedy reproducibility and nontrivial task success.
- [ ] Produce F2, F3, F6, F8, F9 on exploratory sample; identify support at each t,k, stationarity and norm anomalies.

### Stage 1 (first real experiment)

- [ ] 256 prompts per primary cell or full set if smaller. Huginn × GSM8K (T=16/32); CODI-GPT2 × ProsQA/PrOntoQA (native T). Fixed seed, separate calibration/held-out IDs.
- [ ] Compute all E1 metrics and correlation controls. Test E2 depth-only vs geometry, report risk–coverage. Use PrOntoQA/ProsQA metadata for E3 problem complexity.
- [ ] One-jump E4 interventions on a fixed subset of anchors, with oracle replay and persistence/early-exit controls.
- [ ] Report results even if curvature hypothesis fails; only then add Dory and full E5 acceleration.

### Preliminary success criteria (proposed, not measured)

| Gate | Criterion for advancing |
|---|---|
| G0 — Correctness | Instrumentation and full-state replay reproduce reference logits/answers within justified numerical tolerance. |
| G1 — Prediction | At least one nontrivial horizon k>=2 in a long model has materially better held-out median error than persistence (initial target >=15% reduction), with lower-tail and upper-tail behavior reported and improvement not confined to nearly stationary states. For short models, k=1 is acceptable but is not evidence for aggressive multi-step jumps. |
| G2 — Selectivity | Geometry improves held-out prediction/risk–coverage over depth+speed at matched coverage (initial target >=10% relative lower unsafe-jump risk or >=10% more accepted steps at equal risk; paired CIs). |
| G3 — Function | Single-jump interventions preserve quality in a meaningful fraction of examples; selected jumps have low paired reference flip and no large accuracy loss. Exact-state oracle under the chosen cache policy passes first. |
| G4 — Acceleration | Measured end-to-end speedup >=1.2× at matched quality (initial aspiration) and better quality–compute frontier than early exit/fixed depth. Verify noninferiority on a sufficiently large independent test set. |

G1–G4 thresholds are engineering targets, not mathematical guarantees. E3 difficulty/importance conjectures are scientifically interesting but optional for acceleration. If geometry predicts error but not downstream failure, rethink the metric rather than claiming an acceleration result. If the baseline reaches comparable quality at smaller fixed depth, prioritize that as the explanation and test whether any extrapolation yields additional benefit. If only late stationary steps are skippable, simple convergence stopping is the stronger baseline.

## 11. Deliverables from the initial run

1. Baseline reproduction and replay audit table.
2. F1–F12 with uncertainty and valid counts, primary figures F3/F6/F8/F9.
3. Held-out risk–coverage and geometry-vs-depth/speed ablation.
4. Complexity and causal-importance analysis with negative results included.
5. Single-jump functional intervention table, followed by a go/no-go decision for implementing real acceleration.
6. Reproducible manifests, configs and per-anchor statistics, sufficient to rerun without future-state leakage.

**Suggested first paper figure:** three aligned panels: (A) real vs extrapolated states on a representative trajectory with explained variance; (B) median normalized error vs k, comparing persistence/linear/quadratic and marking their disagreement; (C) held-out risk vs mean jump length, comparing geometry-based and depth/speed-only policies. A fourth panel showing actual quality–latency Pareto curves belongs in the final paper only after closed-loop experiments succeed.
