# Curvature-Aware Acceleration in Latent Reasoning

**Working manuscript — v0.1 | 10 December 2026**  
**Status:** research proposal; no empirical results yet. All hypotheses below are falsifiable, not established claims.  
**Companion:** `preliminary-hypotheses-and-experiments.md`.

## Abstract (provisional)

Continuous latent reasoning replaces some intermediate language tokens with high-dimensional states that are computed sequentially. This creates an opportunity to exploit the geometry of reasoning trajectories: if successive latent states vary smoothly, several future states might be approximated using only previously computed states. We propose a training-free predictor that extrapolates latent trajectories using discrete velocity and acceleration, together with a causal, curvature-aware policy that selects the extrapolation order and jump horizon. Our central hypothesis is not that latent reasoning is universally smooth, but that its predictability is heterogeneous and that observable local geometric features can identify segments in which target-model computation can be safely reduced. We distinguish geometric approximation, functional equivalence, and actual end-to-end acceleration, and propose controlled experiments on continuous-thought autoregressive models and recurrent-depth models. We derive exact finite-difference error identities that motivate the approach and identify architecture-specific constraints on its deployment.

## 1. Introduction

Explicit chain-of-thought (CoT) incurs sequential language-model evaluations for intermediate reasoning tokens. Continuous CoT (e.g., Coconut and CODI) replaces some of those tokens with latent vectors, avoiding the need to express every intermediate computation in language. Recurrent-depth language models (e.g., Huginn and Dory) instead execute repeated shared computational blocks over a latent state before producing tokens. Both expose a discrete sequence of continuous states, but their execution and memory semantics differ.

We ask whether these states admit useful *local extrapolation*. Rather than learn a draft model, we estimate the first and second differences of the trajectory using already computed states and predict a future latent at a chosen logical time. A curvature-aware policy takes larger speculative jumps on predictable segments and fewer or no jumps on unpredictable segments.

The analogy to acceleration of diffusion trajectories is useful but limited: latent reasoning steps are learned discrete iterations, not samples of a known continuous-time ODE; there is no canonical step-size schedule or guarantee that a learned reasoning map is smooth along its iterates. We do not assume an underlying differentiable curve, monotone progress, or a semantic interpretation of any individual state.

### Research questions

1. Are latent trajectories locally predictable beyond a persistence baseline? How do first- and second-order predictors compare across horizons?
2. Can *past-only* geometry predict future extrapolation error, even after conditioning on step index, speed and scale?
3. Does geometric accuracy predict functional accuracy (answer distribution and task success)?
4. Can a causal policy reduce serial target evaluations and wall-clock latency at matched quality, beyond simple early exit or fixed-depth inference?
5. Are geometrically unpredictable transitions associated with externally measured reasoning complexity or causal importance, rather than architectural artifacts?

### Intended contributions (conditional on results)

- A systematic empirical characterization of local latent trajectory predictability and its relationship to functional importance.
- Training-free linear/quadratic latent extrapolation and a geometry-adaptive jump policy, with architecture-aware state/cache handling.
- Discrete error identities, calibrated risk–coverage analysis and controlled interventions separating state approximation from missing computation.
- A quality/compute/latency evaluation against matched-budget early stopping, random jumps, and fixed-horizon prediction.

The general idea of latent speculative execution is not claimed as novel. Related work on latent geometry, dynamic halting, and recurrent-depth acceleration must be compared before any novelty claim.

## 2. Setting and notation

Let $x$ be a fixed question or token prefix and $t=0,\ldots,T$ the **logical latent iteration**, not wall-clock time, token index (except in continuous CoT), or diffusion time. Let $h_t\in\mathbb R^d$ denote the actual state fed to the next reasoning step, recorded at the same architectural boundary each time. Tensor-valued states use a vectorized representation and Frobenius norm. Suppress $x$ from notation.

### 2.1 Recurrent-depth setting

$$h_{t+1}=F_{\theta,t}(h_t;c),\qquad y\sim D_\theta(h_T;c).$$

Here $c$ includes fixed conditioning, prelude representations and the context cache; the subscript $t$ permits loop embeddings, depth-specific caches and other nonautonomous behavior. If the recurrent update has extra mutable state $m_t$, the actual state is $s_t=(h_t,m_t)$ and $(h_{t+1},m_{t+1})=F_{\theta,t}(s_t;c)$. Extrapolating $h$ alone is legitimate as an intervention but does not reconstruct $m$. A loop jump must specify what happens to every auxiliary state.

For sequence-level recurrent computation $h_t\in\mathbb R^{n\times d}$, analyze the last valid position and full non-padding tensor separately. Last-position predictability alone does not justify skipping a full-sequence update. In autoregressive generation, analyze within-token recurrent trajectories; never concatenate unrelated token-depth trajectories.

### 2.2 Continuous autoregressive thought setting

$$h_{t+1}=F_\theta(x,h_{0:t}),\qquad y\sim D_\theta(x,h_{0:T}).$$

The recurrence is over latent positions. The correct coordinate is the actual feedback embedding (including any trained projection/normalization), not necessarily the final hidden vector. The full state includes the latent prefix, positional information and all layerwise KV entries. An endpoint prediction $\hat h_{t+k}$ cannot stand in for the entire missing prefix without changing the conditioning. We therefore distinguish predicted-prefix reconstruction from literal deletion of intermediate positions.

In both settings, a reference trajectory is obtained using the unmodified checkpoint, canonical inference configuration and fixed randomness. For varying reasoning budgets, comparisons are stratified by architecture, budget and phase.

## 3. Discrete trajectory geometry

For $t\ge1$, define backward velocity $v_t=h_t-h_{t-1}$, speed $s_t=\|v_t\|_2$. For $t\ge2$, define acceleration $a_t=v_t-v_{t-1}=h_t-2h_{t-1}+h_{t-2}$. For $t\ge3$, define jerk $j_t=a_t-a_{t-1}$.

Acceleration is not synonymous with geometric curvature: motion on a straight line with changing speed can have large acceleration. We measure both speed change and turning.

- Relative acceleration: $A_t=\|a_t\|/(\|v_t\|+\varepsilon)$.
- Turning angle: $\theta_t=\arccos(\operatorname{clip}(\langle v_t,v_{t-1}\rangle/(\|v_t\|\|v_{t-1}\|),-1,1))$ when both speeds exceed a floor.
- Tangential acceleration: $a_t^{\parallel}=\langle a_t,u_t\rangle u_t$, with $u_t=v_t/\|v_t\|$; normal acceleration $a_t^\perp=a_t-a_t^{\parallel}$.
- Discrete curvature proxy: $\kappa_t=\|a_t^\perp\|/(\|v_t\|^2+\varepsilon)$; supplement with $\|a_t^\perp\|/(\|v_t\|+\varepsilon)$ for scale-invariant turning magnitude. This proxy can miss exact reversals, so the turning angle is essential.
- Relative jerk: $J_t=\|j_t\|/(\|a_t\|+\varepsilon)$; also record absolute jerk and jerk normalized by a robust speed scale.
- Relative norm drift: $|\|h_t\|-\|h_{t-1}\||/(\|h_{t-1}\|+\varepsilon)$.

Use raw native feedback coordinates first; report RMS units ($\|z\|/\sqrt d$), and normalized geometry as sensitivity analyses. A small denominator can make ratios unstable; flag stationary segments separately, do not silently assign zero curvature. Use a scale-dependent floor fixed on calibration data. The metric is coordinate-dependent; a reparameterization can alter geometry without altering the model's function.

## 4. Training-free predictors

At an observed anchor $t$, predict $k\ge1$ steps ahead using only the history up to $t$.

**Persistence (order 0):** $\hat h^{(0)}_{t+k}=h_t$.

**Linear (order 1):**

$$\hat h^{(1)}_{t+k}=h_t+kv_t.$$

**Quadratic (order 2):**

$$\hat h^{(2)}_{t+k}=h_t+kv_t+\frac{k(k+1)}2 a_t.$$

The coefficient is $k(k+1)/2$, not $k^2/2$, because $v_t$ is a backward finite difference and constant acceleration implies $v_{t+i}=v_t+i a_t$. The predictor exactly reproduces any trajectory that is quadratic in the discrete index. A damped variant uses $\lambda a_t$ with $\lambda\in[0,1]$; $\lambda=0,1$ recover linear and quadratic prediction. A separate least-squares velocity fitted to a short past window can test whether noise makes raw differences unreliable. All predictor choices and damping constants are selected on calibration data only.

The predictor disagreement is available without evaluating the target:

$$D_{12}(t,k)=\|\hat h^{(2)}_{t+k}-\hat h^{(1)}_{t+k}\|=\frac{k(k+1)}2\|a_t\|.$$

It is a diagnostic of estimated local acceleration, not independent evidence of uncertainty. Large disagreement does not automatically imply large quadratic error; small disagreement cannot rule out a sudden future regime change.

## 5. Exact discrete error identities

Write signed prediction errors $e_p(t,k)=h_{t+k}-\hat h^{(p)}_{t+k}$. Telescoping the velocity increments gives

$$h_{t+k}=h_t+kv_t+\sum_{i=1}^{k}(k-i+1)a_{t+i}.$$

Consequently,

$$e_1(t,k)=\sum_{i=1}^{k}(k-i+1)a_{t+i},$$

$$e_2(t,k)=\sum_{i=1}^{k}(k-i+1)(a_{t+i}-a_t)
=\sum_{r=1}^{k}\binom{k-r+2}{2}j_{t+r}.$$

**Proposition 1 (conditional bounds).** If $\|a_{t+i}\|\le M$ for $1\le i\le k$, then $\|e_1(t,k)\|\le M\binom{k+1}{2}$. If $\|j_{t+i}\|\le B$ over the same interval, then $\|e_2(t,k)\|\le B\binom{k+2}{3}$. Proof: apply the triangle inequality and sum the respective coefficients.

**Proposition 2 (variation-based comparison).** If $\|a_{t+i}-a_t\|\le\eta$ over the interval, then $\|e_2\|\le\eta\binom{k+1}{2}$ and $\|e_1\|\ge(\|a_t\|-\eta)\binom{k+1}{2}$ by the reverse triangle inequality. Thus $\eta<\|a_t\|/2$ is a sufficient condition for strictly better quadratic prediction. It is not necessary.

**Proposition 3 (difference-of-errors bound).** By the reverse triangle inequality,

$$|\|e_1\|-\|e_2\||\le D_{12}\le\|e_1\|+\|e_2\|.$$

These are pointwise identities and conditional bounds, not a guarantee using observed past differences. A future trajectory can agree with every observed state and change arbitrarily at the next step. Any online horizon rule therefore requires additional assumptions, empirical calibration, or verification. For example, estimated future acceleration and jerk envelopes could suggest $k_{\max,1}=O(\sqrt{\tau/M})$ and $k_{\max,2}=O((\tau/B)^{1/3})$ for absolute error budget $\tau$; the constants and integer horizons follow from the binomial bounds. No inverse-curvature rule is theoretically justified without a calibration model.

### Functional stability (optional theory)

For recurrent state $h$, if the remaining exact transition maps are locally Lipschitz with constants $L_i$ and final logits map $g$ has constant $L_g$, endpoint injection error $\delta$ yields a final logit error bound $L_g\prod_{i=t+k}^{T-1}L_i\|\delta\|$. For greedy first-answer-token prediction, if the unperturbed logit margin is $m$ and the perturbed logits have $\ell_\infty$ error below $m/2$, the top token is preserved. Neither statement covers missing cache state, subsequent changed tokens, or an entire generated answer automatically. For autoregressive thoughts, use a norm on complete histories and include all missing-state errors. Local Jacobian estimates, perturbation experiments and readout margin can be used as empirical sensitivity measures rather than assuming a useful global Lipschitz constant.

## 6. Hypotheses and conjectures

| ID | Falsifiable claim | Primary test |
|---|---|---|
| H1 | Linear or quadratic extrapolation improves on persistence at horizons 1–4 in at least some nontrivial regions. | Paired errors at common anchors; per-horizon bootstrap CI. |
| H2 | Small past acceleration/turning predicts smaller future linear error conditional on speed, depth, scale and model. | Held-out partial correlation and prediction/coverage vs depth-only baseline. |
| H3 | Stable nonzero acceleration and low jerk identify regions where quadratic improves on linear. | Quadratic win rate and relative error by acceleration/jerk stratum. |
| H4 | A causal geometry-based policy allows larger safe jumps than a fixed/random policy at matched error or functional risk. | Risk–coverage and quality–compute frontiers. |
| H5 | Externally defined difficult problems/transitions have greater normalized acceleration, turning or jerk than matched routine ones. | Controlled symbolic complexity + perturbation-based transition importance; depth-adjusted association. |
| H6 | Routine computations are more predictable than difficult ones even after controlling for proximity to convergence and correctness. | Matched complexity groups, conditional effects, held-out tasks. |
| H7 | Small geometric errors correlate with small downstream functional errors but are imperfect predictors. | Injection experiments; answer distribution KL, accuracy and flip rates. |
| H8 | Later states may be nearly stationary; persistence or early exit can explain apparent gains. Geometry must provide incremental value over these controls. | Matched-depth comparisons and exclusion of near-stationary regions. |
| H9 | Repeated online jumps remain sufficiently stable that real serial calls and elapsed latency decrease at matched quality. | Closed-loop evaluation with actual skipped computations. |

H2 and H4 operationalize smooth vs rapidly changing trajectories. H5/H6 are exploratory semantic conjectures, not prerequisites for H9. High curvature may indicate norm changes, architectural transitions, stochastic initialization, or unproductive oscillation rather than useful computation. Difficulty cannot be defined by curvature itself. Correctness conditioning is a diagnostic, not a substitute for evaluation on all examples.

## 7. Proposed acceleration algorithm

### 7.1 Causal horizon selection

Given consecutive exact or locally recomputed states, compute $v,a,j$, turning angle and speed. Select a predictor order $p$ and horizon $k$ from a calibrated table/rule. One simple interpretable candidate uses robust recent estimates $\widehat M_t,\widehat B_t$ of acceleration and jerk, and chooses the largest horizon with predicted bound below a threshold. Alternatively choose $k$ from bins of $A_t,\theta_t,J_t$ and depth, using empirical calibration quantiles of normalized endpoint error. Include $k=0$ (abstention). A learned risk model is optional and must be labeled separately from the training-free heuristic; calibration alone is not model-weight training.

```text
compute at least three consecutive reference states (four for jerk)
while logical time < T:
    if insufficient fresh history, or no safe horizon: execute one target step
    else:
        choose p,k using ONLY currently available states, with k >= 1
        require k <= remaining logical budget
        extrapolate state(s) to logical indices t+1,...,t+k
        apply architecture-specific state/cache update
        optionally run a target correction/check, count its cost
        resume normal recurrence, rebuilding consecutive fresh history
```

An extrapolated jump from $t$ to $t+k$ replaces $k$ target transitions if no target is run inside the jump. If one target correction is used to reach $t+k+1$, total logical progress is $k+1$ with one target transition. Always report actual target transitions, not only nominal progress. Never treat a predicted anchor as an independent fresh observation. The initial implementation uses one jump, then at least two consecutive target transitions before another acceleration decision (three if using fresh jerk); later relax with uncertainty tracking. For $T=4$ warm-up can leave only one prediction, so longer native horizons are important.

### 7.2 Architecture A: recurrent-depth direct jump

Replace the boundary state $h_{t+k}$ with $\hat h_{t+k}$ and resume the recurrent block at the corresponding logical loop index. Keep fixed conditioning unchanged. Use a no-cache full-prefix forward for initial interventions; if skipping a whole tensor update, extrapolate the whole state, not just the final token. Then handle shared/per-loop KV cache explicitly for generation. A shared last-loop cache can simplify deployment but is not automatically equivalent: the final loop must still populate the appropriate cache for the current token. If an intermediate skipped cache is required for subsequent tokens, measure reconstruction/refresh costs or disallow that jump. Compare against the same cache mode without jumps.

### 7.3 Architecture B: continuous-CoT predicted-prefix block

Predict *each* missing input embedding $\hat h_{t+1},\ldots,\hat h_{t+k}$. Process the proposed embeddings as one causal block with correct masks and positions to materialize per-layer KVs, then resume exact steps. Align outputs carefully: the output at input position $i$ predicts embedding $i+1$. The cached proposed prefix is generally not the exact reference prefix. In one block pass, one can compute local residuals $\|\hat h_i-F(x,h_{0:t},\hat h_{t+1:i-1})\|$ and accept a prefix, rolling back the rest. Approximate acceptance is not distribution-preserving speculative decoding. Block processing may reduce serial depth/latency but still performs roughly the same per-position target FLOPs and can add overhead. Literal endpoint-only deletion is a distinct compression baseline, with position policy declared, not a faithful jump in the original model.

### 7.4 Verification options

Begin without verification for a clean test of geometric predictability. Then add (i) norm/scale safety checks, (ii) an exact next step on the approximated state, (iii) block residual checks for continuous CoT, or (iv) periodic reference recomputation. A target call on a predicted state measures consistency, not agreement with the unknown original future. Oracle error-based acceptance is an offline upper bound only; never include it in deployed speed figures. Compare with early exit and fixed-depth baselines at matched quality. Rollbacks and fallback compute must be accounted for.

## 8. Experimental outline

The companion protocol specifies plots, statistics, benchmarks, software and go/no-go criteria. In brief:

1. Capture canonical latent trajectories (no interventions), reproduce reported evaluation and validate replay.
2. Compute retrospective predictors for all valid anchors/horizons using past states only. Compare actual vs linear, actual vs quadratic and linear vs quadratic; plot normalized and raw error and correlation conditioned on depth, speed and task.
3. Test causal geometric risk rules and difficulty associations on held-out prompts and complexity-controlled synthetic tasks.
4. Inject predicted and oracle future states at matched times, controlling for cache and state norm; measure downstream accuracy, answer flips and readout distributions.
5. Test actual adaptive jumps and compare wall-clock latency, target calls, memory and task scores at matched quality. Report negative results and where the predictor fails.

## 9. Related work and novelty checklist

This is a focused preliminary literature screen, not an exhaustive novelty review. Sources are linked to their public pages.

- Hao et al., *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut), [arXiv:2412.06769](https://arxiv.org/abs/2412.06769), [code](https://github.com/facebookresearch/coconut). Continuous feedback embeddings and curriculum; direct architectural motivation.
- Shen et al., *CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation*, [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.36/). Fixed-budget latent thought compression; target for our inference-only method.
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, [arXiv:2502.05171](https://arxiv.org/abs/2502.05171). Recurrent-depth setup; also compare existing adaptive stopping and convergence diagnostics.
- Dilgren and Wiegreffe, *Are Latent Reasoning Models Easily Interpretable?*, [arXiv:2604.04902](https://arxiv.org/abs/2604.04902), [code](https://github.com/connordilgren/are-lrms-easily-interpretable). Matched controls, latent reasoning checkpoints and causal analyses; use for direct continuous-CoT experiments.
- Li et al., *Dynamics Within Latent Chain-of-Thought: An Empirical Study of Causal Structure*, [ICML 2026](https://proceedings.mlr.press/v306/li26c.html). Relevant to the causal role of intermediate latent steps.
- *Observable Patterns Are Not Explanations: A Causal-Geometric Analysis of Latent Reasoning Models*, [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.83/). Important caution: geometric regularities need matched controls and causal evidence.
- Kumar et al., *Geometric Latent Reasoning Induces Shorter Generations in LLMs*, [official NeurIPS 2026 code](https://github.com/idiap/GLR). Very close conceptual neighbor; trains a transition head in embedding space, rather than extrapolating an existing recurrence from past finite differences. Verify full technical overlap before submitting.
- *Rethinking Fixed-Horizon Latent Reasoning*, [arXiv:2611.24001](https://arxiv.org/abs/2611.24001). Dynamic stopping is a necessary comparator; more latent steps need not help.
- *Dory1.0-4B: A Looped Normalized-GPT*, [arXiv:2611.03998](https://arxiv.org/abs/2611.03998). Recent elastic-depth model and cache design.
- *Late Entry in Looped Language Models*, [arXiv:2611.24576](https://arxiv.org/abs/2611.24576). Close acceleration comparison for looped models: skip early depth and account for cached context. Also investigate [Loop Behind](https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i) and parallel/depth-asynchronous methods.
- *Knowledge Distillation and Speculative Decoding within the Latent Reasoning Space*, [repository record](https://escholarship.org/uc/item/6320j9p1). Potential direct overlap; full text not verified in this screen.

Additional review required: representation extrapolation/activation caching in Transformers, polynomial predictors and Anderson acceleration for fixed-point iterations, speculative decoding in continuous spaces, Jacobi/parallel-in-time decoding, recurrent early exit, and diffusion solver/caching analogies. Avoid asserting first use of geometric or speculative acceleration until this is complete.

## 10. Limitations and potential outcomes

- Polynomial extrapolation can diverge, violate learned normalization constraints, or fail on oscillatory trajectories. Include native norm projection as an ablation, never silently normalize all predictions.
- Smoothness can reflect representational collapse, convergence, or trivial repeated computation. Neither smoothness nor answer decodability establishes human-like reasoning.
- Fixed short latent budgets restrict the available anchor/horizon pairs; longer off-training rollouts are exploratory only.
- Geometric predictability need not preserve the full computational state. Conversely, large geometric deviations can be functionally benign.
- An approximate method cannot claim exact sampling guarantees without a separate proof; accuracy matching is empirical.
- If a fixed shorter budget matches baseline accuracy, adaptive extrapolation must outperform that baseline to justify its cost. If no policy outperforms depth/speed controls, reject the proposed curvature-specific mechanism rather than tune on the test set.

### Results placeholders

- [ ] Baseline checkpoint reproduction and state replay.
- [ ] Geometry/predictability figures with uncertainty.
- [ ] Held-out risk–coverage curves and matched difficulty effects.
- [ ] Oracle and predicted-state interventions.
- [ ] Quality/compute/latency frontier and ablations.
- [ ] Full related-work and licensing audit.

## 11. Conclusion (provisional)

The proposed work tests whether local finite-difference geometry offers actionable information about the predictability and dispensability of latent reasoning computation. Its success requires both reliable prediction and measurable savings relative to strong simpler alternatives. Even if the latter fails, a controlled characterization of when geometric extrapolation is and is not functionally meaningful can inform the design of future latent reasoning systems.
