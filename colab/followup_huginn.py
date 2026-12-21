#!/usr/bin/env python3
"""
Follow-up experiments on Huginn for the open questions of the manuscript (Q15, Q16, Q17, Q20, Q21, Q25).
The two training questions (Q22, Q23) are in followup_train.py, which imports this file.

Each experiment is a self-contained worker that can be sharded over GPUs:

    python followup_huginn.py --exp cap    --shard 0/2 --out OUT --data DATA   # Q16, Q17, Q20 (recorded Gram matrices)
    python followup_huginn.py --exp q15    --shard 0/4 ...                     # Q15 (+ run-time weights of Q17, output subspace of Q20)
    python followup_huginn.py --exp q16cl  --protocol direct|cot ...           # Q16 in closed loop
    python followup_huginn.py --exp q21    ...                                 # Q21 (Jacobian spectrum, fp32 arithmetic)
    python followup_huginn.py --exp q25    --bench gsm8k|synth_arith ...       # Q25

DATA is a harness output directory that already holds data/<bench>.jsonl. Results go to OUT/<exp>[_tag]/shardIofN/.
It reuses the Huginn adapter, the prompt splits and the per-prompt seeds of run_experiments.py, so a prompt has the
same trajectory here as in the main study. `--model mock` runs everything on the CPU toy model for plumbing tests.

Notation (as in the manuscript): states h_0..h_T, steps v_i = h_{i+1} - h_i (stored step Gram G[i, j] = <v_i, v_j>).
A sum-to-one predictor with memory m at anchor t is h_t + sum_{j=1}^{m-1} b_j u_j with u_j = v_{t-j} (u_1 is the most
recent step), so its squared error against any future state follows from G alone.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ======================================================================================================================
# Sum-to-one predictors from the step Gram (pure numpy; also imported by the offline analysis)
# ======================================================================================================================

def nrm_eq(G, t: int, k: int, m: int):
    """Normal-equation blocks for predicting h_{t+k} from h_t and its m-1 most recent steps."""
    idx = [t - j for j in range(1, m)]
    A = G[np.ix_(idx, idx)]
    r = G[idx, t:t + k].sum(1)
    dd = float(G[t:t + k, t:t + k].sum())
    return A, r, dd


def solve_b(A, r, ridge: float = 0.0):
    n = len(r)
    if n == 0:
        return np.zeros(0)
    lam = ridge * np.trace(A) / n
    return np.linalg.lstsq(A + lam * np.eye(n), r, rcond=None)[0]


def err2(A, r, dd, b) -> float:
    b = np.asarray(b, dtype=float)
    return float(dd - 2 * b @ r + b @ A @ b)


def hindsight_b(G, t, k, m):
    A, r, _ = nrm_eq(G, t, k, m)
    return solve_b(A, r)


def anderson_b(G, t: int, m: int, reg: float = 1e-6):
    """Anderson mixing with m residuals v_{t-1}..v_{t-m}: alpha minimizes |sum alpha_j v_{t-1-j}| with sum alpha = 1,
    the estimate of the limit is sum alpha_j h_{t-j}. Returned in the step basis (length m-1). Needs t - m >= 1."""
    idx = [t - 1 - j for j in range(m)]
    R = G[np.ix_(idx, idx)].astype(float)
    R = R + reg * np.trace(R) / m * np.eye(m)
    a = np.linalg.solve(R, np.ones(m))
    a = a / a.sum()
    return np.array([-a[i:].sum() for i in range(1, m)])


def online_ar_b(G, t: int, k: int, m: int, ridge: float = 1e-3):
    """Weights fitted on the trajectory's own past (targets h_{s+k} with s + k <= t), applied at t."""
    A, r, n = np.zeros((m - 1, m - 1)), np.zeros(m - 1), 0
    for s in range(m, t - k + 1):
        As, rs, _ = nrm_eq(G, s, k, m)
        w = 1.0 / max(G[s - 1, s - 1], 1e-300)
        A += w * As
        r += w * rs
        n += 1
    return solve_b(A, r, ridge) if n else np.zeros(m - 1)


def aitken_b(G, t: int, k: int | None, clip: float = 0.9):
    """Geometric continuation of the last step with the measured contraction ratio q = <v_{t-1}, v_{t-2}>/|v_{t-2}|^2.
    k=None extrapolates to the limit."""
    q = float(np.clip(G[t - 1, t - 2] / max(G[t - 2, t - 2], 1e-300), -clip, clip))
    if k is None:
        return np.array([q / (1 - q)])
    return np.array([sum(q ** i for i in range(1, k + 1))])


class Calib:
    """Accumulates weighted normal equations over calibration trajectories and solves for fixed weights."""

    def __init__(self):
        self.A, self.r, self.n = {}, {}, {}

    def add(self, key, G, t, k, m):
        A, r, _ = nrm_eq(G, t, k, m)
        w = 1.0 / max(G[t - 1, t - 1], 1e-300)  # each anchor weighted by its own squared recent step (as in F5)
        if key not in self.A:
            self.A[key], self.r[key], self.n[key] = np.zeros_like(A, dtype=float), np.zeros_like(r, dtype=float), 0
        self.A[key] += w * A
        self.r[key] += w * r
        self.n[key] += 1

    def weights(self):
        return {k: solve_b(self.A[k], self.r[k]).tolist() for k in self.A}


# ======================================================================================================================
# Model access
# ======================================================================================================================

def get_adapter(args):
    import torch

    ns = argparse.Namespace(huginn_revision=args.revision)
    ad = rx.ADAPTERS[args.model](ns, rx.DEPTH_SETTINGS[args.model])
    t0 = time.time()
    ad.load()
    if hasattr(ad, "model"):
        for p in ad.model.parameters():
            p.requires_grad_(False)
        if getattr(args, "fp32", False):  # same weights, arithmetic in single precision (control for rounding noise)
            ad.model.float()
            ad.dtype = torch.float32
    log(f"loaded {args.model} in {time.time() - t0:.0f}s on {ad.device} ({ad.dtype})",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    return ad


def T_of(args):
    return rx.DEPTH_SETTINGS[args.model]["T_main"]


def bench_prompts(args, bench, n, splits=None):
    exs = rx.ordered_sample(rx.load_bench(Path(args.data), bench), n)
    if splits:
        exs = [e for e in exs if e["split"] in splits]
    return exs


def shard(exs, args):
    i, n = args.shard
    return exs[i::n]


def stage_dir(args, name):
    i, n = args.shard
    root = Path(args.out) / (name + (f"_{args.tag}" if args.tag else ""))
    return rx.Stage(root, f"shard{i}of{n}", args.force)


def prefill_states(ad, ids, seed, T):
    """Reference prompt pass without cache: context and the T+1 states (model dtype, [1, S, d])."""
    import torch

    with torch.no_grad():
        ctx = ad.encode(ids, None, 0)
        h = ad.init_state(ctx, seed, 0)
        H = [h]
        for t in range(T):
            h = ad.step(h, ctx, t, None)
            H.append(h)
    return ctx, H


def step_gram(H, scope="full"):
    """H: list of [1, S, d] states. Returns the float64 step Gram on the host."""
    import torch

    X = torch.stack([h[0] for h in H]).double()
    if scope == "last":
        X = X[:, -1:, :]
    V = (X[1:] - X[:-1]).reshape(len(H) - 1, -1)
    return (V @ V.T).cpu().numpy()


def combo_state(H, t, b):
    """h_t + sum_j b_j (h_{t-j+1} - h_{t-j}) for a list of states H."""
    out = H[t].float().clone()
    for j, bj in enumerate(b, start=1):
        out = out + float(bj) * (H[t - j + 1].float() - H[t - j].float())
    return out


class Readout32:
    """Single-precision copy of the readout (final norm, coda, head) for gradients with respect to the state."""

    def __init__(self, ad):
        self.ad = ad
        if ad.name == "huginn":
            m = ad.model
            self.ln_f = copy.deepcopy(m.transformer.ln_f).float()
            self.coda = copy.deepcopy(m.transformer.coda).float()
            self.head = copy.deepcopy(m.lm_head).float()
            for mod in (self.ln_f, self.coda, self.head):
                for p in mod.parameters():
                    p.requires_grad_(False)

    def __call__(self, h, ctx):
        import torch

        if self.ad.name != "huginn":
            return self.ad.readout(h, ctx, None)
        x = self.ln_f(h)
        fr = ctx.extra["freqs"]
        if fr.is_inference():
            fr = fr.clone()
        bidx = torch.tensor(0, dtype=torch.long)
        for blk in self.coda:
            bidx -= 1
            x = blk(x, fr, bidx, None, None)
        x = self.ln_f(x[:, -1:])
        return self.head(x)[0, -1]


def output_rows(ro, h, ctx, K):
    """Rows sqrt(p_k) * d log p_k / d h for the K most likely next tokens at state h (float64 [K, S*d]).
    Their row space is the part of the state the next-token distribution is sensitive to (to first order); with these
    weights |A delta|^2 approximates 2 KL for a small state change delta (Fisher metric restricted to the top K)."""
    import torch

    with torch.inference_mode(False), torch.enable_grad():
        hh = h.detach().float().clone().requires_grad_(True)
        logp = torch.log_softmax(ro(hh, ctx).float(), -1)
        K = min(K, logp.numel())
        top = torch.topk(logp, K).indices
        rows = []
        for i in range(K):
            (g,) = torch.autograd.grad(logp[top[i]], hh, retain_graph=i < K - 1)
            rows.append(g.reshape(-1).double())
        p = logp[top].detach().exp().double()
    A = torch.stack(rows) * p.sqrt()[:, None]
    return A, top.detach(), p


def orthobasis(A, rel=1e-8):
    """Orthonormal rows spanning the row space of A ([K, D] -> [r, D])."""
    import torch

    M = A @ A.T
    ev, E = torch.linalg.eigh(M)
    keep = ev > rel * ev.max()
    return (E[:, keep].T @ A) / ev[keep].sqrt()[:, None]


# ======================================================================================================================
# cap: recorded Gram matrices for Q16 / Q17 / Q20
# ======================================================================================================================

def exp_cap(args):
    import torch

    ad = get_adapter(args)
    T = T_of(args)
    ro = Readout32(ad)
    st = stage_dir(args, "cap")
    arr = st.dir / "arrays"
    arr.mkdir(exist_ok=True)
    exs = shard(bench_prompts(args, args.bench, args.n), args)
    K = args.topk
    anchors_loc = sorted({T // 4, T // 2, 3 * T // 4})
    ks = [k for k in (1, 2, 4, 8) if k < T]
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        ids = ad.prompt_ids(ex, "direct")
        seed = rx.example_seed(ex["id"])
        ctx, H = prefill_states(ad, ids, seed, T)
        X = torch.stack([h[0] for h in H]).double()  # [T+1, S, d]
        S, d = X.shape[1], X.shape[2]
        Vp = X[1:] - X[:-1]  # [T, S, d]
        V = Vp.reshape(T, -1)
        out = dict(G_full=(V @ V.T).cpu().numpy(), G_last=(Vp[:, -1] @ Vp[:, -1].T).cpu().numpy(),
                   G_pos=torch.einsum("isd,jsd->sij", Vp, Vp).float().cpu().numpy(),
                   hnorm2_full=(X.reshape(T + 1, -1) ** 2).sum(1).cpu().numpy(),
                   hnorm2_last=(X[:, -1] ** 2).sum(1).cpu().numpy())
        # --- output subspace (Q20): steps expressed in the coordinates the next-token distribution is sensitive to
        g = torch.Generator(device=X.device).manual_seed(seed % (2**31))
        Rm = torch.randn(K, S * d, generator=g, device=X.device, dtype=torch.float64) / math.sqrt(S * d)
        out["R_full"] = (V @ Rm.T).cpu().numpy()  # random K-dimensional projection (control)
        out["R_last"] = (Vp[:, -1] @ Rm[:, :d].T).cpu().numpy()
        for tloc in anchors_loc + [T]:
            A, top, p = output_rows(ro, H[tloc], ctx, K)
            Al = A.reshape(A.shape[0], S, d)[:, -1, :]
            tag = "T" if tloc == T else str(tloc)
            out[f"Y_full_{tag}"] = (V @ A.T).cpu().numpy()  # Fisher-weighted coordinates of every step
            out[f"Y_last_{tag}"] = (Vp[:, -1] @ Al.T).cpu().numpy()
            out[f"P_full_{tag}"] = (V @ orthobasis(A).T).cpu().numpy()  # orthonormal coordinates in the subspace
            out[f"P_last_{tag}"] = (Vp[:, -1] @ orthobasis(Al).T).cpu().numpy()
            out[f"top_{tag}"], out[f"p_{tag}"] = top.cpu().numpy(), p.cpu().numpy()
            out[f"lastshare_{tag}"] = float(((Al ** 2).sum() / (A ** 2).sum()).item())
            del A, Al
        # --- the output itself along the trajectory (logit lens through the true readout)
        with torch.inference_mode():
            Z = torch.stack([torch.log_softmax(ad.readout(h, ctx, None).float(), -1) for h in H]).double()  # [T+1, V]
            PT = Z[T].exp()
            out["kl_to_final"] = (PT * (Z[T] - Z)).sum(1).cpu().numpy()
            out["entropy"] = (-(Z.exp() * Z).sum(1)).cpu().numpy()
            out["top1"] = Z.argmax(1).cpu().numpy()
            dZ = Z[1:] - Z[:-1]
            W = dZ * PT.sqrt()
            out["G_logit_pT"] = (W @ W.T).cpu().numpy()  # step Gram of log-probabilities, weighted by the final distribution
            topT = torch.topk(Z[T], min(64, Z.shape[1])).indices
            out["Z_top"] = Z[:, topT].float().cpu().numpy()
            out["Z_top_idx"] = topT.cpu().numpy()
            out["G_logit_top"] = (dZ[:, topT] @ dZ[:, topT].T).cpu().numpy()
            kl = np.full((T + 1, len(ks), 4), np.nan)  # [t, k, (persistence, linear, half-damped linear, quadratic)]
            for t in range(2, T):
                for ki, k in enumerate(ks):
                    if t + k > T:
                        continue
                    Pf = Z[t + k].exp()
                    vz, az = Z[t] - Z[t - 1], Z[t] - 2 * Z[t - 1] + Z[t - 2]
                    cands = [Z[t], Z[t] + k * vz, Z[t] + 0.5 * k * vz, Z[t] + k * vz + 0.5 * k * (k + 1) * az]
                    for ci, c in enumerate(cands):
                        kl[t, ki, ci] = float((Pf * (Z[t + k] - torch.log_softmax(c, -1))).sum())
            out["kl_logit_extrap"], out["kl_logit_ks"] = kl, np.array(ks)
        np.savez_compressed(arr / f"{ex['id']}.npz", **out)
        st.add("prompts", dict(example_id=ex["id"], split=ex["split"], benchmark=args.bench, S=S, seed=seed,
                               complexity=json.dumps(ex.get("complexity", {})), top1_final=int(out["top1"][T])))
        st.example_done(ex["id"], flush_every=16)
        del X, V, Vp, Z
        if n_done % 20 == 0:
            log(f"cap {n_done + 1}/{len(exs)}")
    st.finish({})


# ======================================================================================================================
# Shared calibration of fixed weights on calibration prompts
# ======================================================================================================================

def calibrate_prefill(ad, exs, T, anchors, ks, ms, protocol="direct", final_anchors=()):
    """Fixed weights from calibration prompts (full-state scope). Keys: 'pool|k|m' (all anchors pooled, as in F5),
    't|k|m' (one anchor), 'final|t|m' (target h_T from anchor t)."""
    cal = Calib()
    for ex in exs:
        _, H = prefill_states(ad, ad.prompt_ids(ex, protocol), rx.example_seed(ex["id"]), T)
        G = step_gram(H)
        for k in ks:
            for m in ms:
                for t in range(m, T - k + 1):
                    cal.add(f"pool|{k}|{m}", G, t, k, m)
                for t in anchors:
                    mm = min(m, t)
                    if mm >= 2 and t + k <= T:
                        cal.add(f"{t}|{k}|{m}", G, t, k, mm)
        for t in final_anchors:
            for m in ms:
                if t >= m:
                    cal.add(f"final|{t}|{m}", G, t, T - t, m)
    return cal.weights()


# ======================================================================================================================
# q15: substitution at horizons 1 and 2 with the fitted weights (and run-time weights, and the output subspace)
# ======================================================================================================================

def exp_q15(args):
    import torch

    ad = get_adapter(args)
    T = T_of(args)
    ro = Readout32(ad)
    st = stage_dir(args, "q15")
    pool = bench_prompts(args, args.bench, args.n)
    anchors = [t for t in (T // 8, T // 4, T // 2, 3 * T // 4) if t >= 3]
    ks = [1, 2]
    cal_ex = [e for e in pool if e["split"] == "calib"][: args.n_cal]
    W = calibrate_prefill(ad, cal_ex, T, anchors, ks, ms=(2, 3, 5, 8))
    rx.jdump(dict(weights=W, n_cal=len(cal_ex), anchors=anchors), st.dir / "calibration.json")
    log(f"q15 calibrated on {len(cal_ex)} prompts; pooled 3-state k=1 weights (b1, b2) = {W.get('pool|1|3')}")
    exs = shard([e for e in pool if e["split"] == "test"], args)
    skip_conds = {"exact", "persistence", "linear", "cal3", "cal3t", "hind3"}
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        ids = ad.prompt_ids(ex, "direct")
        seed = rx.example_seed(ex["id"])
        ref = rx.generate(ad, ids, T, seed, 12, capture_prefill=True, stop_fn=ad.answer_complete, keep_logits=16)
        H = ref["prefill_states"]
        ctx = ad.encode(ids, None, 0)
        G = step_gram(H)
        ref_pred, ref_ok = rx._score(ex, ref["text"])
        base = dict(example_id=ex["id"], split=ex["split"], T=T, answer_ref=ref_pred, correct_ref=ref_ok)
        rows = []
        for t in anchors:
            A_out, _, _ = output_rows(ro, H[t], ctx, args.topk)
            Q = orthobasis(A_out)  # output subspace at the anchor (causal: uses h_t only)

            def proj(delta, Q=Q):
                flat = delta.reshape(-1).double()
                return (Q.T @ (Q @ flat)).reshape(delta.shape).float()

            for k in ks:
                if t + k > T:
                    continue
                tgt, ht = H[t + k].float(), H[t].float()
                A3, r3, dd = nrm_eq(G, t, k, 3)
                conds = {
                    "exact": tgt.clone(),
                    "persistence": ht.clone(),
                    "linear": combo_state(H, t, [k]),
                    "cal3": combo_state(H, t, W[f"pool|{k}|3"]),
                    "cal3t": combo_state(H, t, W[f"{t}|{k}|3"]),
                    "cal5t": combo_state(H, t, W[f"{t}|{k}|5"]),
                    "cal8t": combo_state(H, t, W[f"{t}|{k}|8"]),
                    "hind3": combo_state(H, t, hindsight_b(G, t, k, 3)),
                    "hind8": combo_state(H, t, hindsight_b(G, t, k, min(8, t))),
                    "anderson4": combo_state(H, t, anderson_b(G, t, min(4, t - 1))),
                    "online3": combo_state(H, t, online_ar_b(G, t, k, 3)),
                    "aitken": combo_state(H, t, aitken_b(G, t, k)),
                }
                gen = torch.Generator(device=tgt.device).manual_seed(seed % (2**31) + 31 * t + k)
                noise = torch.randn(tgt.shape, generator=gen, device=tgt.device)
                conds["rand_cal3"] = tgt + noise / noise.norm() * (conds["cal3"] - tgt).norm()
                conds["outsub_linear"] = ht + proj(k * (ht - H[t - 1].float()))  # linear inside the subspace only
                conds["outsub_exact"] = ht + proj(tgt - ht)  # exact inside the subspace, persistence elsewhere
                conds["comp_exact"] = tgt - proj(tgt - ht)  # exact outside the subspace, persistence inside
                e0 = (ht - tgt).norm().item()
                for cname, inj in conds.items():
                    if args.conds and cname not in args.conds:
                        continue
                    for mode in args.modes:
                        if mode == "skip" and cname not in skip_conds:
                            continue
                        if mode == "inject":  # the k loops are executed (exact cache), then the state is replaced
                            ctrl = (lambda inj_=inj, tt=t + k: (lambda ph, i: rx.InjectAt(tt, lambda s: inj_) if ph == "prefill" else None))()
                        else:  # the k loops are skipped (cache entries copied), as in a real jump
                            ctrl = (lambda inj_=inj, t_=t, k_=k, c_=cname: (lambda ph, i: rx.FixedJump(
                                t_, k_, lambda f, a, b: inj_, c_) if ph == "prefill" else None))()
                        g = rx.generate(ad, ids, T, seed, 12, controller_fn=ctrl, stop_fn=ad.answer_complete, keep_logits=16)
                        pred, ok = rx._score(ex, g["text"])
                        err = (inj - tgt).norm().item()
                        fin = g["prefill_final"]
                        r = dict(base, t=t, k=k, condition=cname, mode=mode, answer_int=pred, correct_int=ok,
                                 answer_flip=int(not rx.num_equal(pred, ref_pred) if ref_pred is not None else pred is not None),
                                 text_changed=int(g["text"] != ref["text"]), state_err=err, persist_err=e0,
                                 err_ratio=err / (e0 + 1e-30),
                                 err_out=float((Q @ (inj - tgt).reshape(-1).double()).norm().item()),
                                 persist_err_out=float((Q @ (ht - tgt).reshape(-1).double()).norm().item()),
                                 final_dist_rel=((fin - ref["prefill_final"]).norm() / ref["prefill_final"].norm()).item(),
                                 loops=g["work"]["loops"])
                        r.update(rx.readout_compare(ref, g))
                        rows.append(r)
            del A_out, Q
        st.add("runs", rows)
        st.example_done(ex["id"], flush_every=4)
        if n_done % 5 == 0:
            log(f"q15 {n_done + 1}/{len(exs)}")
    st.finish({})


# ======================================================================================================================
# noise: how far does a small change of one state move the final state and the answer? (rounding-noise floor)
# ======================================================================================================================

def exp_noise(args):
    import torch

    ad = get_adapter(args)
    T = T_of(args)
    st = stage_dir(args, "noise")
    exs = shard([e for e in bench_prompts(args, args.bench, args.n) if e["split"] == "test"], args)
    anchors = sorted({T // 4, T // 2, 3 * T // 4})
    scales = [1e-3, 1e-2, 1e-1, 1.0]
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        ids = ad.prompt_ids(ex, "direct")
        seed = rx.example_seed(ex["id"])
        ref = rx.generate(ad, ids, T, seed, 12, capture_prefill=True, stop_fn=ad.answer_complete, keep_logits=16)
        H = ref["prefill_states"]
        hT = H[T].float()
        ref_pred, ref_ok = rx._score(ex, ref["text"])
        step_rel = [((H[i + 1].float() - H[i].float()).norm() / hT.norm()).item() for i in range(T)]
        step_rel_last = [((H[i + 1][..., -1, :] - H[i][..., -1, :]).float().norm() / hT[..., -1, :].norm()).item() for i in range(T)]
        rows = []
        for t in anchors:
            tgt, ht = H[t + 1].float(), H[t].float()
            e0 = (ht - tgt).norm().item()
            conds = {"exact": tgt.clone(), "persistence": ht.clone()}
            one = tgt.clone()  # the smallest change: one coordinate of the last position moves by about one unit in the last place
            x = one[..., -1, 0]
            one[..., -1, 0] = torch.nextafter(x, torch.full_like(x, float("inf"))) if ad.dtype == torch.float32 else x * (1 + 2.0 ** -7)
            conds["one_coordinate"] = one
            for sc in scales:
                gen = torch.Generator(device=tgt.device).manual_seed(seed % (2**31) + 31 * t + int(1e4 * sc))
                noise = torch.randn(tgt.shape, generator=gen, device=tgt.device)
                conds[f"random_{sc:g}"] = tgt + noise / noise.norm() * (sc * e0)
            for cname, inj in conds.items():
                ctrl = (lambda inj_=inj, tt=t + 1: (lambda ph, i: rx.InjectAt(tt, lambda s: inj_) if ph == "prefill" else None))()
                g = rx.generate(ad, ids, T, seed, 12, controller_fn=ctrl, capture_prefill=True, stop_fn=ad.answer_complete, keep_logits=16)
                pred, _ = rx._score(ex, g["text"])
                Hg = g["prefill_states"]
                curve = [((Hg[i].float() - H[i].float()).norm() / hT.norm()).item() for i in range(T + 1)]
                r = dict(example_id=ex["id"], split=ex["split"], T=T, t=t, condition=cname, persist_err_rel=e0 / hT.norm().item(),
                         inj_err_rel=curve[t + 1], final_dist_rel=curve[T],
                         final_dist_last=((Hg[T][..., -1, :].float() - hT[..., -1, :]).norm() / hT[..., -1, :].norm()).item(),
                         dist_curve=json.dumps([round(c, 6) for c in curve]),
                         answer_flip=int(not rx.num_equal(pred, ref_pred) if ref_pred is not None else pred is not None),
                         text_changed=int(g["text"] != ref["text"]), dtype=str(ad.dtype))
                r.update(rx.readout_compare(ref, g))
                rows.append(r)
                del Hg
        st.add("runs", rows)
        st.add("prompts", [dict(example_id=ex["id"], split=ex["split"], dtype=str(ad.dtype), correct_ref=ref_ok,
                                step_rel=json.dumps([round(c, 6) for c in step_rel]),
                                step_rel_last=json.dumps([round(c, 6) for c in step_rel_last]))])
        st.example_done(ex["id"], flush_every=4)
        if n_done % 5 == 0:
            log(f"noise {n_done + 1}/{len(exs)}")
    st.finish({})


# ======================================================================================================================
# q16cl: predict the final state at a reduced budget, for every token, and read out from the prediction
# ======================================================================================================================

class FinalJump(rx.Controller):
    """Run t0 loops, then replace the state by a prediction of the final state and stop (same cost as budget t0)."""

    def __init__(self, t0, fn):
        self.t0, self.fn = t0, fn
        self.name = "final_jump"

    def decide(self, t, fresh, T):
        if t == self.t0 and t < T:
            return rx.Action("jump", T - t, self.fn([s for _, s in fresh]), tag="final")
        return rx.STEP


def _runtime_gram(states):
    import torch

    X = torch.stack([s.reshape(-1) for s in states]).double()
    V = X[1:] - X[:-1]
    return (V @ V.T).cpu().numpy()


def final_predictor(kind, weights):
    """Returns fn(list of the last <= 6 states, newest last) -> predicted final state."""
    def fn(states):
        n = len(states)
        if kind.startswith("cal"):
            b = weights
        else:
            Gs = _runtime_gram(states)  # local step Gram: index n-2 is the most recent step
            t_loc = n - 1
            if kind.startswith("anderson"):
                b = anderson_b(Gs, t_loc, min(int(kind[8:]), t_loc - 1))
            else:
                b = aitken_b(Gs, t_loc, None)
        return combo_state(states, n - 1, b).to(states[-1].dtype)
    return fn


def exp_q16cl(args):
    ad = get_adapter(args)
    T = T_of(args)
    proto = args.protocol
    st = stage_dir(args, f"q16cl_{proto}")
    pool = bench_prompts(args, args.bench, args.n)
    budgets = [b for b in args.budgets if 6 <= b < T]
    max_new = 12 if proto == "direct" else args.max_new
    stop = ad.answer_complete if proto == "direct" else None
    ms = (2, 3, 5)
    # --- calibration: weights for the prompt pass (full state) and for decoded tokens (one position), target h_T
    cal_ex = [e for e in pool if e["split"] == "calib"][: args.n_cal]
    Wp = calibrate_prefill(ad, cal_ex, T, [], [], ms, protocol=proto, final_anchors=budgets)
    cal_d = Calib()
    n_tok = 0
    for ex in cal_ex[: args.n_cal_decode]:
        g = rx.generate(ad, ad.prompt_ids(ex, proto), T, rx.example_seed(ex["id"]), max_new, stop_fn=stop,
                        capture_tokens=set(range(1, max_new + 1, 1 if proto == "direct" else 3)))
        for sts in g["token_states"].values():
            Gd = step_gram(sts)
            n_tok += 1
            for t in budgets:
                for m in ms:
                    cal_d.add(f"final|{t}|{m}", Gd, t, T - t, m)
    Wd = cal_d.weights()
    rx.jdump(dict(prefill=Wp, decode=Wd, n_cal=len(cal_ex), n_decode_tokens=n_tok), st.dir / "calibration.json")
    log(f"q16cl calibrated: {len(cal_ex)} prompts, {n_tok} decoded tokens")
    kinds = args.kinds
    exs = shard([e for e in pool if e["split"] == "test"], args)
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        ids = ad.prompt_ids(ex, proto)
        seed = rx.example_seed(ex["id"])
        ref = rx.generate(ad, ids, T, seed, max_new, stop_fn=stop)
        ref_pred, ref_ok = rx._score(ex, ref["text"], proto)
        rows = [dict(example_id=ex["id"], split=ex["split"], protocol=proto, budget=T, kind="full", pred=ref_pred,
                     correct=ref_ok, agree_full=1, same_text=1, loops=ref["work"]["loops"], n_tokens=len(ref["tokens"]),
                     time_s=ref["time_s"])]
        for t0 in budgets:
            for kind in ["trunc"] + kinds:
                if kind == "trunc":
                    g = rx.generate(ad, ids, t0, seed, max_new, stop_fn=stop)
                else:
                    m = int(kind[3:]) if kind.startswith("cal") else 0
                    fp = final_predictor(kind, Wp.get(f"final|{t0}|{m}"))
                    fd = final_predictor(kind, Wd.get(f"final|{t0}|{m}"))
                    ctrl = (lambda fp_=fp, fd_=fd, t_=t0: (lambda ph, i: FinalJump(t_, fp_ if ph == "prefill" else fd_)))()
                    g = rx.generate(ad, ids, T, seed, max_new, controller_fn=ctrl, stop_fn=stop)
                pred, ok = rx._score(ex, g["text"], proto)
                rows.append(dict(example_id=ex["id"], split=ex["split"], protocol=proto, budget=t0, kind=kind, pred=pred,
                                 correct=ok, agree_full=int(rx.num_equal(pred, ref_pred) or (pred is None and ref_pred is None)),
                                 same_text=int(g["text"] == ref["text"]), loops=g["work"]["loops"],
                                 n_tokens=len(g["tokens"]), time_s=g["time_s"],
                                 final_dist_rel=((g["prefill_final"] - ref["prefill_final"]).norm() /
                                                 ref["prefill_final"].norm()).item()))
        st.add("runs", rows)
        st.example_done(ex["id"], flush_every=2)
        if n_done % 5 == 0:
            log(f"q16cl[{proto}] {n_done + 1}/{len(exs)}")
    st.finish({})


# ======================================================================================================================
# q25: does the geometry say something about the problem? Chain-of-thought runs with per-token trajectories
# ======================================================================================================================

def exp_q25(args):
    import torch

    ad = get_adapter(args)
    T = T_of(args)
    st = stage_dir(args, f"q25_{args.bench}")
    arr = st.dir / "arrays"
    arr.mkdir(exist_ok=True)
    exs = shard(bench_prompts(args, args.bench, args.n), args)
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        ids = ad.prompt_ids(ex, "cot")
        seed = rx.example_seed(ex["id"])
        g = rx.generate(ad, ids, T, seed, args.max_new, capture_prefill=True,
                        capture_tokens=set(range(1, args.max_new + 1)), keep_logits=args.max_new + 1)
        pred, ok = rx._score(ex, g["text"], "cot")
        toks = g["tokens"]
        out = dict(G_full=step_gram(g["prefill_states"]), G_last=step_gram(g["prefill_states"], "last"))
        idx = sorted(g["token_states"])
        if idx:
            X = torch.stack([torch.stack([s[0, 0] for s in g["token_states"][i]]) for i in idx]).double()  # [n, T+1, d]
            V = X[:, 1:] - X[:, :-1]
            sp = V.norm(dim=-1)
            out["tok_index"] = np.array(idx)
            out["tok_speed"] = sp.float().cpu().numpy()
            out["tok_cos"] = ((V[:, 1:] * V[:, :-1]).sum(-1) / (sp[:, 1:] * sp[:, :-1] + 1e-30)).float().cpu().numpy()
            out["tok_hnorm"] = X[:, -1].norm(dim=-1).float().cpu().numpy()
            out["tok_net"] = (X[:, -1] - X[:, 1]).norm(dim=-1).float().cpu().numpy()
            # distance of every state to the final state of its own trajectory (how early the state is settled)
            out["tok_dist_final"] = (X - X[:, -1:]).norm(dim=-1).float().cpu().numpy()
        lp = g["logits"]  # log-probabilities of forward i, which chose token i
        nlp = min(len(lp), len(toks))
        out["tok_id"] = np.array(toks[:nlp])
        out["tok_logp"] = np.array([float(lp[i][toks[i]]) for i in range(nlp)])
        out["tok_entropy"] = np.array([float(-(lp[i].exp() * lp[i]).sum()) for i in range(nlp)])
        out["tok_isnum"] = np.array([int(any(c.isdigit() for c in ad.decode([t]))) for t in toks[:nlp]])
        np.savez_compressed(arr / f"{ex['id']}.npz", **out)
        st.add("prompts", dict(example_id=ex["id"], split=ex["split"], benchmark=args.bench, pred=pred,
                               gold=ex.get("answer"), correct=ok, n_tokens=len(toks), prompt_len=len(ids),
                               finished=bool(toks and toks[-1] in ad.stop_ids), time_s=g["time_s"],
                               complexity=json.dumps(ex.get("complexity", {})), text=g["text"][:3000]))
        st.example_done(ex["id"], flush_every=4)
        del g
        if n_done % 5 == 0:
            log(f"q25[{args.bench}] {n_done + 1}/{len(exs)}")
    st.finish({})


# ======================================================================================================================
# q21: the local Jacobian of the transition (fp32 arithmetic)
# ======================================================================================================================

class PrefixCache:
    """Records the keys and values of a prefix during one transition, then serves them to a batch of last-position
    queries. Attention is causal, so the transition of the last position given a fixed prefix is exact this way."""

    def __init__(self):
        self.k, self.v, self.record = {}, {}, True

    def update(self, k, v, step_idx, *a, **kw):
        import torch

        s = int(step_idx)
        if self.record:
            self.k[s], self.v[s] = k, v
            return k, v
        B = k.shape[0]
        return (torch.cat([self.k[s].expand(B, -1, -1, -1), k], dim=2),
                torch.cat([self.v[s].expand(B, -1, -1, -1), v], dim=2))

    def get_seq_length(self, *a, **k):
        return 0


class LastPosMap:
    """F restricted to the last position: h_p -> F(h)_p with the prefix states fixed (batched over h_p)."""

    def __init__(self, ad, ctx, h_prefix_source, loop):
        import torch

        self.ad, self.ctx, self.loop = ad, ctx, loop
        self.h_src = h_prefix_source
        if ad.name == "huginn":
            self.pc = PrefixCache()
            S = ctx.S
            if S > 1:
                ad.model.core_block_forward(h_prefix_source[:, :S - 1], ctx.emb[:, :S - 1], ctx.extra["freqs"][:, :S - 1],
                                            None, self.pc, torch.tensor(1 + 4 * loop, dtype=torch.long), loop)
            self.pc.record = False

    def __call__(self, hp):
        """hp: [B, d] -> [B, d]."""
        import torch

        ad, ctx = self.ad, self.ctx
        B = hp.shape[0]
        if ad.name == "huginn":
            S = ctx.S
            cache = self.pc if S > 1 else None
            x, _ = ad.model.core_block_forward(hp[:, None, :], ctx.emb[:, S - 1:].expand(B, -1, -1),
                                               ctx.extra["freqs"][:, S - 1:], None, cache,
                                               torch.tensor(1 + 4 * self.loop, dtype=torch.long), self.loop)
            return x[:, 0]
        hb = self.h_src.expand(B, -1, -1).clone()
        hb[:, -1] = hp
        return ad.step(hb, ctx, self.loop, None)[:, -1]

    def jacobian(self, hp, eps_rel=0.05, chunk=1024):
        """Dense d x d Jacobian by central differences (column j = dF/dh_j)."""
        import torch

        d = hp.numel()
        eps = eps_rel * hp.pow(2).mean().sqrt().item()
        J = torch.empty(d, d, device=hp.device, dtype=torch.float32)
        eye = torch.eye(d, device=hp.device, dtype=hp.dtype)
        for s in range(0, d, chunk):
            E = eye[s:s + chunk] * eps
            J[:, s:s + chunk] = ((self(hp[None] + E) - self(hp[None] - E)) / (2 * eps)).float().T
        return J


def exp_q21(args):
    import torch

    ad = get_adapter(args)
    if ad.name == "huginn":  # weights as in the reference configuration, arithmetic in single precision
        ad.model.float()
        ad.dtype = torch.float32
    T = T_of(args)
    st = stage_dir(args, "q21")
    arr = st.dir / "arrays"
    arr.mkdir(exist_ok=True)
    exs = shard([e for e in bench_prompts(args, args.bench, args.n_pool) if e["split"] == "test"][: args.n], args)
    anchors = [t for t in args.anchors if 1 <= t < T]
    for n_done, ex in enumerate(exs):
        ids = ad.prompt_ids(ex, "direct")
        seed = rx.example_seed(ex["id"])
        ctx, H = prefill_states(ad, ids, seed, T)
        H = [h.float() for h in H]
        for t in anchors:
            key = f"{ex['id']}|{t}"
            if key in st.done_ids:
                continue
            t0 = time.time()
            with torch.inference_mode():
                h, hm, hn = H[t], H[t - 1], H[t + 1]
                v, vn = h - hm, hn - h
                row = dict(example_id=ex["id"], split=ex["split"], t=t, S=ctx.S)
                # ---- full state: is the next step the linear image of the last one?
                hn_, vn_ = h.norm().item(), v.norm().item()
                eps = max(min(1e-2 * hn_, vn_), 1e-4 * hn_) / (vn_ + 1e-30)  # probe no larger than the step itself
                Jv = (ad.step(h + eps * v, ctx, t, None) - ad.step(h - eps * v, ctx, t, None)).float() / (2 * eps)
                row.update(cos_actual=float((v * vn).sum() / (v.norm() * vn.norm())),
                           ratio_actual=float(vn.norm() / v.norm()),
                           cos_linear=float((v * Jv).sum() / (v.norm() * Jv.norm())),
                           gain_linear=float(Jv.norm() / v.norm()),
                           lin_err=float((vn - Jv).norm() / vn.norm()),
                           lin_cos=float((vn * Jv).sum() / (vn.norm() * Jv.norm())))
                mus, gains = [], []
                gen = torch.Generator(device=h.device).manual_seed(seed % (2**31) + t)
                for _ in range(args.probes):  # random directions: trace(J)/D and trace(J^T J)/D
                    u = torch.randn(h.shape, generator=gen, device=h.device)
                    e2 = 1e-2 * h.norm().item() / u.norm().item()
                    Ju = (ad.step(h + e2 * u, ctx, t, None) - ad.step(h - e2 * u, ctx, t, None)).float() / (2 * e2)
                    mus.append(float((u * Ju).sum() / (u * u).sum()))
                    gains.append(float(Ju.norm() / u.norm()))
                row.update(mu_random=float(np.mean(mus)), gain_random=float(np.sqrt(np.mean(np.square(gains)))))
                # ---- last position: dense Jacobian of its own block (the spectrum of the full Jacobian is the union
                #      of such blocks over positions, because the full Jacobian is block triangular)
                Fp = LastPosMap(ad, ctx, h, t)
                hp, vp, vnp = h[0, -1], v[0, -1], vn[0, -1]
                J = Fp.jacobian(hp, chunk=args.chunk).double()
                Jvp = J @ vp.double()
                Fp_prev = LastPosMap(ad, ctx, hm, t)  # prefix as it was one loop earlier
                self_part = (Fp_prev(hp[None])[0] - hp).float()  # F_p(h_t^p; old prefix) - F_p(h_{t-1}), and F_p(h_{t-1}) = h_t^p
                ctx_part = vnp - self_part
                row.update(p_cos_actual=float((vp * vnp).sum() / (vp.norm() * vnp.norm())),
                           p_ratio_actual=float(vnp.norm() / vp.norm()),
                           p_cos_selfJ=float((vp.double() * Jvp).sum() / (vp.double().norm() * Jvp.norm())),
                           p_gain_selfJ=float(Jvp.norm() / vp.double().norm()),
                           p_self_frac=float(self_part.norm() ** 2 / (vnp.norm() ** 2)),
                           p_ctx_frac=float(ctx_part.norm() ** 2 / (vnp.norm() ** 2)),
                           p_self_ctx_cos=float((self_part * ctx_part).sum() / (self_part.norm() * ctx_part.norm() + 1e-30)),
                           p_self_lin_err=float((self_part.double() - Jvp).norm() / (self_part.norm() + 1e-30)),
                           p_cos_self=float((vp * self_part).sum() / (vp.norm() * self_part.norm() + 1e-30)),
                           p_cos_ctx=float((vp * ctx_part).sum() / (vp.norm() * ctx_part.norm() + 1e-30)))
                Usv, sv, Vh = torch.linalg.svd(J)
                vhat = (vp.double() / vp.double().norm())
                Js = 0.5 * (J + J.T)
                ws, Qs = torch.linalg.eigh(Js)
                try:
                    ev = torch.linalg.eigvals(J)
                except Exception:  # noqa: BLE001
                    ev = torch.from_numpy(np.linalg.eigvals(J.cpu().numpy()))
                ev = ev.cpu().numpy().astype(np.complex64)
                row.update(p_spec_radius=float(np.abs(ev).max()), p_sv_max=float(sv[0]), p_sv_median=float(sv.median()),
                           p_n_expanding=int((np.abs(ev) > 1).sum()), p_trace_mean=float(torch.diagonal(J).mean()),
                           p_sym_frac_neg=float((ws < 0).double().mean()), seconds=time.time() - t0)
                np.savez_compressed(arr / f"{ex['id']}_t{t}.npz", eig=ev, sv=sv.float().cpu().numpy(),
                                    sym_eig=ws.float().cpu().numpy(),
                                    step_w_sym=((Qs.T @ vhat) ** 2).float().cpu().numpy(),
                                    step_w_rsv=((Vh @ vhat) ** 2).float().cpu().numpy())
                del J, Js, Qs, Usv, Vh
            st.add("cells", row)
            st.example_done(key, flush_every=2)
            log(f"q21 {ex['id']} t={t} {time.time() - t0:.0f}s  cos={row['cos_actual']:.3f} lin={row['cos_linear']:.3f} "
                f"radius={row['p_spec_radius']:.3f}")
    st.finish({})


# ======================================================================================================================

EXPS = dict(cap=exp_cap, q15=exp_q15, q16cl=exp_q16cl, q25=exp_q25, q21=exp_q21, noise=exp_noise)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="harness output dir that holds data/<bench>.jsonl")
    ap.add_argument("--model", default="huginn", choices=["huginn", "mock"])
    ap.add_argument("--revision", default="main")
    ap.add_argument("--bench", default="gsm8k")
    ap.add_argument("--shard", default="0/1", type=lambda s: tuple(int(x) for x in s.split("/")))
    ap.add_argument("--n", type=int, default=768, help="prompts taken from the hashed order (before the split filter)")
    ap.add_argument("--n-cal", type=int, default=128)
    ap.add_argument("--n-cal-decode", type=int, default=12)
    ap.add_argument("--n-pool", type=int, default=768)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--protocol", default="direct", choices=["direct", "cot"])
    ap.add_argument("--budgets", type=int, nargs="*", default=[8, 12, 16, 20, 24])
    ap.add_argument("--kinds", nargs="*", default=["cal2", "cal3", "cal5", "anderson4", "aitken"])
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--anchors", type=int, nargs="*", default=[2, 4, 8, 16, 24, 31])
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fp32", action="store_true", help="same weights, single-precision arithmetic (control for rounding noise)")
    ap.add_argument("--conds", nargs="*", default=[], help="q15: only these conditions")
    ap.add_argument("--modes", nargs="*", default=["inject", "skip"], help="q15: inject and/or skip")
    ap.add_argument("--force", action="store_true")
    return ap


def main(extra_exps=None, parser=None):
    args = (parser or build_parser()).parse_args()
    exps = dict(EXPS, **(extra_exps or {}))
    log(f"exp={args.exp} shard={args.shard} model={args.model} out={args.out}")
    exps[args.exp](args)
    log("DONE")


if __name__ == "__main__":
    main()
