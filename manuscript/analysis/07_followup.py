"""Follow-up questions on Huginn (Q15, Q16, Q17, Q20, Q21, Q22, Q23, Q25): statistics from the follow-up runs
(colab/followup_huginn.py, colab/followup_train.py). Reads outputs/followup/out, prints one block per question and
writes outputs/followup/results.json. Usage: python 07_followup.py [q16 q17 q20 q15 q21 q25 q22 q23]"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from common import *

sys.path.insert(0, str(REPO / "colab"))
import followup_huginn as fh  # noqa: E402

FU = Path(os.environ.get("LA_FOLLOWUP", REPO / "outputs" / "followup" / "out"))
T = int(os.environ.get("LA_T", 32))
PREC = os.environ.get("LA_PREC", "")  # "" = reference arithmetic (bf16); "fp32" = the single-precision control runs
SUF = f"_{PREC}" if PREC else ""
RES = {}
TABS = {}  # every printed table, keyed "<precision>|<title>", for the manuscript exhibits (08_followup_exhibits.py)


def tab(exp, name):
    files = sorted(glob.glob(str(FU / exp / "*" / f"{name}-part*.parquet")))
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if files else pd.DataFrame()


def arrays(exp):
    return {Path(p).stem: p for p in glob.glob(str(FU / exp / "*" / "arrays" / "*.npz"))}


def bm(v, d=3, scale=1.0):
    m, lo, hi = boot_mean(np.asarray(v, dtype=float))
    return f"{m * scale:.{d}f} [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"


def put(key, v):
    m, lo, hi = boot_mean(np.asarray(v, dtype=float))
    RES[key] = dict(mean=m, lo=lo, hi=hi, n=int(np.sum(~np.isnan(np.asarray(v, dtype=float)))))
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def show(title, rows, cols):
    print(f"\n### {title}")
    print(pd.DataFrame(rows, columns=cols).to_string(index=False))
    TABS[f"{PREC or 'bf16'}|{title}"] = dict(cols=[str(c) for c in cols], rows=[[str(x) for x in r] for r in rows])


_CAP = None


def cap():
    global _CAP
    if _CAP is None:
        P = tab("cap" + SUF, "prompts").drop_duplicates("example_id")
        A = arrays("cap" + SUF)
        P = P[P.example_id.isin(A)]
        _CAP = (P, A)
    return _CAP


def grams(split, key="G_full", transform=None):
    P, A = cap()
    out = {}
    for eid in P[P.split == split].example_id:
        z = np.load(A[eid])
        if key.startswith(("Y_", "P_", "R_")):
            Y = z[key].astype(float)
            out[eid] = Y @ Y.T
        else:
            out[eid] = z[key].astype(float)
    return out


def median_ratio(per_anchor_err, per_anchor_base):
    """The manuscript's per-prompt statistic: median error over anchors divided by median persistence error."""
    return float(np.median(per_anchor_err) / np.median(per_anchor_base))


# ---------------------------------------------------------------------------------------------------------------------
def fit_pool(Gs, k, m, t_lo, t_hi):
    c = fh.Calib()
    for G in Gs.values():
        for t in range(max(t_lo, m), t_hi + 1):
            c.add("w", G, t, k, m)
    return np.array(c.weights()["w"])


def q16():
    print("\n==================== Q16: predict the final state from an early part of the trajectory")
    for scope in ("G_full", "G_last"):
        cal, te = grams("calib", scope), grams("test", scope)
        rows = []
        t0s = [t for t in (4, 8, 12, 16, 20, 24, 28) if t < T]
        meth = ["linear", "cal2", "cal3", "cal5", "cal8", "hind2", "hind3", "hind5", "hind8", "hind_all", "anderson4", "aitken"]
        res = {m_: {} for m_ in meth}
        for t0 in t0s:
            k = T - t0
            W = {}
            for m in (2, 3, 5, 8):
                if m <= t0:
                    c = fh.Calib()
                    for G in cal.values():
                        c.add("w", G, t0, k, m)
                    W[m] = np.array(c.weights()["w"])
            acc = {m_: [] for m_ in meth}
            for G in te.values():
                def r(b, m):
                    A, rr, dd = fh.nrm_eq(G, t0, k, m)
                    return np.sqrt(max(fh.err2(A, rr, dd, b), 0) / dd)
                acc["linear"].append(r([k], 2))
                for m in (2, 3, 5, 8):
                    if m <= t0:
                        acc[f"cal{m}"].append(r(W[m], m))
                        acc[f"hind{m}"].append(r(fh.hindsight_b(G, t0, k, m), m))
                acc["hind_all"].append(r(fh.hindsight_b(G, t0, k, t0), t0))
                if t0 >= 5:
                    acc["anderson4"].append(r(fh.anderson_b(G, t0, 4), 4))
                acc["aitken"].append(r(fh.aitken_b(G, t0, None), 2))
            for m_ in meth:
                res[m_][t0] = put(f"q16/{scope}/{m_}/t{t0}", acc[m_]) if acc[m_] else "-"
        for m_ in meth:
            rows.append([m_] + [res[m_][t0] for t0 in t0s])
        show(f"error of the predicted final state relative to persistence (= truncation), scope {scope[2:]}, "
             f"{len(te)} test prompts", rows, ["predictor"] + [f"t0={t}" for t in t0s])
    for proto in ("direct", "cot"):
        r = tab(f"q16cl_{proto}" + SUF, "runs")
        if r.empty:
            continue
        r = r.drop_duplicates(["example_id", "budget", "kind"])
        n = r.example_id.nunique()
        rows = []
        full = r[r.kind == "full"].set_index("example_id")
        for b in sorted(r.budget.unique()):
            if b == T:
                continue
            tr = r[(r.budget == b) & (r.kind == "trunc")].set_index("example_id")
            for kind in ["trunc"] + sorted(set(r.kind) - {"trunc", "full"}):
                g = r[(r.budget == b) & (r.kind == kind)].set_index("example_id").reindex(tr.index)
                rows.append([b, kind, bm(g.agree_full, 1, 100), bm(g.agree_full - tr.agree_full, 1, 100),
                             bm(g.correct.astype(float), 1, 100), bm(g.correct.astype(float) - tr.correct.astype(float), 1, 100),
                             bm(g.final_dist_rel, 3) if "final_dist_rel" in g else "-"])
                put(f"q16cl/{proto}/{kind}/b{b}/agree", g.agree_full)
                put(f"q16cl/{proto}/{kind}/b{b}/dagree", g.agree_full - tr.agree_full)
                put(f"q16cl/{proto}/{kind}/b{b}/acc", g.correct.astype(float))
        show(f"closed loop, {proto} protocol, {n} test prompts (full budget accuracy {bm(full.correct.astype(float), 1, 100)})",
             rows, ["budget", "readout state", "agree with full %", "diff to truncation (pp)", "accuracy %",
                    "acc diff to truncation (pp)", "final state dist"])


# ---------------------------------------------------------------------------------------------------------------------
def q17():
    print("\n==================== Q17: weights computed from the trajectory at run time")
    P, A = cap()
    cal = grams("calib")
    te_ids = list(P[P.split == "test"].example_id)
    for k in (1, 2, 4):
        t_lo, t_hi = 9, T - k
        Wc = {m: fit_pool(cal, k, m, t_lo, t_hi) for m in (3, 5, 8)}
        acc = {}

        def add(name, v):
            acc.setdefault(name, []).append(v)

        for eid in te_ids:
            z = np.load(A[eid])
            G, Gp = z["G_full"].astype(float), z["G_pos"].astype(float)
            E = {}
            base = []
            for t in range(t_lo, t_hi + 1):
                def e(b, m):
                    A_, r_, dd = fh.nrm_eq(G, t, k, m)
                    return np.sqrt(max(fh.err2(A_, r_, dd, b), 0))
                base.append(np.sqrt(G[t:t + k, t:t + k].sum()))
                E.setdefault("linear", []).append(e([k], 2))
                for m in (3, 5, 8):
                    E.setdefault(f"calibrated fixed, m={m}", []).append(e(Wc[m], m))
                    E.setdefault(f"hindsight bound, m={m}", []).append(e(fh.hindsight_b(G, t, k, m), m))
                for m in (2, 3, 4, 6):
                    E.setdefault(f"Anderson, {m} residuals", []).append(e(fh.anderson_b(G, t, m), m))
                    E.setdefault(f"Anderson regularized, {m} residuals", []).append(e(fh.anderson_b(G, t, m, reg=1e-1), m))
                for m in (2, 3, 5):
                    E.setdefault(f"own-past fit, m={m}", []).append(e(fh.online_ar_b(G, t, k, m), m))
                    E.setdefault(f"own-past fit (ridge 0.1), m={m}", []).append(e(fh.online_ar_b(G, t, k, m, ridge=0.1), m))
                E.setdefault("geometric (measured ratio)", []).append(e(fh.aitken_b(G, t, k), 2))
                # per-position weights (each prompt position gets its own weights)
                idx = [t - 1, t - 2]
                Ap = Gp[:, idx][:, :, idx]
                rp = Gp[:, idx, t:t + k].sum(-1)
                ddp = Gp[:, t:t + k, t:t + k].sum((-1, -2))
                lam = 1e-9 * np.trace(Ap, axis1=1, axis2=2)[:, None, None] * np.eye(2)
                bh = np.linalg.solve(Ap + lam, rp[..., None])[..., 0]
                e2 = ddp - 2 * (bh * rp).sum(-1) + np.einsum("pi,pij,pj->p", bh, Ap, bh)
                E.setdefault("hindsight bound, m=3, per position", []).append(np.sqrt(max(e2.sum(), 0)))
                An, rn = np.zeros_like(Ap), np.zeros_like(rp)
                for s in range(3, t - k + 1):  # own-past fit per position
                    ix = [s - 1, s - 2]
                    w = 1.0 / np.maximum(Gp[:, s - 1, s - 1], 1e-30)
                    An += w[:, None, None] * Gp[:, ix][:, :, ix]
                    rn += w[:, None] * Gp[:, ix, s:s + k].sum(-1)
                lam = 1e-3 * np.trace(An, axis1=1, axis2=2)[:, None, None] * np.eye(2) + 1e-30 * np.eye(2)
                bo = np.linalg.solve(An + lam, rn[..., None])[..., 0]
                e2 = ddp - 2 * (bo * rp).sum(-1) + np.einsum("pi,pij,pj->p", bo, Ap, bo)
                E.setdefault("own-past fit, m=3, per position", []).append(np.sqrt(max(e2.sum(), 0)))
            for name, v in E.items():
                add(name, median_ratio(v, base))
        rows = [[name, put(f"q17/k{k}/{name}", v), f"{100 * np.mean(np.array(v) < 1):.0f}"] for name, v in acc.items()]
        show(f"horizon k={k}: error ratio to persistence (per prompt: median over anchors t in [{t_lo}, {t_hi}]), "
             f"{len(te_ids)} test prompts", rows, ["predictor", "rho", "% prompts with rho < 1"])
    # reference: the three-state family on the manuscript's anchor set (t >= 3)
    rows = []
    te = grams("test")
    for k in (1, 2):
        W3 = fit_pool(cal, k, 3, 3, T - k)
        r_cal, r_h = [], []
        for G in te.values():
            ts = range(3, T - k + 1)
            b0 = [np.sqrt(G[t:t + k, t:t + k].sum()) for t in ts]
            r_cal.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, k, 3), W3), 0)) for t in ts], b0))
            r_h.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, k, 3), fh.hindsight_b(G, t, k, 3)), 0)) for t in ts], b0))
        rows.append([k, np.round(W3, 3).tolist(), put(f"q17/ref/cal3/k{k}", r_cal), put(f"q17/ref/hind3/k{k}", r_h)])
    show("check against F5 (anchors t >= 3; weights in the step basis)", rows, ["k", "(b1, b2)", "rho calibrated", "rho hindsight"])


# ---------------------------------------------------------------------------------------------------------------------
def geom_stats(G, t_lo=3, t_hi=T - 1):
    d = np.sqrt(np.maximum(np.diag(G), 1e-300))
    cos = np.array([G[t, t - 1] / (d[t] * d[t - 1]) for t in range(t_lo, t_hi + 1)])
    ratio = np.array([d[t] / d[t - 1] for t in range(t_lo, t_hi + 1)])
    return cos, ratio


def q20():
    print("\n==================== Q20: is the part of the trajectory the output depends on smoother?")
    P, A = cap()
    systems = [("full state", "G_full"), ("output subspace at h_T, Fisher metric", "Y_full_T"),
               ("output subspace at h_T, orthonormal", "P_full_T"), ("random subspace, same dimension", "R_full"),
               ("last position", "G_last"), ("last position, output subspace (Fisher)", "Y_last_T"),
               ("last position, output subspace (orthonormal)", "P_last_T"), ("last position, random subspace", "R_last"),
               ("log-probabilities, weighted by final distribution", "G_logit_pT"),
               ("log-probabilities of the 64 most likely tokens", "G_logit_top")]
    rows = []
    for name, key in systems:
        cal, te = grams("calib", key), grams("test", key)
        W3 = fit_pool(cal, 1, 3, 3, T - 1)
        ang, rr, lin, c3, h3, frac = [], [], [], [], [], []
        full = grams("test", "G_last" if "last" in key else "G_full") if key[0] in "YPR" else None
        for eid, G in te.items():
            cos, ratio = geom_stats(G)
            ang.append(np.degrees(np.arccos(np.clip(np.median(cos), -1, 1))))
            rr.append(np.median(ratio))
            ts = range(3, T)
            b0 = [np.sqrt(G[t, t]) for t in ts]
            lin.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, 2), [1.0]), 0)) for t in ts], b0))
            c3.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, 3), W3), 0)) for t in ts], b0))
            h3.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, 3), fh.hindsight_b(G, t, 1, 3)), 0)) for t in ts], b0))
            if key[0] == "P":
                frac.append(np.diag(G)[3:].sum() / np.diag(full[eid])[3:].sum())
        rows.append([name, put(f"q20/{key}/angle", ang), put(f"q20/{key}/ratio", rr), put(f"q20/{key}/rho_lin", lin),
                     put(f"q20/{key}/rho_cal3", c3), put(f"q20/{key}/rho_hind3", h3),
                     bm(frac, 4) if frac else "-"])
    show(f"geometry by coordinate system, horizon 1, anchors t >= 3, {len(te)} test prompts", rows,
         ["coordinates", "turning angle (deg, median per prompt)", "speed ratio", "rho linear", "rho calibrated",
          "rho hindsight", "share of step energy"])
    # local output subspaces (computed at the anchor itself, so usable at run time)
    rows = []
    for tloc in sorted({T // 4, T // 2, 3 * T // 4}):
        for name, key in (("Fisher", f"Y_full_{tloc}"), ("orthonormal", f"P_full_{tloc}")):
            te, fullg = grams("test", key), grams("test", "G_full")
            a_s, a_f, l_s, l_f = [], [], [], []
            for eid, G in te.items():
                ts = range(tloc, min(tloc + 4, T))
                for Gx, aa, ll in ((G, a_s, l_s), (fullg[eid], a_f, l_f)):
                    d = np.sqrt(np.maximum(np.diag(Gx), 1e-300))
                    aa.append(np.degrees(np.arccos(np.clip(np.median([Gx[t, t - 1] / (d[t] * d[t - 1]) for t in ts]), -1, 1))))
                    ll.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(Gx, t, 1, 2), [1.0]), 0)) for t in ts], [d[t] for t in ts]))
            rows.append([tloc, name, put(f"q20/local/{key}/angle", a_s), bm(a_f, 1), put(f"q20/local/{key}/rho_lin", l_s), bm(l_f, 3)])
    show("output subspace computed at the anchor (steps t..t+3)", rows,
         ["anchor", "metric", "angle in subspace", "angle full state", "rho linear in subspace", "rho linear full state"])
    # extrapolating the output distribution itself
    ks = None
    acc = {}
    conv = []
    for eid in P[P.split == "test"].example_id:
        z = np.load(A[eid])
        kl, ks = z["kl_logit_extrap"], z["kl_logit_ks"]
        conv.append(np.stack([z["kl_to_final"], (z["top1"] == z["top1"][-1]).astype(float), z["entropy"]]))
        for ki, k in enumerate(ks):
            v = kl[3:, ki, :]
            v = v[~np.isnan(v[:, 0])]
            for ci_, nm in enumerate(["persistence", "linear", "half-damped linear", "quadratic"]):
                acc.setdefault((int(k), nm), []).append(np.median(v[:, ci_]))
    rows = []
    for k in ks:
        base = np.array(acc[(int(k), "persistence")])
        for nm in ["linear", "half-damped linear", "quadratic"]:
            v = np.array(acc[(int(k), nm)])
            rows.append([int(k), nm, bm(base, 4), bm(v, 4), put(f"q20/logit/k{k}/{nm}/win", (v < base).astype(float))])
    show("extrapolating log-probabilities: KL(true future output || predicted), median over anchors per prompt", rows,
         ["k", "predictor", "KL persistence", "KL predictor", "share of prompts where predictor is better"])
    conv = np.stack(conv)
    rows = [[t, bm(conv[:, 0, t], 4), bm(conv[:, 1, t], 1, 100), f"{conv[:, 2, t].mean():.3f}"] for t in (1, 2, 4, 8, 12, 16, 20, 24, 28, 31, 32) if t <= T]
    for t in [t for t in (4, 8, 12, 16, 20, 24) if t <= T]:
        put(f"q20/conv/top1_t{t}", conv[:, 1, t])
        put(f"q20/conv/kl_t{t}", conv[:, 0, t])
    show("the output along the trajectory (first answer token)", rows, ["loop t", "KL(final || readout at t)", "same top-1 token as final %", "entropy"])


# ---------------------------------------------------------------------------------------------------------------------
def q15():
    print("\n==================== Q15: is the smaller state error of the fitted weights visible in the output?")
    r = tab("q15" + SUF, "runs").drop_duplicates(["example_id", "t", "k", "condition", "mode"])
    if r.empty:
        return
    n = r.example_id.nunique()
    order = ["exact", "persistence", "linear", "cal3", "cal3t", "cal5t", "cal8t", "hind3", "hind8", "anderson4", "online3",
             "aitken", "rand_cal3", "outsub_linear", "outsub_exact", "comp_exact"]
    for k in (1, 2):
        for mode in ("inject", "skip"):
            g = r[(r.k == k) & (r["mode"] == mode)]
            per = g.groupby(["example_id", "condition"]).agg(
                flip=("answer_flip", "mean"), txt=("text_changed", "mean"), top1=("top1_flip_first", "mean"),
                kl=("kl_first", "mean"), err=("err_ratio", "mean"), fin=("final_dist_rel", "mean"),
                eo=("err_out", "mean"), po=("persist_err_out", "mean")).reset_index()
            pv = {c: per.pivot(index="example_id", columns="condition", values=c) for c in ("flip", "txt", "top1", "kl", "err", "fin", "eo", "po")}
            rows = []
            for c in [c for c in order if c in pv["flip"].columns]:
                klr = boot_ratio_of_sums(pv["kl"][c].values, pv["kl"]["persistence"].values)
                rows.append([c, bm(pv["err"][c], 3), bm(pv["eo"][c] / pv["po"][c], 3), bm(pv["flip"][c], 1, 100),
                             bm(pv["flip"][c] - pv["flip"]["persistence"], 1, 100), bm(pv["top1"][c], 1, 100),
                             bm(pv["kl"][c], 4), f"{klr[0]:.3f} [{klr[1]:.3f}, {klr[2]:.3f}]", bm(pv["fin"][c], 4)])
                put(f"q15/k{k}/{mode}/{c}/flip", pv["flip"][c])
                put(f"q15/k{k}/{mode}/{c}/dflip", pv["flip"][c] - pv["flip"]["persistence"])
                put(f"q15/k{k}/{mode}/{c}/kl", pv["kl"][c])
                put(f"q15/k{k}/{mode}/{c}/err", pv["err"][c])
                RES[f"q15/k{k}/{mode}/{c}/klratio"] = dict(mean=klr[0], lo=klr[1], hi=klr[2])
            show(f"k={k}, mode={mode} ({'loops executed, state replaced' if mode == 'inject' else 'loops skipped, cache copied'}), "
                 f"{n} test prompts, anchors pooled per prompt", rows,
                 ["state written", "state error / persistence", "error in output subspace / persistence", "answers changed %",
                  "diff to persistence (pp)", "first token changed %", "KL first token", "KL / KL persistence", "final state dist"])
    g = r[(r.k == 1) & (r["mode"] == "inject")]
    cs = [c for c in ["persistence", "cal3", "cal3t", "hind3", "hind8"] if c in set(g.condition)][:4]
    rows = []
    for t in sorted(g.t.unique()):
        row = [t]
        for c in cs:
            x = g[(g.t == t) & (g.condition == c)]
            pe = g[(g.t == t) & (g.condition == "persistence")].set_index("example_id").kl_first
            xk = x.set_index("example_id").kl_first.reindex(pe.index)
            klr = boot_ratio_of_sums(xk.values, pe.values) if pe.sum() > 0 else (float("nan"),) * 3
            RES[f"q15/k1/inject/t{t}/{c}/klratio"] = dict(mean=klr[0], lo=klr[1], hi=klr[2])
            row += [put(f"q15/k1/inject/t{t}/{c}/err", x.err_ratio), bm(x.answer_flip, 1, 100), f"{x.kl_first.mean():.2e}",
                    f"{klr[0]:.2f} [{klr[1]:.2f}, {klr[2]:.2f}]"]
        rows.append(row)
    show("k=1, inject, by anchor", rows, ["t"] + [f"{c} {m}" for c in cs for m in ("err", "flip %", "KL", "KL/pers")])


# ---------------------------------------------------------------------------------------------------------------------
def q21():
    print("\n==================== Q21: the local Jacobian of the transition")
    c = tab("q21", "cells").drop_duplicates(["example_id", "t"])
    if c.empty:
        return
    A = arrays("q21")
    extra = []
    for _, row in c.iterrows():
        z = np.load(A[f"{row.example_id}_t{row.t}"])
        ev, sv, se, w, wr = z["eig"], z["sv"], z["sym_eig"], z["step_w_sym"].astype(float), z["step_w_rsv"].astype(float)
        w, wr = w / w.sum(), wr / wr.sum()
        o = np.argsort(-w)
        extra.append(dict(example_id=row.example_id, t=row.t, frac_re_neg=float((ev.real < 0).mean()),
                          med_abs=float(np.median(np.abs(ev))), n_abs_gt_09=int((np.abs(ev) > 0.9).sum()),
                          n_near_one=int((np.abs(ev - 1) < 0.2).sum()), n_near_minus_one=int((np.abs(ev + 1) < 0.2).sum()),
                          max_re=float(ev.real.max()), min_re=float(ev.real.min()),
                          step_mass_neg=float(w[se < 0].sum()), step_rayleigh=float((w * se).sum()),
                          step_part=float(1 / (w ** 2).sum()), step_mass_top50sym=float(w[o[:50]].sum()),
                          step_mass_top50sv=float(wr[:50].sum()), step_gain2=float((wr * sv.astype(float) ** 2).sum()),
                          sym_min=float(se.min()), sym_max=float(se.max()), sv_med=float(np.median(sv))))
    c = c.merge(pd.DataFrame(extra), on=["example_id", "t"])
    n = c.example_id.nunique()
    blocks = [
        ("full state: does the linearization reproduce the turn?",
         ["cos_actual", "cos_linear", "lin_err", "ratio_actual", "gain_linear", "mu_random", "gain_random"]),
        ("last position: its own block of the Jacobian",
         ["p_cos_actual", "p_cos_selfJ", "p_gain_selfJ", "p_spec_radius", "p_n_expanding", "p_sv_max", "sv_med", "p_trace_mean"]),
        ("last position: spectrum", ["frac_re_neg", "med_abs", "n_abs_gt_09", "n_near_one", "n_near_minus_one", "max_re", "min_re",
                                     "p_sym_frac_neg", "sym_min", "sym_max"]),
        ("last position: where the step sits in the spectrum",
         ["step_rayleigh", "step_mass_neg", "step_part", "step_mass_top50sym", "step_mass_top50sv", "step_gain2"]),
        ("last position: own dynamics versus the moving context",
         ["p_self_frac", "p_ctx_frac", "p_self_ctx_cos", "p_cos_self", "p_cos_ctx", "p_self_lin_err"]),
    ]
    for title, cols in blocks:
        rows = []
        for t in sorted(c.t.unique()):
            g = c[c.t == t]
            rows.append([t] + [put(f"q21/t{t}/{col}", g[col]) for col in cols])
        show(f"{title} ({n} test prompts)", rows, ["t"] + cols)
    try:
        plt = plt_setup()
        ts = [t for t in (2, 8, 24) if t in set(c.t)]
        fig, axes = plt.subplots(2, len(ts), figsize=(3.2 * len(ts), 5.6))
        for j, t in enumerate(ts):
            ids = list(c[c.t == t].example_id)[:6]
            ax = axes[0, j]
            for eid in ids:
                ev = np.load(A[f"{eid}_t{t}"])["eig"]
                ax.plot(ev.real, ev.imag, ".", ms=1, alpha=0.3, color=C_LIN)
            th = np.linspace(0, 2 * np.pi, 200)
            ax.plot(np.cos(th), np.sin(th), color=C_PERSIST, lw=0.6)
            ax.set_title(f"eigenvalues, loop {t}")
            ax.set_aspect("equal")
            ax = axes[1, j]
            se = np.concatenate([np.load(A[f"{e}_t{t}"])["sym_eig"] for e in ids])
            w = np.concatenate([np.load(A[f"{e}_t{t}"])["step_w_sym"] for e in ids])
            bins = np.linspace(se.min(), se.max(), 60)
            ax.hist(se, bins=bins, weights=np.ones_like(se) / len(se), color=C_PERSIST, alpha=0.5, label="all modes")
            ax.hist(se, bins=bins, weights=w / w.sum(), color=C_QUAD, alpha=0.6, label="weighted by the step")
            ax.axvline(0, color="k", lw=0.5)
            ax.set_title(f"symmetric part, loop {t}")
            if j == 0:
                ax.legend(fontsize=6)
        fig.savefig(FU.parent / "fig_q21.png", dpi=150, bbox_inches="tight")
        print(f"figure: {FU.parent / 'fig_q21.png'}")
    except Exception as e:  # noqa: BLE001
        print("figure failed:", e)


# ---------------------------------------------------------------------------------------------------------------------
def _traj_feats(G, pre):
    d = np.sqrt(np.maximum(np.diag(G), 1e-300))
    cos = np.array([G[t, t - 1] / (d[t] * d[t - 1]) for t in range(1, len(d))])
    net = np.sqrt(max(G[1:, 1:].sum(), 1e-300))
    return {f"{pre}_cos_mean": cos[2:].mean(), f"{pre}_cos_late": cos[15:].mean(), f"{pre}_cos_early": cos[2:8].mean(),
            f"{pre}_logspeed_late": np.log(d[16:].mean() / d[1]), f"{pre}_straight": net / d[1:].sum(),
            f"{pre}_left16": np.sqrt(max(G[16:, 16:].sum(), 0)) / net, f"{pre}_left8": np.sqrt(max(G[8:, 8:].sum(), 0)) / net}


def _q25_features(bench):
    P = tab(f"q25_{bench}", "prompts").drop_duplicates("example_id")
    A = arrays(f"q25_{bench}")
    rows, tok = [], []
    for _, r in P.iterrows():
        z = np.load(A[r.example_id])
        f_ = dict(example_id=r.example_id, correct=float(bool(r.correct)), n_tokens=r.n_tokens, prompt_len=r.prompt_len,
                  finished=float(bool(r.finished)))
        cx = json.loads(r.complexity) if isinstance(r.complexity, str) else {}
        f_["n_ops"] = cx.get("n_ops") if cx.get("n_ops") is not None else cx.get("level", np.nan)
        if bench == "synth_arith":
            f_["n_ops"] = float(r.example_id.split("-L")[1].split("-")[0])
        f_.update(_traj_feats(z["G_full"].astype(float), "pf"))
        f_.update(_traj_feats(z["G_last"].astype(float), "pl"))
        lp, ent = z["tok_logp"], z["tok_entropy"]
        f_.update(conf_mean_logp=lp.mean(), conf_min_logp=lp.min(), conf_mean_ent=ent.mean(), conf_max_ent=ent.max())
        if "tok_speed" in z.files:
            sp, cs, hn, df, ix = z["tok_speed"].astype(float), z["tok_cos"].astype(float), z["tok_hnorm"].astype(float), \
                z["tok_dist_final"].astype(float), z["tok_index"]
            cosm = cs[:, 2:].mean(1)
            late = sp[:, 16:].mean(1) / hn
            rel = df / hn[:, None]
            settle = np.array([np.argmax(x < 0.1) if (x < 0.1).any() else T for x in rel]).astype(float)
            d16, d8 = rel[:, 16], rel[:, 8]
            straight = z["tok_net"].astype(float) / sp[:, 1:].sum(1)
            for nm, v in (("cos", cosm), ("latespeed", late), ("settle", settle), ("d16", d16), ("d8", d8), ("straight", straight)):
                f_[f"tk_{nm}_mean"], f_[f"tk_{nm}_max"], f_[f"tk_{nm}_min"] = v.mean(), v.max(), v.min()
            ok = ix < len(lp)
            for i in np.where(ok)[0]:
                tok.append(dict(example_id=r.example_id, logp=lp[ix[i]], ent=ent[ix[i]], isnum=z["tok_isnum"][ix[i]],
                                cos=cosm[i], latespeed=late[i], settle=settle[i], d16=d16[i], d8=d8[i]))
        rows.append(f_)
    return pd.DataFrame(rows), pd.DataFrame(tok)


def _auc_ci(y, x, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score

    y, x = np.asarray(y), np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    y, x = y[ok], x[ok]
    if len(y) < 4 or not 0 < y.sum() < len(y):
        return np.nan, np.nan, np.nan
    a = roc_auc_score(y, x)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], x[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def _partial_spearman(x, y, Z):
    """Spearman correlation of x and y after removing (in ranks) what the columns of Z explain."""
    from scipy.stats import rankdata

    R = lambda v: rankdata(v) - (len(v) + 1) / 2  # noqa: E731
    Zr = np.column_stack([np.ones(len(x))] + [R(z) for z in Z.T])
    res = lambda v: R(v) - Zr @ np.linalg.lstsq(Zr, R(v), rcond=None)[0]  # noqa: E731
    a, b = res(x), res(y)
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))


def _cv_scores(X, y, reps=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
            m.fit(X[tr], y[tr])
            out[te] += m.decision_function(X[te]) / reps
    return out


def q25():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    print("\n==================== Q25: do the turning angle and the speed say something about the problem?")
    for bench in ("gsm8k", "synth_arith"):
        if tab(f"q25_{bench}", "prompts").empty:
            continue
        F, K = _q25_features(bench)
        y = F.correct.values
        print(f"\n[{bench}] {len(F)} prompts, chain-of-thought accuracy {bm(y, 1, 100)} %, finished {100 * F.finished.mean():.0f}%, "
              f"mean tokens {F.n_tokens.mean():.0f}")
        show(f"[{bench}] overview", [[len(F), put(f"q25/{bench}/accuracy", y.astype(float)), f"{100 * F.finished.mean():.0f}",
                                      f"{F.n_tokens.mean():.0f}"]], ["prompts", "accuracy", "finished %", "mean tokens"])
        feats = [c for c in F.columns if c.split("_")[0] in ("pf", "pl", "tk", "conf")] + ["n_tokens", "prompt_len"]
        rows = []
        rng = np.random.default_rng(0)
        for c in feats:
            a = _auc_ci(y, F[c].values)
            ok = ~F.n_ops.isna() & ~F[c].isna()
            rho = spearmanr(F.n_ops[ok], F[c][ok]).statistic if ok.sum() > 10 else np.nan
            bs = []
            xo, xc = F.n_ops[ok].values, F[c][ok].values
            for _ in range(500):
                i = rng.integers(0, len(xo), len(xo))
                bs.append(spearmanr(xo[i], xc[i]).statistic)
            pc = "-"
            if c not in ("prompt_len", "n_tokens") and ok.sum() > 10:
                Zc = F.loc[ok, ["prompt_len"]].values.astype(float)
                pv = _partial_spearman(xc, xo, Zc)
                pb = []
                for _ in range(500):
                    i = rng.integers(0, len(xo), len(xo))
                    pb.append(_partial_spearman(xc[i], xo[i], Zc[i]))
                pc = f"{pv:.3f} [{np.nanpercentile(pb, 2.5):.3f}, {np.nanpercentile(pb, 97.5):.3f}]"
                RES[f"q25/{bench}/partial_ops/{c}"] = dict(mean=pv, lo=float(np.nanpercentile(pb, 2.5)), hi=float(np.nanpercentile(pb, 97.5)))
            rows.append([c, f"{a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]", f"{rho:.3f} [{np.nanpercentile(bs, 2.5):.3f}, {np.nanpercentile(bs, 97.5):.3f}]", pc])
            RES[f"q25/{bench}/auc/{c}"] = dict(mean=a[0], lo=a[1], hi=a[2])
            RES[f"q25/{bench}/spearman_ops/{c}"] = dict(mean=float(rho), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)))
        show(f"[{bench}] single features: AUROC for a correct answer, and Spearman correlation with the number of operations",
             rows, ["feature", "AUROC correct", "Spearman with operations", "same, given prompt length"])
        sets = {"length": ["n_tokens", "prompt_len"], "confidence": [c for c in feats if c.startswith("conf")],
                "geometry of the prompt pass": [c for c in feats if c.startswith(("pf", "pl"))],
                "geometry of the generated tokens": [c for c in feats if c.startswith("tk")]}
        sets["geometry (all)"] = sets["geometry of the prompt pass"] + sets["geometry of the generated tokens"]
        sets["length + confidence"] = sets["length"] + sets["confidence"]
        sets["length + confidence + geometry"] = sets["length + confidence"] + sets["geometry (all)"]
        sets["operations (oracle difficulty)"] = ["n_ops"]
        sc = {}
        for name, cols in sets.items():
            X = F[cols].astype(float)
            X = X.fillna(X.median()).values
            sc[name] = _cv_scores(X, y.astype(int))
        rows = []
        idx = np.random.default_rng(1).integers(0, len(y), (1000, len(y)))
        idx = [i for i in idx if 0 < y[i].sum() < len(i)]
        base = sc["length + confidence"]
        for name, s_ in sc.items():
            a = roc_auc_score(y, s_)
            bs = [roc_auc_score(y[i], s_[i]) for i in idx]
            db = [roc_auc_score(y[i], s_[i]) - roc_auc_score(y[i], base[i]) for i in idx]
            rows.append([name, len(sets[name]), f"{a:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]",
                         f"{a - roc_auc_score(y, base):+.3f} [{np.percentile(db, 2.5):+.3f}, {np.percentile(db, 97.5):+.3f}]"])
            RES[f"q25/{bench}/cv/{name}"] = dict(mean=float(a), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            RES[f"q25/{bench}/cvdiff/{name}"] = dict(mean=float(a - roc_auc_score(y, base)), lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)))
        show(f"[{bench}] predicting a correct answer, cross-validated logistic regression (5 folds, 5 repeats)", rows,
             ["feature set", "features", "AUROC", "difference to length + confidence"])
        if len(K):
            rows = []
            for g in ("cos", "latespeed", "settle", "d16", "d8"):
                for o in ("logp", "ent"):
                    v = [spearmanr(x[g], x[o]).statistic for _, x in K.groupby("example_id") if len(x) > 20 and x[g].std() > 0]
                    rows.append([g, o, put(f"q25/{bench}/token/{g}~{o}", v)])
                num = K.groupby(["example_id", "isnum"])[g].mean().unstack()
                if 1 in num.columns and 0 in num.columns:
                    rows.append([g, "numeric minus other tokens", put(f"q25/{bench}/token/{g}/num_diff", (num[1] - num[0]).dropna())])
            show(f"[{bench}] within a prompt, across generated tokens: Spearman correlation of geometry with the token's "
                 "log-probability and entropy (mean over prompts)", rows, ["geometry of the token", "against", "value"])
        if bench == "synth_arith":
            rows = [[int(l), len(g), f"{100 * g.correct.mean():.1f}", f"{g.pf_cos_mean.mean():.3f}", f"{g.pl_cos_mean.mean():.3f}",
                     f"{g.tk_settle_mean.mean():.2f}", f"{g.tk_cos_mean.mean():.3f}", f"{g.conf_mean_logp.mean():.3f}"]
                    for l, g in F.groupby("n_ops")]
            show("[synth_arith] by number of operations", rows, ["operations", "n", "accuracy %", "prompt cos (full)",
                                                               "prompt cos (last)", "token settle loop", "token cos", "mean logp"])


# ---------------------------------------------------------------------------------------------------------------------
def q22():
    print("\n==================== Q22: a learned predictor that sees the prompt")
    runs = sorted(glob.glob(str(FU / "q22_*" / "run" / "summary.json")))
    if not runs:
        return
    try:
        cal = grams("calib")
    except Exception:  # noqa: BLE001
        cal = None
    rows = []
    for sp in runs:
        d = Path(sp).parent
        sm = json.load(open(sp))
        te = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(d / "test-part*.parquet")))])
        hist = json.load(open(d / "history.json"))
        target = sm["target"]
        for scope in ("full", "last"):
            g = te.assign(ep=np.sqrt(te[f"ep_{scope}"]), e0=np.sqrt(te[f"e0_{scope}"]))
            per = g.groupby("example_id").agg(p=("ep", "median"), b=("e0", "median"))
            rp = (per.p / per.b)
            ref = {}
            if scope == "full":
                ch, hh, h8 = [], [], []
                for eid in per.index:
                    G = np.load(d / "arrays" / f"{eid}.npz")["G_full"].astype(float)
                    ts = sorted(g[g.example_id == eid].t.unique())
                    kk = (lambda t: T - t) if target == "final" else (lambda t: int(target[1:]))
                    b0 = [np.sqrt(G[t:t + kk(t), t:t + kk(t)].sum()) for t in ts]
                    hh.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, kk(t), 3), fh.hindsight_b(G, t, kk(t), 3)), 0)) for t in ts], b0))
                    h8.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, kk(t), min(8, t)), fh.hindsight_b(G, t, kk(t), min(8, t))), 0)) for t in ts], b0))
                    if cal is not None and target != "final":
                        W3 = q22.__dict__.setdefault(f"w{target}", fit_pool(cal, int(target[1:]), 3, 3, T - int(target[1:])))
                        ch.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, kk(t), 3), W3), 0)) for t in ts], b0))
                ref = dict(cal=bm(ch) if ch else "-", h3=bm(hh), h8=bm(h8), d3=bm(rp.values - np.array(hh)), d8=bm(rp.values - np.array(h8)))
                put(f"q22/{sm['tag']}/rho_full", rp)
                put(f"q22/{sm['tag']}/hind3", hh)
                put(f"q22/{sm['tag']}/hind8", h8)
                put(f"q22/{sm['tag']}/minus_hind3", rp.values - np.array(hh))
                put(f"q22/{sm['tag']}/minus_hind8", rp.values - np.array(h8))
            rows.append([sm["tag"], scope, f"{sm['params'] / 1e6:.1f}M", sm["steps"], f"{hist['history'][-1]['val_rho']:.3f}", bm(rp),
                         ref.get("cal", ""), ref.get("h3", ""), ref.get("h8", ""), ref.get("d3", ""), ref.get("d8", "")])
    bands = [(3, 8), (9, 16), (17, 24), (25, T - 1)]
    brows = []
    for sp in runs:  # the same ratio by anchor band (late anchors in bf16 are dominated by rounding noise)
        d = Path(sp).parent
        sm = json.load(open(sp))
        if sm["target"] == "final":
            continue
        k = int(sm["target"][1:])
        te = pd.concat([pd.read_parquet(q) for q in sorted(glob.glob(str(d / "test-part*.parquet")))])
        Gs = {eid: np.load(d / "arrays" / f"{eid}.npz")["G_full"].astype(float) for eid in te.example_id.unique()}
        for scope in ("full", "last"):
            row = [sm["tag"], scope]
            for lo, hi in bands:
                g = te[(te.t >= lo) & (te.t <= hi)]
                g = g.assign(ep=np.sqrt(g[f"ep_{scope}"]), e0=np.sqrt(g[f"e0_{scope}"]))
                per = g.groupby("example_id").agg(p=("ep", "median"), b=("e0", "median"))
                row.append(bm((per.p / per.b).values))
                put(f"q22/{sm['tag']}/rho_{scope}/band{lo}_{hi}", (per.p / per.b).values)
            brows.append(row)
        if sm["tag"] == [json.load(open(x))["tag"] for x in runs if json.load(open(x))["target"] != "final"][0]:
            row = [f"hindsight bound (3), k={k}", "full"]
            for lo, hi in bands:
                hh = []
                for eid, G in Gs.items():
                    ts = [t for t in sorted(te[te.example_id == eid].t.unique()) if lo <= t <= hi]
                    if ts:
                        hh.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, k, 3), fh.hindsight_b(G, t, k, 3)), 0)) for t in ts],
                                               [np.sqrt(G[t:t + k, t:t + k].sum()) for t in ts]))
                row.append(bm(hh))
            brows.append(row)
    show(f"error ratio to persistence on GSM8K test prompts (anchors t >= 3)", rows,
         ["run", "scope", "parameters", "steps", "val rho", "rho learned", "rho calibrated (3 states)", "hindsight bound (3)",
          "hindsight bound (8)", "learned minus bound (3)", "learned minus bound (8)"])
    show("the same ratio by anchor band", brows, ["run", "scope"] + [f"t = {lo}..{hi}" for lo, hi in bands])


# ---------------------------------------------------------------------------------------------------------------------
def q23():
    print("\n==================== Q23: training the model so that it can be fast-forwarded")
    for hp in sorted(glob.glob(str(FU / "q23_*" / "history.json"))):
        h = json.load(open(hp))["history"]
        tag = Path(hp).parent.name
        keys = [k for k in h[0] if "@" in k]
        rows = [[e["step"], f"{e['minutes']:.0f}"] + [f"{e[k]['dist']:.3f} / {e[k]['kl']:.3f} / {e[k]['top1']:.2f}" for k in keys]
                + [f"{e['student_mean_cos']:.3f}"] for e in h]
        show(f"{tag}: validation prompts during training (distance to teacher final state / KL to teacher output / same top-1)",
             rows, ["step", "min"] + keys + ["student mean cos"])
    for d in sorted(glob.glob(str(FU / "q23eval_*"))):
        parts = sorted(glob.glob(str(Path(d) / "*" / "runs-part*.parquet")))
        if not parts:
            continue
        r = pd.concat([pd.read_parquet(p) for p in parts])
        r = r.drop_duplicates(["example_id", "config"])
        ref = r[r.config == f"teacher@{T}"].set_index("example_id")
        rows = []
        for c in r.config.unique():
            g = r[r.config == c].set_index("example_id").reindex(ref.index)
            row = [c, bm(g.loops / ref.loops, 2), bm(g.agree_ref, 1, 100), bm(g.correct.astype(float), 1, 100),
                   bm(g.correct.astype(float) - ref.correct.astype(float), 1, 100)]
            who, rest = c.split("@")
            twin = ("teacher@" if who == "student" else "student@") + rest
            if who == "student" and twin in set(r.config):
                tw = r[r.config == twin].set_index("example_id").reindex(ref.index)
                row += [bm(g.agree_ref - tw.agree_ref, 1, 100), bm(g.correct.astype(float) - tw.correct.astype(float), 1, 100)]
                put(f"q23/{Path(d).name}/{c}/dagree_vs_teacher", g.agree_ref - tw.agree_ref)
                put(f"q23/{Path(d).name}/{c}/dacc_vs_teacher", g.correct.astype(float) - tw.correct.astype(float))
            else:
                row += ["", ""]
            put(f"q23/{Path(d).name}/{c}/agree", g.agree_ref)
            put(f"q23/{Path(d).name}/{c}/acc", g.correct.astype(float))
            rows.append(row)
        show(f"{Path(d).name}: {ref.shape[0]} test prompts", rows,
             ["config", "loops / full", "agree with original full %", "accuracy %", "acc diff to original full (pp)",
              "agreement: student minus original, same budget (pp)", "accuracy: student minus original, same budget (pp)"])
        arrs = glob.glob(str(Path(d) / "*" / "arrays" / "*.npz"))
        if arrs:
            st_ = {k: [] for k in ("a_s", "a_t", "l_s", "l_t", "d8s", "d8t", "d16s", "d16t")}
            for p in arrs:
                z = np.load(p)
                for G, a_, l_ in ((z["G_student"].astype(float), "a_s", "l_s"), (z["G_teacher"].astype(float), "a_t", "l_t")):
                    cos, _ = geom_stats(G)
                    st_[a_].append(np.degrees(np.arccos(np.clip(np.median(cos), -1, 1))))
                    ts = range(3, T)
                    st_[l_].append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, 2), [1.0]), 0)) for t in ts], [np.sqrt(G[t, t]) for t in ts]))
                q1, q2 = T // 4, T // 2
                st_["d8s"].append(z["dist_student"][q1]); st_["d8t"].append(z["dist_teacher"][q1])
                st_["d16s"].append(z["dist_student"][q2]); st_["d16t"].append(z["dist_teacher"][q2])
            show(f"{Path(d).name}: trajectory of the fine-tuned model on the prompt pass", [
                ["turning angle (deg)", bm(st_["a_s"], 1), bm(st_["a_t"], 1)], ["rho linear, k=1", bm(st_["l_s"]), bm(st_["l_t"])],
                [f"distance to original final state after {T // 4} loops", bm(st_["d8s"]), bm(st_["d8t"])],
                [f"distance to original final state after {T // 2} loops", bm(st_["d16s"]), bm(st_["d16t"])]],
                ["quantity", "fine-tuned", "original"])



def geom():
    """Step size and turning by loop, and predictability by anchor band (to compare bf16 with the fp32 control)."""
    print(f"\n==================== trajectory by loop ({PREC or 'bf16'})")
    P, A = cap()
    for scope in ("full", "last"):
        cal, te = grams("calib", f"G_{scope}"), grams("test", f"G_{scope}")
        hn = {e: np.load(A[e])[f"hnorm2_{scope}"].astype(float) for e in te}
        loops = [t for t in (1, 2, 4, 8, 12, 16, 20, 24, 26, 28, 30, 31) if t < T]
        rows = []
        for t in loops:
            sz = [np.sqrt(G[t, t] / hn[e][-1]) for e, G in te.items()]
            ratio = [np.sqrt(G[t, t] / G[t - 1, t - 1]) for G in te.values()]
            cos = [G[t, t - 1] / np.sqrt(G[t, t] * G[t - 1, t - 1]) for G in te.values()]
            rows.append([t, put(f"geom/{scope}/step_rel/t{t}", sz), put(f"geom/{scope}/speed_ratio/t{t}", ratio),
                         put(f"geom/{scope}/cos/t{t}", cos)])
        show(f"scope {scope}: step t (from h_t to h_t+1), {len(te)} test prompts", rows,
             ["loop t", "step size / final norm", "size ratio to previous step", "cosine with previous step"])
        rows = []
        for lo, hi in ((3, 8), (9, 16), (17, 24), (25, T - 1)):
            row = [f"{lo}..{hi}"]
            for m in (2, 3, 5):
                b = fit_pool(cal, 1, m, lo, hi)
                c_, h_, l_ = [], [], []
                for G in te.values():
                    ts = range(max(lo, m), hi + 1)
                    base = [np.sqrt(G[t, t]) for t in ts]
                    c_.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, m), b), 0)) for t in ts], base))
                    h_.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, m), fh.hindsight_b(G, t, 1, m)), 0)) for t in ts], base))
                    if m == 2:
                        l_.append(median_ratio([np.sqrt(max(fh.err2(*fh.nrm_eq(G, t, 1, 2), [1.0]), 0)) for t in ts], base))
                if m == 2:
                    row.append(put(f"geom/{scope}/rho_lin/{lo}_{hi}", l_))
                row += [put(f"geom/{scope}/rho_cal{m}/{lo}_{hi}", c_), put(f"geom/{scope}/rho_hind{m}/{lo}_{hi}", h_)]
            rows.append(row)
        show(f"scope {scope}: error ratio to persistence at horizon 1, by anchor band (weights fitted per band on calibration prompts)", rows,
             ["anchors", "linear", "calibrated m=2", "hindsight m=2", "calibrated m=3", "hindsight m=3", "calibrated m=5", "hindsight m=5"])


def noise():
    print("\n==================== rounding-noise floor: how far does a changed state move the final state?")
    for prec in ("bf16", "fp32"):
        r = tab(f"noise_{prec}", "runs")
        if r.empty:
            continue
        r = r.drop_duplicates(["example_id", "t", "condition"])
        pr = tab(f"noise_{prec}", "prompts").drop_duplicates("example_id")
        S = np.array([json.loads(x) for x in pr.step_rel])
        SL = np.array([json.loads(x) for x in pr.step_rel_last])
        RES[f"noise/{prec}/step_curve"] = dict(med=np.median(S, 0).tolist(), q1=np.percentile(S, 25, 0).tolist(), q3=np.percentile(S, 75, 0).tolist(),
                                               med_last=np.median(SL, 0).tolist(), n=int(len(pr)))
        loops = [t for t in (8, 12, 16, 20, 24, 26, 28, 30, 31) if t < T]
        show(f"{prec}: step size / final norm by loop, {len(pr)} prompts (median)",
             [["all positions"] + [f"{np.median(S[:, t]):.4f}" for t in loops], ["last position"] + [f"{np.median(SL[:, t]):.4f}" for t in loops]],
             ["scope"] + [f"t={t}" for t in loops])
        order = ["exact", "one_coordinate", "random_0.001", "random_0.01", "random_0.1", "random_1", "persistence"]
        for t in sorted(r.t.unique()):
            rows = []
            for c in order:
                x = r[(r.t == t) & (r.condition == c)]
                if x.empty:
                    continue
                k = f"noise/{prec}/t{t}/{c}"
                rows.append([c, f"{x.inj_err_rel.median():.2e}", put(k + "/final", x.final_dist_rel), put(k + "/final_last", x.final_dist_last),
                             f"{x.kl_first.mean():.2e}", bm(x.answer_flip, 1, 100), bm(x.text_changed, 1, 100)])
                RES[k + "/flip"] = dict(zip(("mean", "lo", "hi"), boot_mean(x.answer_flip.values.astype(float))))
                put(k + "/kl", x.kl_first)
                put(k + "/text", x.text_changed.astype(float))
                RES[k + "/inj_med"] = float(x.inj_err_rel.median())
            show(f"{prec}: state replaced after loop {t + 1}, {r.example_id.nunique()} prompts", rows,
                 ["state written", "error written / final norm", "final state distance (all positions)", "final state distance (last position)",
                  "KL first token", "answers changed %", "text changed %"])
        x = r[r.condition == "random_0.001"]
        if len(x):
            rows = []
            for t in sorted(x.t.unique()):
                C = np.array([json.loads(v) for v in x[x.t == t].dist_curve])
                rows.append([t] + [f"{np.median(C[:, j]):.2e}" for j in range(t + 1, T + 1, max(1, (T - t) // 8))])
                RES[f"noise/{prec}/decay/t{t}"] = dict(med=np.median(C, 0).tolist(), q1=np.percentile(C, 25, 0).tolist(), q3=np.percentile(C, 75, 0).tolist())
            print(f"\n### {prec}: distance to the reference trajectory after writing a random error of 0.001 step sizes (median; columns = later loops)")
            for row in rows:
                print("  anchor", row[0], ":", "  ".join(row[1:]))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["q16", "q17", "q20", "q15", "q21", "q25", "q22", "q23"]
    for name in todo:
        fn = globals().get(name)
        if fn is None:
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"[{name}] failed: {e}")
            traceback.print_exc()
    out = FU.parent / "results.json"
    prev = json.load(open(out)) if out.exists() else {}
    prev.update({(f"{PREC}/{k}" if PREC else k): v for k, v in RES.items()})
    json.dump(prev, open(out, "w"), indent=1)
    tout = FU.parent / "tables.json"
    tprev = json.load(open(tout)) if tout.exists() else {}
    tprev.update(TABS)
    json.dump(tprev, open(tout, "w"), indent=1)
