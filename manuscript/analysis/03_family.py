"""The extrapolation family: every sum-to-one weighting of the last three states, h_t + beta v_t + gamma a_t.
Its error at any (beta, gamma) is recovered exactly from the stored per-anchor quantities, so the whole family can be
evaluated without touching the models. Also: the hindsight ceiling as a function of the number of past states."""
import glob
import hashlib
import importlib

import numpy as np
import pandas as pd

from common import *

pred = importlib.import_module("02_prediction") if False else None  # (kept independent: no side effects)
N = Numbers("family")
plt = plt_setup()


def gram(g):
    """Inner products of the future displacement d = h_{t+k} - h_t with v_t and a_t, from stored norms."""
    k = g.k.values.astype(float)
    C1 = k * (k + 1) / 2
    s, an = g.speed.values, g.accel_norm.values
    vA = g.accel_parallel.values * s
    E0, E1, E2 = g.E0.values, g.E1.values, g.E2.values
    dV = (E0**2 + k**2 * s**2 - E1**2) / (2 * k)
    dA = (E0**2 + k**2 * s**2 + C1**2 * an**2 - 2 * k * dV + 2 * k * C1 * vA - E2**2) / (2 * C1)
    return dict(k=k, C1=C1, s=s, an=an, vA=vA, dV=dV, dA=dA, E0=E0)


def err(G, b, c):
    return np.sqrt(np.maximum(G["E0"]**2 + b**2 * G["s"]**2 + c**2 * G["an"]**2 - 2 * b * G["dV"] - 2 * c * G["dA"]
                              + 2 * b * c * G["vA"], 0))


def fit(G, two=True):
    w = 1 / G["s"]**2  # each anchor weighted by its own squared recent step, so early large steps do not dominate
    if not two:
        return float(np.sum(w * G["dV"]) / np.sum(w * G["s"]**2)), 0.0
    M = np.array([[np.sum(w * G["s"]**2), np.sum(w * G["vA"])], [np.sum(w * G["vA"]), np.sum(w * G["an"]**2)]])
    b, c = np.linalg.solve(M, np.array([np.sum(w * G["dV"]), np.sum(w * G["dA"])]))
    return float(b), float(c)


def per_prompt_ratio(te, e):
    per = te.assign(e=e).groupby("example_id").agg(b=("e", "median"), p=("E0", "median"))
    return (per.b / per.p).values


def split_cells(u):
    p = primary(u)
    cal = p[p.split == "calib"]
    floor = float(cal.speed.quantile(0.05))
    return cal, p[(p.split == "test") & (p.speed > floor)]


# identity check: the reconstruction reproduces the stored damped-quadratic error to machine precision
for u in UNITS:
    p = primary(u)
    G = gram(p)
    rel = np.abs(err(G, G["k"], 0.5 * G["C1"]) - p.Ed50.values) / p.Ed50.values
    assert rel.max() < 1e-6, (u, rel.max())

rows, land = [], {}
for u in UNITS:
    cal, te = split_cells(u)
    first = True
    for k in [k for k in sorted(te.k.unique()) if k <= 4]:
        c_, t_ = cal[cal.k == k], te[te.k == k]
        Gc, Gt = gram(c_), gram(t_)
        b2, c2 = fit(Gc)
        b1, _ = fit(Gc, two=False)
        e_cal, e_cal1 = err(Gt, b2, c2), err(Gt, b1, 0.0)
        det = Gt["s"]**2 * Gt["an"]**2 - Gt["vA"]**2
        proj = (Gt["dV"]**2 * Gt["an"]**2 - 2 * Gt["dV"] * Gt["dA"] * Gt["vA"] + Gt["dA"]**2 * Gt["s"]**2) / det
        e_hind = np.sqrt(np.maximum(Gt["E0"]**2 - proj, 0))
        e_avg = err(Gt, -1.0, 1 / 3)  # plain average of the last three states
        r_cal, r_cal1, r_hind, r_avg = (boot_mean(per_prompt_ratio(t_, e)) for e in (e_cal, e_cal1, e_hind, e_avg))
        win = rate_ci(t_.assign(w=(e_cal < t_.E0.values).astype(float)), "w")
        w0, w1, w2 = 1 + b2 + c2, -b2 - 2 * c2, c2
        rows.append([NAME[u] if first else "", int(k), t_.example_id.nunique(), f"({f(w0)}, {f(w1)}, {f(w2)})", f(b1),
                     ci(r_cal1), ci(r_cal), ci(r_avg), ci(r_hind), ci(win, 1, 100)])
        first = False
        kk = W[int(k)]
        N.add(f"Cal{SHORT[u]}K{kk}", ci(r_cal))
        N.add(f"CalOne{SHORT[u]}K{kk}", ci(r_cal1))
        N.add(f"Hind{SHORT[u]}K{kk}", ci(r_hind))
        N.add(f"Avg{SHORT[u]}K{kk}", ci(r_avg))
        N.add(f"CalWin{SHORT[u]}K{kk}", ci(win, 1, 100))
        N.add(f"CalWeights{SHORT[u]}K{kk}", f"({f(w0)}, {f(w1)}, {f(w2)})")
        N.add(f"CalBeta{SHORT[u]}K{kk}", f(b1))
        N.add(f"CalRed{SHORT[u]}K{kk}", ci(tuple(100 * (1 - x) for x in (r_cal[0], r_cal[2], r_cal[1])), 1))
        N.add(f"HindRed{SHORT[u]}K{kk}", ci(tuple(100 * (1 - x) for x in (r_hind[0], r_hind[2], r_hind[1])), 1))
        if k == 1:
            land[u] = (Gt, t_, (b2, c2))
    rows.append("\\addlinespace")
write_table("family", tabular(
    "lrrcrrrrrr",
    ["Model", "$k$", "Prompts", "Calibrated $(w_0, w_1, w_2)$", "$\\beta^\\star$", "$\\rho$ damped linear",
     "$\\rho$ calibrated", "$\\rho$ average", "$\\rho$ hindsight", "Calibrated wins (\\%)"], rows[:-1]))

# ------------------------------------------------------------------ landscape over (beta, gamma), k = 1
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f6b3a8", "#ec4647", "#8f1d1e"])
B, C = np.meshgrid(np.linspace(-1.5, 1.5, 61), np.linspace(-0.6, 1.2, 37))
fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.95), sharey=True)
norm = TwoSlopeNorm(vmin=np.log(0.75), vcenter=0.0, vmax=np.log(4.0))
for ax, u in zip(axes, UNITS):
    Gt, t_, (b2, c2) = land[u]
    Z = np.zeros_like(B)
    for i in range(B.shape[0]):
        for j in range(B.shape[1]):
            Z[i, j] = np.mean(per_prompt_ratio(t_, err(Gt, B[i, j], C[i, j])))
    im = ax.pcolormesh(B, C, np.log(Z), cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
    ax.contour(B, C, Z, levels=[1.0], colors=[INK], linewidths=0.8)
    if Z.min() < 0.85:
        ax.contour(B, C, Z, levels=[0.85], colors=[INK], linewidths=0.7, linestyles="--")
    for (x, y, m, lab) in ((0, 0, "o", "persistence"), (1, 0, "s", "linear"), (1, 1, "D", "quadratic"),
                           (-1, 1 / 3, "^", "average of three")):
        ax.plot(x, y, m, ms=4.5, mfc="white", mec=INK, mew=0.9, label=lab)
    ax.plot(b2, c2, "*", ms=8, mfc=C_CALIB, mec=INK, mew=0.6, label="calibrated")
    ax.set_title(NAME[u])
    ax.grid(False)
axes[0].set_ylabel(r"acceleration weight $\gamma$")
hl, ll = axes[0].get_legend_handles_labels()
fig.text(0.45, -0.02, r"velocity weight $\beta$", ha="center", va="top", fontsize=8)
fig.legend(hl, ll, loc="upper center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.45, -0.1), handletextpad=0.2, columnspacing=1.4)
cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.012, ticks=np.log([0.75, 0.85, 1, 1.5, 2, 3, 4]))
cb.ax.set_yticklabels(["0.75", "0.85", "1", "1.5", "2", "3", "4"])
cb.set_label(r"error ratio $\rho$", fontsize=7)
cb.outline.set_visible(False)
save(fig, "fig_landscape")

# ------------------------------------------------------------------ would more history help?  (saved last-position states)
def fold(fp):
    return int(hashlib.sha256(fp.split("/")[-1].encode()).hexdigest(), 16) % 2


def memory_curve(u, pat, mmax, ks=(1,)):
    files = sorted(glob.glob(str(RAW / "main" / u / "states" / pat)))
    Hs = [np.load(fp).astype(np.float64) for fp in files]
    folds = np.array([fold(fp) for fp in files])
    out = []
    for k in ks:
        for m in range(1, mmax + 1):
            # collect per-anchor design: V (m-1 past velocities), d
            items = []
            for H in Hs:
                T = H.shape[0] - 1
                rec = []
                for t in range(mmax, T - k + 1):
                    V = np.stack([H[t - i] - H[t - i - 1] for i in range(m - 1)], 1) if m > 1 else np.zeros((H.shape[1], 0))
                    d = H[t + k] - H[t]
                    s2 = float(np.sum((H[t] - H[t - 1])**2))
                    rec.append((V, d, s2))
                items.append(rec)
            hind, cal = [], []
            coef = {}
            for fo in (0, 1):  # weights fitted on the other fold
                A, bvec = np.zeros((m - 1, m - 1)), np.zeros(m - 1)
                for rec, f_ in zip(items, folds):
                    if f_ == fo:
                        continue
                    for V, d, s2 in rec:
                        A += V.T @ V / s2
                        bvec += V.T @ d / s2
                coef[fo] = np.linalg.solve(A, bvec) if m > 1 else np.zeros(0)
            for rec, f_ in zip(items, folds):
                e0 = np.array([np.linalg.norm(d) for _, d, _ in rec])
                eh = np.array([np.linalg.norm(d - V @ np.linalg.lstsq(V, d, rcond=None)[0]) if m > 1 else np.linalg.norm(d)
                               for V, d, _ in rec])
                ec = np.array([np.linalg.norm(d - V @ coef[f_]) for V, d, _ in rec])
                hind.append(np.median(eh) / np.median(e0))
                cal.append(np.median(ec) / np.median(e0))
            out.append(dict(k=k, m=m, hind=boot_mean(hind), cal=boot_mean(cal), n=len(files)))
    return pd.DataFrame(out)


mem = {"huginn": memory_curve("huginn", "gsm8k_T32_*", 8, ks=(1, 2)),
       "ouro": memory_curve("ouro", "gsm8k_T8_*", 5), "dory": memory_curve("dory", "gsm8k_T8_*", 5),
       "codi_prosqa": memory_curve("codi_prosqa", "prosqa_T12_*", 8),
       "codi_prontoqa": memory_curve("codi_prontoqa", "prontoqa_T12_*", 8)}
fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.85), sharey=True)
for ax, u in zip(axes, UNITS):
    d = mem[u][mem[u].k == 1]
    for col, c, lab, ls, mkr in (("hind", C_EXTRA, "hindsight weights", "--", "s"), ("cal", C_CALIB, "calibrated weights", "-", "o")):
        y = np.array(d[col].tolist())
        ax.fill_between(d.m, y[:, 1], y[:, 2], color=c, alpha=0.18, lw=0)
        ax.plot(d.m, y[:, 0], color=c, ls=ls, marker=mkr, ms=3, lw=1.2, label=lab)
    ax.axhline(1, color=C_PERSIST, lw=1.2)
    ax.axhline(0.85, color=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.set_title(NAME[u] + ("" if u == "huginn" else r"$^\ddagger$"))
    ax.set_xlabel("past states used $m$")
    ax.set_xticks(range(1, int(d.m.max()) + 1))
    ax.set_ylim(0.55, 1.08)
axes[0].set_ylabel(r"error ratio $\rho$ at $k=1$")
axes[0].legend(loc="lower left", fontsize=5.8, borderaxespad=0.2)
fig.tight_layout(w_pad=0.4)
save(fig, "fig_memory")
rows = []
for u in UNITS:
    for k in sorted(mem[u].k.unique()):
        d = mem[u][mem[u].k == k]
        for i, r in enumerate(d.itertuples()):
            rows.append([NAME[u] if (i == 0 and k == d.k.min() and k == mem[u].k.min()) else "", int(k) if i == 0 else "",
                         r.n if i == 0 else "", r.m, ci(r.cal), ci(r.hind)])
    rows.append("\\addlinespace")
write_table("memory", tabular("lrrrrr", ["Model", "$k$", "Prompts", "$m$", "$\\rho$ calibrated", "$\\rho$ hindsight"], rows[:-1]))
d = mem["huginn"]
for k in (1, 2):
    dd = d[d.k == k]
    best = dd.loc[[x[0] for x in dd.cal].index(min(x[0] for x in dd.cal)) + dd.index[0]]
    N.add(f"MemHugBestMK{W[k]}", int(best.m))
    N.add(f"MemHugBestCalK{W[k]}", ci(best.cal))
    N.add(f"MemHugHindEightK{W[k]}", ci(dd[dd.m == 8].hind.iloc[0]))
    N.add(f"MemHugCalThreeK{W[k]}", ci(dd[dd.m == 3].cal.iloc[0]))
for u in ("codi_prosqa", "codi_prontoqa"):
    dd = mem[u]
    N.add(f"Mem{SHORT[u]}CalEight", ci(dd[dd.m == 8].cal.iloc[0]))
    N.add(f"Mem{SHORT[u]}HindEight", ci(dd[dd.m == 8].hind.iloc[0]))
N.add("MemTheoryEight", f(np.sqrt((1 + 1 / 8) / 2)))
N.add("MemTheoryThree", f(np.sqrt((1 + 1 / 3) / 2)))
N.write()
