"""E1: does polynomial extrapolation beat persistence?  Tables, the turning-angle criterion, geometry over depth,
and the numerical-resolution audit."""
import glob
import json

import numpy as np
import pandas as pd

from common import *

N = Numbers("prediction")
plt = plt_setup()


def eval_anchors(unit, a=None, **kw):
    """Held-out evaluation anchors: test split, non-boundary, speed above the calibration 5th percentile
    (the harness' near-stationary floor). Returns (test anchors, floor)."""
    p = primary(unit, a, **kw)
    cal = p[p.split == "calib"]
    floor = float(cal.speed.quantile(0.05)) if len(cal) else 0.0
    return p[(p.split == "test") & (p.speed > floor)], floor


def ratio_per_prompt(g, col):
    per = g.groupby("example_id").agg(b=(col, "median"), p=("E0", "median"))
    return (per.b / per.p).values


# ------------------------------------------------------------------ main table + harness cross-check
summ = json.load(open(RAW / "main" / "summary.json")) if (RAW / "main" / "summary.json").exists() else {}
rows, curve = [], {}
for u in UNITS:
    te, floor = eval_anchors(u)
    first = True
    for k in sorted(te.k.unique()):
        g = te[te.k == k]
        r1, r2 = boot_mean(ratio_per_prompt(g, "E1")), boot_mean(ratio_per_prompt(g, "E2"))
        w1 = rate_ci(g.assign(w=(g.E1 < g.E0).astype(float)), "w")
        w2 = rate_ci(g.assign(w=(g.E2 < g.E0).astype(float)), "w")
        w21 = rate_ci(g.assign(w=(g.E2 < g.E1).astype(float)), "w")
        curve.setdefault(u, []).append((int(k), r1, r2))
        rows.append([NAME[u] if first else "", int(k), g.example_id.nunique(), len(g), ci(r1), ci(r2),
                     ci(w1, 1, 100), ci(w2, 1, 100), ci(w21, 1, 100)])
        first = False
        if k in W:
            N.add(f"Rho{SHORT[u]}LinK{W[int(k)]}", ci(r1))
            N.add(f"Rho{SHORT[u]}QuadK{W[int(k)]}", ci(r2))
            N.add(f"Win{SHORT[u]}LinK{W[int(k)]}", ci(w1, 1, 100))
        # cross-check against the harness' own G1 statistic (1 - ratio), where it was computed
        g1 = (summ.get(u, {}).get("G1", {}) or {}).get("by_k", {}).get(str(int(k)))
        if g1 and g1["predictor"] == "E1":
            assert abs((1 - r1[0]) - g1["mean_per_prompt_reduction"]) < 1e-9, (u, k, r1[0], g1)
    rows.append("\\addlinespace")
    N.add(f"Nprompts{SHORT[u]}", te.example_id.nunique())
write_table("e1_main", tabular("lrrrrrrrr", ["Model", "$k$", "Prompts", "Anchors", "$\\rho_{\\mathrm{lin}}$",
                                              "$\\rho_{\\mathrm{quad}}$", "Lin. wins (\\%)", "Quad. wins (\\%)",
                                              "Quad.\\ $<$ lin.\\ (\\%)"], rows[:-1]))

# ------------------------------------------------------------------ figure: error ratio vs horizon
from matplotlib.lines import Line2D

fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.35), sharey=True)
mk = {"huginn": "o", "ouro": "s", "dory": "D", "codi_prosqa": "^", "codi_prontoqa": "v"}
for j, (ax, col, title) in enumerate(zip(axes, (C_LIN, C_QUAD), ("Linear extrapolation", "Quadratic extrapolation"))):
    for u in UNITS:
        c = curve[u]
        ks = [x[0] for x in c]
        y = np.array([x[1 + j] for x in c])
        ax.plot(ks, y[:, 0], color=col, marker=mk[u], ms=4, lw=1.2, mfc="white" if u.startswith("codi") else col, mew=0.9)
    ax.axhline(1.0, color=C_PERSIST, lw=1.2)
    ax.text(8.0, 1.06, "persistence", color=INK, va="bottom", ha="right", fontsize=6.5)
    ax.axhline(0.85, color=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.text(8.0, 0.83, "target: 15% below persistence", color=INK, va="top", ha="right", fontsize=6)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 30])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "30"])
    ax.set_ylim(0.6, 40)
    ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.set_xlabel("horizon $k$ (skipped transitions)")
    ax.set_title(title)
axes[0].set_ylabel(r"error ratio to persistence $\rho$")
h2 = [Line2D([], [], color=INK2, marker=mk[u], lw=0, ms=4, mfc="white" if u.startswith("codi") else INK2, label=NAME[u])
      for u in UNITS]
axes[0].legend(handles=h2, loc="upper left", fontsize=6, handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout(w_pad=0.6)
save(fig, "fig_ratio_vs_horizon")

# ------------------------------------------------------------------ turning criterion (k = 1)
geo_rows = []
fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.85), sharey=True)
rr = np.linspace(0.5, 2.2, 300)
for ax, u in zip(axes, UNITS):
    te, _ = eval_anchors(u)
    g = te[te.k == 1].copy()
    g["r"] = g.E0 / g.speed
    g["cos"] = ((g.E0**2 + g.speed**2 - g.E1**2) / (2 * g.speed * g.E0)).clip(-1, 1)
    g["theta"] = np.degrees(np.arccos(g["cos"]))
    g["win"] = (g["cos"] > 1 / (2 * g.r)).astype(float)
    assert ((g.win == 1) == (g.E1 < g.E0)).mean() > 0.999  # the criterion is an identity
    ax.fill_between(rr, 0, np.degrees(np.arccos(np.clip(1 / (2 * rr), -1, 1))), color=C_CALIB, alpha=0.16, lw=0)
    ax.plot(rr, np.degrees(np.arccos(np.clip(1 / (2 * rr), -1, 1))), color=C_CALIB, lw=1.2)
    ax.scatter(g.r, g.theta, s=2.2, color=C_LIN, alpha=0.25 if len(g) > 600 else 0.5, lw=0, rasterized=True)
    ax.axhline(60, color=INK2, lw=0.5, ls=(0, (1, 2)))
    ax.set_xlim(0.2, 1.8)
    ax.set_ylim(0, 150)
    ax.set_title(NAME[u])
    ax.set_xlabel(r"speed ratio $r$")
    per = g.groupby("example_id").agg(theta=("theta", "median"), r=("r", "median"))
    relstep = (g.speed / g.state_norm).groupby(g.example_id).median()
    th, rm, wn, rs = boot_mean(per.theta), boot_mean(per.r), rate_ci(g, "win"), boot_mean(relstep.values)
    HID = {"huginn": 5280, "ouro": 2048, "dory": 2560, "codi_prosqa": 768, "codi_prontoqa": 768}
    npos = g.hidden_dim / HID[u]
    geo_rows.append([NAME[u], HID[u], "1" if u.startswith("codi") else f"{int(npos.median())} ({int(npos.min())} to {int(npos.max())})",
                     per.shape[0], len(g), ci(th, 1), ci(rm), ci(rs, 2, 100), ci(wn, 1, 100)])
    proj = (g.r * g["cos"]).groupby(g.example_id).median()  # fraction of v_t that reappears in v_{t+1}
    N.add(f"Proj{SHORT[u]}", ci(boot_mean(proj.values)))
    N.add(f"Turn{SHORT[u]}", ci(th, 1))
    N.add(f"SpeedRatio{SHORT[u]}", ci(rm))
    N.add(f"RelStep{SHORT[u]}", ci(rs, 2, 100))
axes[0].set_ylabel(r"turning angle $\theta$ (degrees)")
axes[0].text(1.75, 8, "linear wins", color=INK, fontsize=6, ha="right")
axes[0].text(0.25, 62, r"$60^\circ$", color=INK2, fontsize=6, va="bottom")
fig.tight_layout(w_pad=0.4)
save(fig, "fig_turning_criterion")
write_table("e1_geometry", tabular("lrrrrrrrr", ["Model", "$d$", "Positions", "Prompts", "Anchors", "Turning angle $\\theta$ (deg.)",
                                                "Speed ratio $r$", "Relative speed (\\%)", "Inside win region (\\%)"], geo_rows))

# ------------------------------------------------------------------ Huginn: geometry over depth
a = primary("huginn")
g = a[(a.k == 1) & (a.split == "test")].copy()
g["r"] = g.E0 / g.speed
g["theta"] = np.degrees(np.arccos(((g.E0**2 + g.speed**2 - g.E1**2) / (2 * g.speed * g.E0)).clip(-1, 1)))
g["rho1"], g["rho2"] = g.E1 / g.E0, g.E2 / g.E0
g["need"] = np.degrees(np.arccos((1 / (2 * g.r)).clip(-1, 1)))
by = g.groupby("t")
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
q = by.E0.quantile([0.1, 0.5, 0.9]).unstack()
axes[0].fill_between(q.index + 1, q[0.1], q[0.9], color=C_PERSIST, alpha=0.18, lw=0)
axes[0].plot(q.index + 1, q[0.5], color=C_PERSIST)
axes[0].set_yscale("log")
axes[0].set_ylabel(r"speed $s_{t+1}$")
axes[0].set_title("(a) Speed")
q = by.theta.quantile([0.1, 0.5, 0.9]).unstack()
axes[1].fill_between(q.index + 1, q[0.1], q[0.9], color=C_LIN, alpha=0.18, lw=0)
axes[1].plot(q.index + 1, q[0.5], color=C_LIN, label="observed turn")
qn = by.need.median()
axes[1].plot(qn.index + 1, qn.values, color=C_CALIB, label="largest turn at which linear wins")
axes[1].set_ylim(0, 120)
axes[1].set_ylabel("angle (degrees)")
axes[1].set_title("(b) Turning angle")
axes[1].legend(loc="lower left", fontsize=5.8, borderaxespad=0.2)
for col, c, lab, ls in (("rho1", C_LIN, "linear", "-"), ("rho2", C_QUAD, "quadratic", "--")):
    q = by[col].quantile([0.1, 0.5, 0.9]).unstack()
    axes[2].fill_between(q.index, q[0.1], q[0.9], color=c, alpha=0.18, lw=0)
    axes[2].plot(q.index, q[0.5], color=c, ls=ls, label=lab)
axes[2].axhline(1, color=C_PERSIST, lw=1.2, label="persistence")
axes[2].set_ylim(0.8, 3.6)
axes[2].set_ylabel(r"$E_p/E_0$ at $k=1$")
axes[2].set_title("(c) One-step error ratio")
axes[2].legend(loc="upper center", fontsize=5.8, ncol=1, handlelength=1.6, borderaxespad=0.2)
for ax in axes:
    ax.set_xlabel("loop index $t$")
fig.tight_layout(w_pad=0.8)
save(fig, "fig_huginn_depth")
tt = by.theta.median()
tmin = int(tt.idxmin())
med_theta = lambda d: float(d.theta.median())
N.add("HugTurnMinT", tmin + 1)
N.add("HugTurnMin", ci(boot_cluster(g[g.t == tmin], med_theta, n=1000), 1))
N.add("HugTurnEarly", ci(boot_cluster(g[g.t == 3], med_theta, n=1000), 1))
N.add("HugTurnLate", ci(boot_cluster(g[g.t == 30], med_theta, n=1000), 1))
wins = by.apply(lambda d: (d.E1 < d.E0).mean())
tb = int(wins.idxmax())
N.add("HugWinPeakT", tb + 1)
N.add("HugWinPeak", ci(rate_ci(g[g.t == tb].assign(w=lambda d: (d.E1 < d.E0).astype(float)), "w"), 1, 100))
med_need = lambda d: float(d.need.median())
N.add("HugNeedAtMin", ci(boot_cluster(g[g.t == tmin], med_need, n=1000), 1))

# growth of the persistence error with the horizon (flat for jitter around a fixed point)
def growth(u, k_hi):
    te, _ = eval_anchors(u)
    per = te[te.k.isin([1, k_hi])].groupby(["example_id", "k"]).E0.median().unstack().dropna()
    return boot_mean((per[k_hi] / per[1]).values)


N.add("GrowHugKEight", ci(growth("huginn", 8)))
N.add("GrowCodiProsKThree", ci(growth("codi_prosqa", 3)))
N.add("GrowCodiProntoKThree", ci(growth("codi_prontoqa", 3)))

# ------------------------------------------------------------------ resolution audit on saved last-position states
def ulp(x):
    ax = np.abs(x)
    ax = np.where(ax == 0, np.nan, ax)
    return 2.0 ** (np.floor(np.log2(ax)) - 7)  # bfloat16: 8 significant bits


aud = {}
for u, pat in (("huginn", "gsm8k_T32_*"), ("ouro", "gsm8k_T8_*"), ("dory", "gsm8k_T8_*"),
               ("codi_prosqa", "prosqa_T12_*"), ("codi_prontoqa", "prontoqa_T12_*")):
    recs = []
    files = sorted(glob.glob(str(RAW / "main" / u / "states" / pat)))
    for fp in files:
        H = np.load(fp).astype(np.float64)
        for t in range(1, H.shape[0]):
            d = H[t] - H[t - 1]
            recs.append(dict(f=fp, t=t, changed=float((d != 0).mean()), ulps=float(np.nanmedian(np.abs(d) / ulp(H[t - 1])))))
    aud[u] = (pd.DataFrame(recs), len(files))
rows = []
for u, (df, nf) in aud.items():
    ts = [t for t in (2, 3, 4, 6, 8, 12, 16, 24, 32) if t <= df.t.max()]
    for t in ts:
        d = df[df.t == t]
        rows.append([NAME[u] if t == ts[0] else "", nf if t == ts[0] else "", t, ci(boot_mean(d.changed.values), 1, 100),
                     ci(boot_mean(d.ulps.values), 1)])
    rows.append("\\addlinespace")
write_table("resolution_audit", tabular("lrrrr", ["Model", "Prompts", "Step $t$", "Coordinates changed (\\%)",
                                                   "Median $|\\Delta|$ (resolution units)"], rows[:-1]))
d = aud["codi_prosqa"][0]
N.add("AuditCodiChanged", ci(boot_mean(d[d.t >= 3].groupby("f").changed.mean().values), 1, 100))
N.add("AuditCodiUlps", ci(boot_mean(d[d.t >= 3].groupby("f").ulps.mean().values), 1))
d = aud["huginn"][0]
N.add("AuditHugUlpsEarly", ci(boot_mean(d[d.t == 4].ulps.values), 1))
N.add("AuditHugUlpsMid", ci(boot_mean(d[d.t == 16].ulps.values), 1))
N.add("AuditHugUlpsLate", ci(boot_mean(d[d.t == 32].ulps.values), 1))
d = aud["dory"][0]
N.add("AuditDoryUlpsNative", ci(boot_mean(d[d.t == 4].ulps.values), 1))
N.add("AuditDoryUlpsOod", ci(boot_mean(d[d.t == 8].ulps.values), 1))
d = aud["ouro"][0]
N.add("AuditOuroUlpsNative", ci(boot_mean(d[d.t == 4].ulps.values), 1))

fig, ax = plt.subplots(figsize=(3.35, 2.3))
for u, col, m in (("huginn", C_LIN, "o"), ("ouro", C_QUAD, "s"), ("dory", C_CALIB, "D"), ("codi_prosqa", C_EXTRA, "^")):
    df = aud[u][0]
    q = df[df.t >= 2].groupby("t").ulps.median()
    ax.plot(q.index, q.values.clip(0.3), color=col, marker=m, ms=3, lw=1.2, label=NAME[u],
            mfc="white" if u.startswith("codi") else col)
ax.axhline(1, color=INK2, lw=0.6, ls=(0, (1, 2)))
ax.text(32.5, 1.08, "one resolution unit", fontsize=6, va="bottom", ha="right", color=INK)
ax.text(12.5, 0.36, "CODI: median is exactly 0", fontsize=6, va="bottom", ha="left", color=INK)
ax.set_yscale("log")
ax.set_xscale("log", base=2)
ax.set_xticks([2, 4, 8, 16, 32])
ax.set_xticklabels(["2", "4", "8", "16", "32"])
ax.set_ylim(0.22, 400)
ax.set_xlabel("step $t$")
ax.set_ylabel(r"median per-coordinate change" "\n" r"(bfloat16 resolution units)")
ax.legend(fontsize=6, loc="upper right")
save(fig, "fig_resolution_audit")

# ------------------------------------------------------------------ robustness: every benchmark, scope and budget
SCOPE = {"full": "all positions", "last": "last position", "last_dir": "last position, direction", "latent": "latent thought",
         "decode": "generated token"}
rows = []
for u in UNITS:
    a = anchors(u)
    cells = [(b, s, T, False) for (b, s, T), _ in a.groupby(["benchmark", "state_scope", "T"])]
    if u == "huginn":
        cells.append(("gsm8k", "decode", 32, True))
    ac = anchors(u, cot=True) if u == "huginn" else None
    firstu = True
    for b, s, T, cot in cells:
        te, _ = eval_anchors(u, ac if cot else a, T=T, bench=b, scope=s)
        ks = [k for k in (1, 2, 4, 8) if k in set(te.k.unique())]
        for k in ks:
            g = te[te.k == k]
            rows.append([NAME[u] if firstu else "", BENCH[b] + (" (chain of thought)" if cot else "") if k == ks[0] else "",
                         SCOPE[s] if k == ks[0] else "", (f"{T}" + ("" if T <= CELL[u][2] else "$^\\ddagger$")) if k == ks[0] else "",
                         k, g.example_id.nunique(), ci(boot_mean(ratio_per_prompt(g, "E1"))),
                         ci(boot_mean(ratio_per_prompt(g, "E2"))),
                         ci(rate_ci(g.assign(w=(g.E1 < g.E0).astype(float)), "w"), 1, 100)])
            firstu = False
    rows.append("\\addlinespace")
hdr = "Model & Benchmark & State & $T$ & $k$ & Prompts & $\\rho_{\\mathrm{lin}}$ & $\\rho_{\\mathrm{quad}}$ & Lin. wins (\\%) \\\\"
(TAB / "e1_robust.tex").write_text(
    "{\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n\\begin{longtable}{l>{\\raggedright\\arraybackslash}p{2.1cm}>{\\raggedright\\arraybackslash}p{2.0cm}rrrrrr}\n\\caption{Error ratios of linear and quadratic extrapolation in every setting in "
    "which trajectories were recorded: all benchmarks, state definitions, and budgets, at horizons $k\\in\\{1,2,4,8\\}$ where "
    "the budget allows. Test prompts, 95\\% bootstrap intervals over prompts. $^\\ddagger$ marks budgets beyond the native "
    "one. No setting has a ratio below one, and quadratic extrapolation is worse than linear in every setting.}\\label{tab:e1robust}\\\\\n\\toprule\n" + hdr + "\n\\midrule\n\\endfirsthead\n\\toprule\n" + hdr +
    "\n\\midrule\n\\endhead\n" + "\n".join(r if isinstance(r, str) else " & ".join(str(x) for x in r) + " \\\\" for r in rows[:-1]) +
    "\n\\bottomrule\n\\end{longtable}\n}\n")
vals = [float(r[6].split(" ")[0]) for r in rows if not isinstance(r, str)]
lows = [float(r[6].split("[")[1].split(",")[0]) for r in rows if not isinstance(r, str)]
N.add("RobustCells", len(vals))
N.add("RobustMinRho", f(min(vals)))
N.add("RobustMinRhoLo", f(min(lows)))
quad = [float(r[7].split(" ")[0]) for r in rows if not isinstance(r, str)]
assert all(q > v for q, v in zip(quad, vals)), "quadratic is not worse than linear everywhere"
print("robust cells", len(vals), "min rho", min(vals), "min lower", min(lows))
N.write()
