"""E5: closed-loop runs with real skipped computation. Quality (accuracy, agreement with the full-budget answer)
against executed transitions and wall-clock time, for jump policies and for the do-less baselines."""
import json
import re

import numpy as np
import pandas as pd

from common import *

N = Numbers("closedloop")
plt = plt_setup()


def label(c):
    m = re.match(r"(geometry_linear|geometry|depth|speed|disagreement)_tau(.+)", c)
    if m:
        fam = {"geometry": "geometry policy", "geometry_linear": "geometry policy, linear only", "depth": "depth policy",
               "speed": "speed policy", "disagreement": "disagreement policy"}[m.group(1)]
        return f"{fam}, $\\tau={m.group(2)}$"
    m = re.match(r"fixed_depth_(\d+)", c)
    if m:
        return f"fixed budget $T={m.group(1)}$"
    m = re.match(r"early_exit_(.+)", c)
    if m:
        return f"early exit, $\\delta={m.group(1)}$"
    m = re.match(r"fewer_(\d+)", c)
    if m:
        return f"fixed budget, {int(m.group(1))} thoughts"
    m = re.match(r"block_p(\d)_k2_(noverify|tau(.+))", c)
    if m:
        o = "linear" if m.group(1) == "1" else "quadratic"
        return f"predicted block, {o}, " + ("unverified" if m.group(2) == "noverify" else f"verified at $\\tau={m.group(3)}$")
    return {"full": "full budget", "serial": "full budget (6 thoughts)", "random_p0.5": "random jumps, $p=0.5$"}[c]


def family(c):
    if c in ("full", "serial"):
        return "full"
    if c.startswith(("fixed_depth", "fewer")):
        return "fixed"
    if c.startswith("early_exit"):
        return "exit"
    if c.startswith(("geometry", "block")):
        return "policy"
    if c.startswith("random"):
        return "random"
    return "control"


def frontier(df, base):
    df = df.copy()
    df["correct"] = df["correct"].astype(float)
    if "jumps" not in df:
        df["jumps"] = (df["accepted"] > 0).astype(float)
    per = df.groupby(["example_id", "config"]).agg(time=("time_s", "median"), loops=("loops", "mean"), correct=("correct", "first"),
                                                   agree=("agree_full", "first"), jumps=("jumps", "mean"),
                                                   skipped=("skipped", "mean"), fw=("forwards", "mean")).reset_index()
    b = per[per.config == base].set_index("example_id")
    out = []
    for cfg, g in per.groupby("config", sort=False):
        g = g.set_index("example_id").reindex(b.index)
        _, _, p = mcnemar_exact(g.correct.values > 0.5, b.correct.values > 0.5)
        out.append(dict(config=cfg, n=len(g), acc=boot_mean(g.correct.values), dacc=boot_mean((g.correct - b.correct).values),
                        agree=rate_ci(g.reset_index().assign(a=g.agree.values.astype(float)), "a"),
                        loops=boot_ratio_of_sums(g.loops.values, b.loops.values),
                        speed=boot_ratio_of_sums(b.time.values, g.time.values),
                        skipfrac=float(g.skipped.sum() / (g.skipped.sum() + g.loops.sum())), p=p, fam=family(cfg)))
    t = pd.DataFrame(out)
    nb = t.config != base
    t.loc[nb, "p_holm"] = holm(t.loc[nb, "p"].values)
    t["lx"] = [x[0] for x in t.loops]
    return t.sort_values(["lx", "config"]).reset_index(drop=True)


FR = {}
for u in UNITS:
    base = "serial" if u.startswith("codi") else "full"
    FR[u] = frontier(table(u, "E5_acceleration", "runs"), base)
FR["huginn_cot"] = frontier(table("huginn", "E5_acceleration_cot", "runs"), "full")

for key, t in FR.items():
    rows = []
    for r in t.itertuples():
        isb = r.fam == "full"
        rows.append([label(r.config), ci(r.loops), ci(r.speed), ci(r.agree, 1, 100), ci(r.acc, 1, 100),
                     "reference" if isb else ci(r.dacc, 1, 100), "n/a" if isb else pval(r.p_holm)])
    write_table(f"e5_{key}", tabular("lrrrrrr", ["Configuration", "\\shortstack{Transitions\\\\/ full}", "Speedup", "\\shortstack{Same answer\\\\as full (\\%)}",
                                                 "Accuracy (\\%)", "$\\Delta$ accuracy (pp)", "$p_{\\mathrm{Holm}}$"], rows))
    N.add(f"Efive{''.join(w.capitalize() for w in key.replace('codi_', 'codi').split('_'))}N", int(t.n.iloc[0]))


def get(u, cfg):
    t = FR[u]
    return t[t.config == cfg].iloc[0]


# headline numbers: matched-compute comparison of the most aggressive geometry policy with a fixed smaller budget
for u, pol, fx, tag in (("huginn", "geometry_tau1.89", "fixed_depth_24", "Hug"), ("ouro", "geometry_tau1.09", "fixed_depth_3", "Ouro"),
                        ("dory", "geometry_tau0.592", "fixed_depth_3", "Dory")):
    a, b = get(u, pol), get(u, fx)
    N.add(f"Efive{tag}PolLoops", ci(a.loops))
    N.add(f"Efive{tag}PolAgree", ci(a.agree, 1, 100))
    N.add(f"Efive{tag}PolSpeed", ci(a.speed))
    N.add(f"Efive{tag}PolDacc", ci(a.dacc, 1, 100))
    N.add(f"Efive{tag}FixLoops", ci(b.loops))
    N.add(f"Efive{tag}FixAgree", ci(b.agree, 1, 100))
    N.add(f"Efive{tag}FixSpeed", ci(b.speed))
    N.add(f"Efive{tag}FixDacc", ci(b.dacc, 1, 100))
    N.add(f"Efive{tag}FullAcc", ci(get(u, "full").acc, 1, 100))
    # paired difference in agreement, policy minus fixed budget (pp)
    df = table(u, "E5_acceleration", "runs")
    df = df[df.rep == 0].pivot(index="example_id", columns="config", values="agree_full")
    N.add(f"Efive{tag}AgreeDiff", ci(boot_mean((df[pol] - df[fx]).values.astype(float)), 1, 100))
    _, _, p = mcnemar_exact(df[pol].values > 0, df[fx].values > 0)
    N.add(f"Efive{tag}AgreeP", pval(p))
a = get("huginn", "geometry_tau0.889")
N.add("EfiveHugOverheadSpeed", ci(a.speed))
N.add("EfiveHugOverheadLoops", ci(a.loops))
a = get("huginn", "fixed_depth_16")
N.add("EfiveHugFixSixteenAgree", ci(a.agree, 1, 100))
N.add("EfiveHugFixSixteenSpeed", ci(a.speed))
a = get("huginn", "early_exit_0.0213")
N.add("EfiveHugExitLoops", ci(a.loops))
N.add("EfiveHugExitAgree", ci(a.agree, 1, 100))
N.add("EfiveHugExitSpeed", ci(a.speed))
a = get("ouro", "random_p0.5")
N.add("EfiveOuroRandomLoops", ci(a.loops))
N.add("EfiveOuroRandomAgree", ci(a.agree, 1, 100))
t_ = FR["huginn"]
pc = t_[t_.config.str.contains("_tau")]
lo = pc[pc.loops.apply(lambda x: x[0]) < 0.95]
N.add("EfiveHugPolBestAgreeBelow", ci(max(lo.agree, key=lambda x: x[0]), 1, 100))
a = get("huginn", "random_p0.5")
N.add("EfiveHugRandomAgree", ci(a.agree, 1, 100))
for u, tag in (("codi_prosqa", "CodiPros"), ("codi_prontoqa", "CodiPronto")):
    a, b, c = get(u, "block_p1_k2_noverify"), get(u, "fewer_4"), get(u, "fewer_3")
    N.add(f"Efive{tag}BlockSpeed", ci(a.speed))
    N.add(f"Efive{tag}BlockDacc", ci(a.dacc, 1, 100))
    N.add(f"Efive{tag}BlockLoops", ci(a.loops))
    N.add(f"Efive{tag}FewerSpeed", ci(b.speed))
    N.add(f"Efive{tag}FewerDacc", ci(b.dacc, 1, 100))
    N.add(f"Efive{tag}FewerThreeSpeed", ci(c.speed))
    N.add(f"Efive{tag}FewerThreeDacc", ci(c.dacc, 1, 100))
    N.add(f"Efive{tag}FullAcc", ci(get(u, "serial").acc, 1, 100))
t = FR["huginn_cot"]
N.add("EfiveCotFullAcc", ci(get("huginn_cot", "full").acc, 1, 100))
N.add("EfiveCotGeoDacc", ci(get("huginn_cot", "geometry_tau1.29").dacc, 1, 100))
N.add("EfiveCotGeoLoops", ci(get("huginn_cot", "geometry_tau1.29").loops))
N.add("EfiveCotFixDacc", ci(get("huginn_cot", "fixed_depth_16").dacc, 1, 100))
N.add("EfiveCotFixSpeed", ci(get("huginn_cot", "fixed_depth_16").speed))

# policies: jump statistics
pol = json.load(open(RAW / "main" / "huginn" / "E5_acceleration" / "policies.json"))
N.add("PolicyHugCalibPrompts", pol["prefill"]["n_prompts"])
N.add("PolicyHugTaus", ", ".join(f"{x:.3g}" for x in pol["prefill"]["taus"]))
df = table("huginn", "E5_acceleration", "runs")
ispol = df.config.str.contains("_tau")
ks = [k for s in df[ispol].jump_ks for k in json.loads(s)]
print("policy configs with jumps:", sorted(df[ispol].config.unique()))
N.add("PolicyHugJumpOneShare", f(100 * np.mean(np.array(ks) == 1), 1))
N.add("PolicyHugJumps", len(ks))

# ------------------------------------------------------------------ frontier figure
FAM = {"fixed": (C_PERSIST, "s", "fixed smaller budget"), "exit": (C_EXTRA, "^", "early exit"),
       "policy": (C_CALIB, "o", "extrapolation jumps (geometry policy)"), "control": (C_LIN, "D", "extrapolation jumps (control policies)"),
       "random": (C_QUAD, "X", "extrapolation jumps (random)"), "full": (INK, "*", "full budget")}
fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.6), sharex="col")
for j, u in enumerate(UNITS):
    t = FR[u]
    for i, (col, ylab) in enumerate((("agree", "same answer as full (%)"), ("dacc", r"$\Delta$ accuracy (pp)"))):
        ax = axes[i, j]
        fx = t[t.fam.isin(["fixed", "full"])].sort_values("lx")
        ax.plot(fx.lx, [100 * v[0] for v in fx[col]], color=C_PERSIST, lw=1.0, zorder=1)
        for fam, (c, m, lab) in FAM.items():
            g = t[t.fam == fam]
            if g.empty:
                continue
            y = np.array([[100 * x for x in v] for v in g[col]])
            ax.errorbar(g.lx, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=m, color=c, ms=6 if fam == "full" else 3.8,
                        elinewidth=0.6, capsize=0, mfc=c if fam in ("policy", "fixed", "full", "random") else "white", mew=0.8,
                        label=lab, zorder=3 if fam == "policy" else 2, lw=0)
        if i == 1:
            ax.axhline(0, color=INK2, lw=0.5)
            ax.set_xlabel("transitions / full")
        else:
            ax.set_title(NAME[u])
            ax.set_ylim(-4, 104)
        if j == 0:
            ax.set_ylabel(ylab)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, -0.075), handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(w_pad=0.5, h_pad=0.6)
save(fig, "fig_frontier")
N.write()
