"""E3 (how much each loop matters: readout convergence, perturbation floor, loop deletion) and
E4 (single-jump state substitution: does geometric error translate into functional change?)."""
import numpy as np
import pandas as pd

from common import *

N = Numbers("function")
plt = plt_setup()
DEPTH = ["huginn", "ouro", "dory"]

# ------------------------------------------------------------------ E3: readout convergence and the functional floor
rc_rows, rc = [], {}
for u in DEPTH:
    r = table(u, "E3_importance", "readout_curve")
    r = r[r.benchmark == "gsm8k"]
    T = int(r["T"].iloc[0])
    rc[u] = r
    ts = [t for t in (1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 31) if t < T]
    for t in ts:
        g = r[r.t == t]
        med = boot_cluster(g, lambda d: float(d.kl_to_final.median()), n=1000)
        top = rate_ci(g, "top1_eq_final")
        rc_rows.append([NAME[u] if t == ts[0] else "", g.example_id.nunique() if t == ts[0] else "", t, ci(med, 4), ci(top, 1, 100)])
        if t in W:
            N.add(f"Readout{SHORT[u]}T{W[t]}", ci(med, 4))
            N.add(f"ReadoutTop{SHORT[u]}T{W[t]}", ci(top, 1, 100))
    rc_rows.append("\\addlinespace")
write_table("e3_readout", tabular("lrrrr", ["Model", "Prompts", "Loop $t$", "KL to final readout (nats)", "Same top token (\\%)"],
                                  rc_rows[:-1]))

fl_rows = []
for u in DEPTH:
    p = table(u, "E3_importance", "perturb")
    p = p[p.benchmark == "gsm8k"]
    sb = p[p.kind == "shorter_budget_T-1"].set_index("example_id").kl
    dl = p[p.kind == "delete_loop"]
    diff = (dl.kl - sb.reindex(dl.example_id).values).abs()
    pall = table(u, "E3_importance", "perturb")
    sba = pall[pall.kind == "shorter_budget_T-1"].set_index(["benchmark", "example_id"]).kl
    dla = pall[pall.kind == "delete_loop"].set_index(["benchmark", "example_id"])
    dmax = float((dla.kl - sba.reindex(dla.index).values).abs().max())
    N.add(f"Autonomy{SHORT[u]}Pairs", len(dla))
    N.add(f"Autonomy{SHORT[u]}Max", "0" if dmax == 0.0 else f"{dmax:.1e}")
    nz = p[p.kind == "noise_rms5pct"]
    for t in sorted(nz.t.unique()):
        g = nz[nz.t == t]
        per = g.groupby("example_id").kl.mean()
        fl_rows.append([NAME[u] if t == nz.t.min() else "", g.example_id.nunique() if t == nz.t.min() else "", int(t),
                        ci(boot_cluster(g, lambda d: float(d.groupby("example_id").kl.mean().median()), n=1000), 4),
                        ci(rate_ci(g, "flip"), 1, 100)])
    g = p[p.kind == "shorter_budget_T-1"]
    fl_rows.append(["", "", "delete any one loop", ci(boot_cluster(g, lambda d: float(d.kl.median()), n=1000), 4),
                    ci(rate_ci(g, "flip"), 1, 100)])
    fl_rows.append("\\addlinespace")
    N.add(f"Floor{SHORT[u]}Noise", ci(boot_cluster(nz, lambda d: float(d.groupby("example_id").kl.mean().median()), n=1000), 4))
    N.add(f"Floor{SHORT[u]}Delete", ci(boot_cluster(g, lambda d: float(d.kl.median()), n=1000), 4))
write_table("e3_floor", tabular("lrrrr", ["Model", "Prompts", "Perturbed loop $t$", "KL to unperturbed readout (nats)",
                                          "Top token changed (\\%)"], fl_rows[:-1]))

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
for ax, u in zip(axes, DEPTH):
    r = rc[u]
    q = r.groupby("t").kl_to_final.quantile([0.1, 0.5, 0.9]).unstack()
    q = q[q.index < q.index.max()]
    ax.fill_between(q.index, q[0.1].clip(1e-5), q[0.9], color=C_PERSIST, alpha=0.18, lw=0)
    ax.plot(q.index, q[0.5], color=C_PERSIST, marker="o", ms=2.5, label="stop at loop $t$")
    p = table(u, "E3_importance", "perturb")
    p = p[(p.benchmark == "gsm8k") & (p.kind == "noise_rms5pct")]
    fl = float(p.groupby("example_id").kl.mean().median())
    ax.axhline(fl, color=C_EXTRA, lw=1.0, ls="--", label="5% noise at any loop")
    ax.set_yscale("log")
    ax.set_title(NAME[u])
    ax.set_xlabel("loop index $t$")
    if u != "huginn":
        ax.set_xticks([1, 2, 3])
axes[0].set_ylabel("KL to final readout (nats)")
axes[0].legend(loc="upper right", fontsize=6)
fig.tight_layout(w_pad=0.8)
save(fig, "fig_readout")

# ------------------------------------------------------------------ E4: single-jump substitution
COND = {"oracle": "exact state", "persistence": "persistence", "linear": "linear", "quadratic": "quadratic",
        "damped50": "damped quadratic ($\\lambda=0.5$)", "quadratic_normmatch": "quadratic, rescaled to $\\|h_t\\|$",
        "quadratic_oraclenorm": "quadratic, rescaled to $\\|h_{t+k}\\|$",
        "random_matched_rms": "random, quadratic's error norm", "shorter_budget": "budget $T-k$, every token",
        "oracle_block": "exact states", "persistence_block": "persistence", "linear_block": "linear",
        "quadratic_block": "quadratic", "damped50_block": "damped quadratic ($\\lambda=0.5$)",
        "random_matched_block": "random, quadratic's error norm",
        "quadratic_endpoint_deletion": "quadratic, endpoint only (positions deleted)", "fewer_thoughts": "budget $T-k$"}
ORDER = ["oracle", "persistence", "linear", "quadratic", "damped50", "quadratic_normmatch", "quadratic_oraclenorm",
         "random_matched_rms", "shorter_budget", "oracle_block", "persistence_block", "linear_block", "quadratic_block",
         "damped50_block", "random_matched_block", "quadratic_endpoint_deletion", "fewer_thoughts"]


def paired_diff(d, a, b, col):
    """Mean paired difference (a - b) of a binary column over (prompt, anchor) pairs, prompt bootstrap, in pp."""
    x = d[d.condition == a].set_index(["example_id", "t"])[col].astype(float)
    y = d[d.condition == b].set_index(["example_id", "t"])[col].astype(float)
    j = (x - y.reindex(x.index)).dropna().reset_index()
    g = j.groupby("example_id")[col].agg(["sum", "size"])
    return boot_ratio_of_sums(g["sum"].values, g["size"].values)


E4 = {}
for u in UNITS:
    d = table(u, "E4_interventions", "interventions")
    d = d[d.anchor_cfg.isin(["grid", "control"])].copy()
    d["correct_int"] = d.correct_int.astype(float)
    E4[u] = d
    pers = "persistence_block" if u.startswith("codi") else "persistence"
    rows = []
    ref_acc = boot_mean(d.drop_duplicates("example_id").correct_ref.astype(float).values)
    N.add(f"EfourRefAcc{SHORT[u]}", ci(ref_acc, 1, 100))
    N.add(f"EfourPrompts{SHORT[u]}", d.example_id.nunique())
    for k in sorted(d.k.unique()):
        dk = d[d.k == k]
        firstk = True
        for c in [c for c in ORDER if c in set(dk.condition)]:
            g = dk[dk.condition == c]
            flip, top = rate_ci(g, "answer_flip"), rate_ci(g, "top1_flip_first")
            kl = boot_cluster(g, lambda x: float(x.kl_first.median()), n=1000)
            errc = "state_err_rel" if "state_err_rel" in g else "state_err_past"
            e = g[errc].median() if g[errc].notna().any() else float("nan")
            if c in (pers, "shorter_budget", "fewer_thoughts"):
                dv = "reference" if c == pers else "n/a"
            else:
                dv = ci(paired_diff(dk, c, pers, "answer_flip"), 1, 100)
            acc = boot_mean(g.groupby("example_id").correct_int.mean().values)
            rows.append([int(k) if firstk else "", COND[c], len(g), ci(flip, 1, 100), dv, ci(top, 1, 100), ci(kl, 4),
                         "n/a" if np.isnan(e) else f(e, 2), ci(acc, 1, 100)])
            firstk = False
            if c in ("oracle", "persistence", "linear", "quadratic", "random_matched_rms", "shorter_budget", "oracle_block",
                     "persistence_block", "linear_block", "quadratic_block", "fewer_thoughts") and int(k) in W:
                cn = {"oracle": "Exact", "oracle_block": "Exact", "persistence": "Pers", "persistence_block": "Pers",
                      "linear": "Lin", "linear_block": "Lin", "quadratic": "Quad", "quadratic_block": "Quad",
                      "random_matched_rms": "Rand", "shorter_budget": "Budget", "fewer_thoughts": "Budget"}[c]
                N.add(f"Flip{SHORT[u]}{cn}K{W[int(k)]}", ci(flip, 1, 100))
                N.add(f"Kl{SHORT[u]}{cn}K{W[int(k)]}", ci(kl, 4))
                N.add(f"Top{SHORT[u]}{cn}K{W[int(k)]}", ci(top, 1, 100))
                if dv not in ("reference", "n/a"):
                    N.add(f"FlipDelta{SHORT[u]}{cn}K{W[int(k)]}", dv)
        rows.append("\\addlinespace")
    errname = "Error$/\\|h_{t+k}\\|$" if not u.startswith("codi") else "Error$/S_t$"
    write_table(f"e4_{u}", tabular("rlrrrrrrr", ["$k$", "Candidate state", "Runs", "\\shortstack{Answer\\\\changed (\\%)}",
                                                  "\\shortstack{$\\Delta$ vs.\\\\persistence (pp)}", "\\shortstack{First token\\\\changed (\\%)}",
                                                  "\\shortstack{KL, first\\\\token (nats)}", errname, "\\shortstack{Accuracy\\\\(\\%)}"], rows[:-1]))

# Huginn: the single cell with the largest horizon and the latest anchor, and rank agreement of error and readout change
d = E4["huginn"]
g = d[(d.anchor_cfg == "grid") & (d.t == 16) & (d.k == 8)]
for c, cn in (("oracle", "Exact"), ("persistence", "Pers"), ("linear", "Lin"), ("quadratic", "Quad"), ("random_matched_rms", "Rand")):
    N.add(f"CellHug{cn}", ci(rate_ci(g[g.condition == c], "answer_flip"), 1, 100))
    N.add(f"CellKlHug{cn}", ci(boot_cluster(g[g.condition == c], lambda x: float(x.kl_first.median()), n=1000), 4))
from scipy.stats import spearmanr

gg = d[(d.anchor_cfg == "grid") & d.condition.isin(["persistence", "linear", "quadratic", "random_matched_rms"])]


def rank_agree(x, t):
    c = x[x.t == t].groupby(["condition", "k"]).agg(e=("state_err_rel", "median"), kl=("kl_first", "median"))
    return float(spearmanr(c.e, c.kl)[0])


for t in (4, 8, 16):
    N.add(f"RankHugT{W[t]}", ci(boot_cluster(gg, lambda x, t=t: rank_agree(x, t), n=500)))
    N.add(f"RankHugCellsT{W[t]}", int(gg[gg.t == t].groupby(["condition", "k"]).ngroups))

for u in ("codi_prosqa", "codi_prontoqa"):
    dd = E4[u]
    dd = dd[~dd.condition.isin(["fewer_thoughts"])]
    best = max(((rate_ci(g_, "answer_flip"), c_, k_) for (c_, k_), g_ in dd.groupby(["condition", "k"])), key=lambda z: z[0][0])
    N.add(f"MaxFlip{SHORT[u]}", ci(best[0], 1, 100))
    print("max flip", u, best[1], best[2])

# paired exact tests per (anchor, horizon) cell, Holm-adjusted within each comparison family
mrows = []
for u in UNITS:
    d = E4[u]
    codi = u.startswith("codi")
    sfx = "_block" if codi else ""
    fam = [("linear" + sfx, "persistence" + sfx), ("quadratic" + sfx, "persistence" + sfx),
           ("quadratic" + sfx, ("random_matched_block" if codi else "random_matched_rms")),
           ("persistence" + sfx, "oracle" + sfx)]
    for a, b in fam:
        cells = []
        for (t, k), g in d[d.anchor_cfg == "grid"].groupby(["t", "k"]):
            x = g[g.condition == a].set_index("example_id").answer_flip
            y = g[g.condition == b].set_index("example_id").answer_flip.reindex(x.index)
            cells.append((int(t), int(k), len(x)) + mcnemar_exact(x.values, y.values))
        adj = holm([c[5] for c in cells])
        for (t, k, n, bb, cc, p), pa in zip(cells, adj):
            mrows.append(dict(u=u, a=a, b=b, t=t, k=k, n=n, bb=bb, cc=cc, p=p, pa=pa))
M = pd.DataFrame(mrows)
rows, last = [], None
for r in M.itertuples():
    key = (r.u, r.a, r.b)
    if key != last and last is not None:
        rows.append("\\addlinespace")
    rows.append([NAME[r.u] if key != last else "", f"{COND[r.a]} vs.\\ {COND[r.b]}" if key != last else "", r.t, r.k, r.n,
                 r.bb, r.cc, pval(r.p), pval(r.pa)])
    last = key
hdr = "Model & Comparison (A vs.\\ B) & $t$ & $k$ & Prompts & Only A changed & Only B changed & $p$ & $p_{\\mathrm{Holm}}$ \\\\"
(TAB / "e4_mcnemar.tex").write_text(
    "{\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n\\begin{longtable}{l>{\\raggedright\\arraybackslash}p{4.4cm}rrrrrrr}\n\\caption{Exact McNemar tests on paired answer changes, one test per anchor $t$ and "
    "horizon $k$, with Holm adjustment within each model and comparison. ``Only A changed'' counts prompts whose answer "
    "changed under injected state A but not under B.}\\label{tab:mcnemar}\\\\\n\\toprule\n" + hdr +
    "\n\\midrule\n\\endfirsthead\n\\toprule\n" + hdr + "\n\\midrule\n\\endhead\n" +
    "\n".join(r if isinstance(r, str) else " & ".join(str(x) for x in r) + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{longtable}\n}\n")
print("wrote table e4_mcnemar")
for u in UNITS:
    for a, tag in (("linear", "Lin"), ("quadratic", "Quad")):
        m = M[(M.u == u) & (M.a.str.startswith(a)) & (M.b.str.startswith("persistence"))]
        N.add(f"Mc{SHORT[u]}{tag}Cells", len(m))
        N.add(f"Mc{SHORT[u]}{tag}Sig", int((m.pa < 0.05).sum()))
        N.add(f"Mc{SHORT[u]}{tag}MinP", pval(float(m.pa.min())))
    m = M[(M.u == u) & (M.a.str.startswith("quadratic")) & (M.b.str.startswith("random"))]
    N.add(f"Mc{SHORT[u]}QuadRandSig", int((m.pa < 0.05).sum()))
    N.add(f"Mc{SHORT[u]}QuadRandMinP", pval(float(m.pa.min())))
    m = M[(M.u == u) & (M.a.str.startswith("persistence")) & (M.b.str.startswith("oracle"))]
    N.add(f"Mc{SHORT[u]}PersExactSig", int((m.pa < 0.05).sum()))
    N.add(f"Mc{SHORT[u]}PersExactMinP", pval(float(m.pa.min())))
print(M[(M.pa < 0.05)].to_string())

# stratified anchors (Huginn): lowest / highest relative acceleration anchor of each prompt, k = 4
d = table("huginn", "E4_interventions", "interventions")
rows = []
for tag, lab in (("strat_low_accel", "lowest relative acceleration"), ("strat_high_accel", "highest relative acceleration")):
    g0 = d[d.anchor_cfg == tag]
    for c in ["oracle", "persistence", "linear", "quadratic", "random_matched_rms"]:
        g = g0[g0.condition == c]
        rows.append([lab if c == "oracle" else "", f"{int(g.t.median())} ({int(g.t.min())} to {int(g.t.max())})" if c == "oracle" else "",
                     COND[c], len(g), ci(rate_ci(g, "answer_flip"), 1, 100),
                     ci(boot_cluster(g, lambda x: float(x.kl_first.median()), n=1000), 4), f(g.state_err_rel.median(), 2)])
    rows.append("\\addlinespace")
write_table("e4_strat", tabular("lllrrrr", ["Step chosen per prompt", "Step $t$", "Candidate state", "Runs", "Answer changed (\\%)",
                                           "KL, first token (nats)", "Error$/\\|h_{t+k}\\|$"], rows[:-1]))

# ------------------------------------------------------------------ figure: function tracks error magnitude
d = E4["huginn"]
g = d[d.anchor_cfg == "grid"]
STY = {"oracle": (INK, "o", "exact state", "-"), "persistence": (C_PERSIST, "s", "persistence", "-"),
       "linear": (C_LIN, "o", "linear", "-"), "quadratic": (C_QUAD, "D", "quadratic", "--"),
       "random_matched_rms": (C_EXTRA, "^", "random of equal norm", ":")}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
ax = axes[0]
for c, (col, m, lab, ls) in STY.items():
    xs, ys, lo, hi = [], [], [], []
    for k in (1, 2, 4, 8):
        e = rate_ci(g[(g.condition == c) & (g.k == k)], "answer_flip")
        xs.append(k); ys.append(100 * e[0]); lo.append(100 * e[1]); hi.append(100 * e[2])
    off = {"oracle": -0.06, "persistence": -0.03, "linear": 0.0, "quadratic": 0.03, "random_matched_rms": 0.06}[c]
    xx = np.array(xs) * (1 + off)
    ax.errorbar(xx, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], color=col, marker=m, ms=3.5, lw=1.2, ls=ls,
                elinewidth=0.7, capsize=0, label=lab, mfc="white" if c == "oracle" else col)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
ax.set_xlabel("horizon $k$"); ax.set_ylabel("answer changed (%)")
ax.set_title("(a) Huginn: answers")
ax.legend(loc="upper left", fontsize=5.6, borderaxespad=0.2, handlelength=2.0)
ax = axes[1]
cell = g[g.condition.isin(["persistence", "linear", "quadratic", "random_matched_rms"])].groupby(["condition", "t", "k"]).agg(
    err=("state_err_rel", "median"), kl=("kl_first", "median")).reset_index()
for c, (col, m, lab, ls) in STY.items():
    if c == "oracle":
        continue
    cc = cell[cell.condition == c]
    ax.scatter(cc.err, cc.kl, s=16, color=col, marker=m, label=lab, linewidths=0.6, edgecolors="white", zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"injected error $/\,\|h_{t+k}\|$"); ax.set_ylabel("KL, first token (nats)")
ax.set_title("(b) Huginn: readout vs. error")
p = table("huginn", "E3_importance", "perturb")
p = p[(p.benchmark == "gsm8k") & (p.kind == "noise_rms5pct")]
ax.axhline(float(p.groupby("example_id").kl.mean().median()), color=INK2, lw=0.6, ls=(0, (1, 2)))
ax.text(cell.err.max(), float(p.groupby("example_id").kl.mean().median()) * 0.92, "5% noise floor", fontsize=6, ha="right", va="top")
ax = axes[2]
names = [("oracle", "exact state"), ("persistence", "persistence"), ("linear", "linear"), ("quadratic", "quadratic"),
         ("random_matched_rms", "random")]
for i, u in enumerate(("ouro", "dory")):
    dd = E4[u]
    for j, (c, lab) in enumerate(names):
        e = rate_ci(dd[dd.condition == c], "top1_flip_first")
        y = j + (0.17 if i == 0 else -0.17)
        ax.errorbar(100 * e[0], y, xerr=[[100 * (e[0] - e[1])], [100 * (e[2] - e[0])]], color=STY[c][0], marker="o" if i == 0 else "s",
                    ms=4, elinewidth=0.8, capsize=0, mfc=STY[c][0] if i == 0 else "white")
ax.set_yticks(range(len(names))); ax.set_yticklabels([n[1] for n in names], fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("first token changed (%)")
ax.set_title("(c) Ouro (filled), Dory (open), $k=1$")
ax.grid(axis="y", visible=False)
fig.tight_layout(w_pad=0.8)
save(fig, "fig_function")
N.write()
