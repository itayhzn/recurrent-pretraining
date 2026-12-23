"""Exhibits for the follow-up experiments on Huginn (the 32-bit control and Experiments 9 to 16).

Reads outputs/followup/results.json and outputs/followup/tables.json, both written by 07_followup.py (run once with
the reference arithmetic and once with LA_PREC=fp32), and writes the LaTeX tables, the figures and the number macros
of the follow-up sections. Nothing is computed here except figure geometry: every number comes from 07_followup.py."""
import glob
import json
import re

import numpy as np

from common import *

FUP = REPO / "outputs" / "followup"
RES = json.load(open(FUP / "results.json"))
TABS = json.load(open(FUP / "tables.json"))
N = Numbers("followup")


# ---- access ----
def tb(prec, pattern):
    """The recorded table of one precision whose title matches the regular expression (exactly one)."""
    hits = [k for k in TABS if k.startswith(prec + "|") and re.search(pattern, k.split("|", 1)[1])]
    assert len(hits) == 1, (prec, pattern, hits)
    t = TABS[hits[0]]
    return t["cols"], t["rows"], hits[0].split("|", 1)[1]


def cell(prec, pattern, row, col, rowcol=0):
    """One cell: the row whose first column (or column `rowcol`) equals `row`, at the column named `col`."""
    cols, rows, _ = tb(prec, pattern)
    r = [x for x in rows if x[rowcol] == str(row)]
    assert len(r) == 1, (pattern, row, [x[rowcol] for x in rows])
    return r[0][cols.index(col)]


def nprompts(prec, pattern):
    return int(re.search(r"(\d+) (?:test )?prompts", tb(prec, pattern)[2]).group(1))


def rnd(s, d=2):
    """Re-round every number of an 'est [lo, hi]' string to d decimals."""
    def one(m):
        v = f"{float(m.group(0)):.{d}f}"
        return v[1:] if v.startswith("-") and float(v) == 0 else v

    return re.sub(r"-?\d+\.\d+(?:e-?\d+)?", one, s)


def est(s):
    return s.split(" [")[0]


def res(key, d=2, scale=1.0, prec="bf16"):
    r = RES[("fp32/" if prec == "fp32" else "") + key]
    return rnd(f"{r['mean'] * scale:.6f} [{r['lo'] * scale:.6f}, {r['hi'] * scale:.6f}]", d)


def sci(x):
    """A small number as LaTeX scientific notation."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"


def res_sci(key, prec="bf16"):
    r = RES[("fp32/" if prec == "fp32" else "") + key]
    if abs(r["mean"]) < 5e-8:
        return "$<10^{-7}$"
    e = int(np.floor(np.log10(abs(r["mean"]))))
    return f"${r['mean'] / 10 ** e:.1f}$ [${r['lo'] / 10 ** e:.1f}$, ${r['hi'] / 10 ** e:.1f}$] $\\times 10^{{{e}}}$"


# ---- figures ----
C16, C32 = C_QUAD, C_LIN  # 16-bit reference arithmetic, 32-bit control


def fig_precision():
    plt = plt_setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))
    ax = axes[0]
    loops = [t for t in (1, 2, 4, 8, 12, 16, 20, 24, 26, 28, 30, 31)]
    for prec, col, lab in (("bf16", C16, "16-bit"), ("fp32", C32, "32-bit")):
        r = [RES[("fp32/" if prec == "fp32" else "") + f"geom/full/step_rel/t{t}"] for t in loops]
        m = np.array([x["mean"] for x in r])
        ax.errorbar(loops, m, yerr=[m - np.array([x["lo"] for x in r]), np.array([x["hi"] for x in r]) - m], color=col, marker="o",
                    ms=3, capsize=1.5, elinewidth=0.8, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("loop $t$")
    ax.set_ylabel(r"step size $\|v_t\| / \|h_T\|$")
    ax.set_title("(a) the steps stop shrinking in 16-bit")
    ax.legend(loc="upper right")
    ax = axes[1]
    for prec, col in (("bf16", C16), ("fp32", C32)):
        r = [RES[("fp32/" if prec == "fp32" else "") + f"geom/full/cos/t{t}"] for t in loops]
        m = np.array([x["mean"] for x in r])
        ax.errorbar(loops, m, yerr=[m - np.array([x["lo"] for x in r]), np.array([x["hi"] for x in r]) - m], color=col, marker="o",
                    ms=3, capsize=1.5, elinewidth=0.8)
    ax.axhline(0.5, color=INK2, lw=0.6, ls="--")
    ax.text(1.5, 0.52, r"$\cos 60^\circ$", fontsize=6.5, color=INK2)
    ax.set_xlabel("loop $t$")
    ax.set_ylabel("cosine of consecutive steps")
    ax.set_title("(b) and decorrelate")
    ax = axes[2]
    for prec, col in (("bf16", C16), ("fp32", C32)):
        for t, ls in ((8, "-"), (24, ":")):
            c = RES[f"noise/{prec}/decay/t{t}"]
            x = np.arange(len(c["med"]))
            ax.plot(x[t + 1:], np.array(c["med"])[t + 1:], color=col, ls=ls)
    ax.set_yscale("log")
    ax.set_xlabel("loop")
    ax.set_ylabel(r"distance to the unperturbed run / $\|h_T\|$")
    ax.set_title("(c) a tiny error grows to the floor")
    ax.text(0.97, 0.42, "solid: written after loop 9\ndotted: after loop 25", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            color=INK2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_precision")


def fig_jacobian():
    plt = plt_setup()
    arr = {Path(p).stem: p for p in glob.glob(str(FUP / "out" / "q21" / "*" / "arrays" / "*.npz"))}
    ts = (2, 8, 24)
    ids = sorted({k.rsplit("_t", 1)[0] for k in arr})[:6]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3))
    th = np.linspace(0, 2 * np.pi, 200)
    for j, t in enumerate(ts):
        ax = axes[0, j]
        for e in ids:
            ev = np.load(arr[f"{e}_t{t}"])["eig"]
            ax.plot(ev.real, ev.imag, ".", ms=1.2, alpha=0.25, color=C_LIN, rasterized=True)
        ax.plot(np.cos(th), np.sin(th), color=C_PERSIST, lw=0.7)
        ax.set_aspect("equal")
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_title(f"eigenvalues, loop {t}")
        ax.set_xlabel("real part")
        if j == 0:
            ax.set_ylabel("imaginary part")
        ax = axes[1, j]
        se = np.concatenate([np.load(arr[f"{e}_t{t}"])["sym_eig"] for e in ids])
        w = np.concatenate([np.load(arr[f"{e}_t{t}"])["step_w_sym"] for e in ids])
        bins = np.linspace(-3.5, 3.5, 71)
        ax.hist(se, bins=bins, weights=np.ones_like(se) / len(se), color=C_PERSIST, alpha=0.55, label="all directions")
        ax.hist(se, bins=bins, weights=w / w.sum(), color=C_QUAD, alpha=0.6, label="weighted by the current step")
        ax.axvline(0, color=INK, lw=0.5)
        ax.set_title(f"symmetric part, loop {t}")
        ax.set_xlabel("eigenvalue")
        if j == 0:
            ax.set_ylabel("share")
            ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "fig_jacobian")


# ---- tables ----
def rowmap(prec, pattern, key=0):
    """Rows of a recorded table as {row key: {column: value}}; key is a column index or a tuple of indices."""
    cols, rows, _ = tb(prec, pattern)
    out = {}
    for r in rows:
        k = r[key] if isinstance(key, int) else tuple(r[i] for i in key)
        out[k] = dict(zip(cols, r))
    return out


def exact0(s, n, d=1):
    """A rate string 'x [lo, hi]' in percent; a degenerate 0 gets the exact binomial upper bound over n prompts."""
    v = [float(x) for x in re.findall(r"-?\d+\.\d+", s)]
    if max(abs(x) for x in v) < 1e-9:
        return f"{0:.{d}f} [{0:.{d}f}, {100 * (1 - 0.025 ** (1 / n)):.{d}f}]"
    if min(v) > 100 - 1e-9:
        return f"{100:.{d}f} [{100 * 0.025 ** (1 / n):.{d}f}, {100:.{d}f}]"
    return rnd(s, d)


def t_noise():
    n = nprompts("bf16", r"^bf16: state replaced after loop 9")
    N.add("FuNoiseN", n)
    names = [("one_coordinate", "one coordinate, one representable step"), ("random_0.001", "random, $0.001$ of a step"),
             ("random_0.01", "random, $0.01$ of a step"), ("random_0.1", "random, $0.1$ of a step"),
             ("random_1", "random, one step"), ("persistence", "persistence (the previous state)")]
    body = []
    for t in (8, 16, 24):
        body.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{State after loop {t + 1} replaced}}}} \\\\")
        for c, lab in names:
            row = [lab, sci(RES[f"noise/bf16/t{t}/{c}/inj_med"])]
            for prec in ("bf16", "fp32"):
                k = f"noise/{prec}/t{t}/{c}"
                fl = RES[k + "/flip"]
                flip = exact0(f"{100 * fl['mean']:.1f} [{100 * fl['lo']:.1f}, {100 * fl['hi']:.1f}]", n)
                row += [res(k + "/final_last", 2, 100), res(k + "/kl", 2, 1e4), flip]
            body.append(row)
        if t != 24:
            body.append("\\addlinespace")
    head = ["Modified state", "Size", "Final distance (\\%)", "KL ($10^{-4}$ nats)", "Answers changed (\\%)",
            "Final distance (\\%)", "KL ($10^{-4}$ nats)", "Answers changed (\\%)"]
    out = tabular("lrrrrrrr", head, body)
    out = out.replace("\\toprule\n", "\\toprule\n & & \\multicolumn{3}{c}{16-bit arithmetic} & \\multicolumn{3}{c}{32-bit arithmetic} \\\\\n"
                      "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n", 1)
    write_table("fu_noise", out)
    floor = [100 * RES[f"noise/bf16/t{t}/{c}/final_last"]["mean"] for t in (8, 16, 24) for c, _ in names]
    N.add("FuFloorMin", f"{min(floor):.1f}")
    N.add("FuFloorMax", f"{max(floor):.1f}")
    for prec, P in (("bf16", "Bf"), ("fp32", "Fp")):
        k = f"noise/{prec}/t16/"
        for c, C in (("one_coordinate", "One"), ("random_0.001", "Rand"), ("persistence", "Pers")):
            fl = RES[k + c + "/flip"]
            N.add(f"Fu{C}Flip{P}", exact0(f"{100 * fl['mean']:.1f} [{100 * fl['lo']:.1f}, {100 * fl['hi']:.1f}]", n))
            N.add(f"Fu{C}Final{P}", res(k + c + "/final_last", 2, 100))
        N.add(f"FuRandOneFinal{P}", res(k + "random_1/final_last", 2, 100))


def t_bands():
    body = []
    for prec, lab, P in (("bf16", "16-bit", "Bf"), ("fp32", "32-bit", "Fp")):
        rm = rowmap(prec, r"^scope full: error ratio to persistence at horizon 1, by anchor band")
        for i, band in enumerate(rm):
            r = rm[band]
            lo, hi = band.split("..")
            body.append([lab if i == 0 else "", f"{lo} to {hi}", rnd(r["linear"]), rnd(r["calibrated m=3"]), rnd(r["calibrated m=5"]),
                         rnd(r["hindsight m=3"]), rnd(r["hindsight m=5"])])
        if prec == "bf16":
            body.append("\\addlinespace")
        N.add(f"FuCalEarly{P}", rnd(rm["9..16"]["calibrated m=3"]))
        N.add(f"FuCalMid{P}", rnd(rm["17..24"]["calibrated m=3"]))
        N.add(f"FuCalLate{P}", rnd(rm["25..31"]["calibrated m=3"]))
        N.add(f"FuHindLate{P}", rnd(rm["25..31"]["hindsight m=5"]))
        N.add(f"FuLinLate{P}", rnd(rm["25..31"]["linear"]))
        g = rowmap(prec, r"^scope full: step t ")
        N.add(f"FuCapN{P}", nprompts(prec, r"^scope full: step t "))
        N.add(f"FuStepLate{P}", res("geom/full/step_rel/t31", 2, 100, prec))
        N.add(f"FuRatioLate{P}", rnd(g["31"]["size ratio to previous step"]))
        N.add(f"FuTurnThresh{P}", f"{1 / (2 * float(est(g['31']['size ratio to previous step']))):.2f}")
        N.add(f"FuCosLate{P}", rnd(g["31"]["cosine with previous step"]))
        N.add(f"FuCosMid{P}", rnd(g["16"]["cosine with previous step"]))
        N.add(f"FuCosTwelve{P}", rnd(g["12"]["cosine with previous step"]))
        N.add(f"FuCosTwenty{P}", rnd(g["20"]["cosine with previous step"]))
        N.add(f"FuRatioMid{P}", rnd(g["16"]["size ratio to previous step"]))
    write_table("fu_bands", tabular("llrrrrr", ["Arithmetic", "Anchors (loops)", "Linear", "Calibrated, $m=3$", "Calibrated, $m=5$",
                                               "Hindsight, $m=3$", "Hindsight, $m=5$"], body))


def t_final():
    names = [("linear", "Linear"), ("cal3", "Calibrated, $m=3$"), ("cal8", "Calibrated, $m=8$"), ("hind3", "Hindsight, $m=3$"),
             ("hind8", "Hindsight, $m=8$"), ("hind_all", "Hindsight, all earlier states"), ("anderson4", "Anderson mixing, 4 residuals"),
             ("aitken", "Geometric")]
    body = []
    for prec, lab, P in (("bf16", "16-bit", "Bf"), ("fp32", "32-bit", "Fp")):
        rm = rowmap(prec, r"^error of the predicted final state .* scope full")
        n = nprompts(prec, r"^error of the predicted final state .* scope full")
        body.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{lab} arithmetic, {n} test prompts}}}} \\\\")
        for c, l in names:
            body.append([l] + [rnd(rm[c][f"t0={t}"]) for t in (8, 16, 24)])
        rl = rowmap(prec, r"^error of the predicted final state .* scope last")
        body.append(["Hindsight, all earlier states, last prompt position only"] + [rnd(rl["hind_all"][f"t0={t}"]) for t in (8, 16, 24)])
        if prec == "bf16":
            body.append("\\addlinespace")
        N.add(f"FuFinalCal{P}", rnd(rm["cal8"]["t0=16"]))
        N.add(f"FuFinalHind{P}", rnd(rm["hind_all"]["t0=16"]))
        N.add(f"FuFinalHindLast{P}", rnd(rl["hind_all"]["t0=16"]))
        N.add(f"FuFinalLin{P}", rnd(rm["linear"]["t0=16"], 1))
    write_table("fu_final", tabular("lrrr", ["Predictor of $h_T$", "from loop 8", "from loop 16", "from loop 24"], body))


def t_finalcl():
    kinds = [("trunc", "Truncation"), ("cal3", "Calibrated, $m=3$"), ("cal5", "Calibrated, $m=5$"), ("anderson4", "Anderson mixing"),
             ("aitken", "Geometric")]
    A = "agree with full %"
    D = "diff to truncation (pp)"
    b16, b32 = (rowmap(p, r"^closed loop, direct protocol", (0, 1)) for p in ("bf16", "fp32"))
    body = []
    for i, b in enumerate(("8", "16", "24")):
        for j, (c, l) in enumerate(kinds):
            body.append([b if j == 0 else "", l, rnd(b16[(b, c)][A], 1), "" if c == "trunc" else rnd(b16[(b, c)][D], 1),
                         rnd(b32[(b, c)][A], 1), "" if c == "trunc" else rnd(b32[(b, c)][D], 1)])
        if i < 2:
            body.append("\\addlinespace")
    out = tabular("llrrrr", ["Loops", "Final state read out", "Agreement (\\%)", "Difference (pp)", "Agreement (\\%)", "Difference (pp)"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & & \\multicolumn{2}{c}{16-bit arithmetic} & \\multicolumn{2}{c}{32-bit arithmetic} \\\\\n"
                      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n", 1)
    write_table("fu_finalcl", out)
    N.add("FuFinalClN", nprompts("bf16", r"^closed loop, direct protocol"))
    for prec, P, m in (("bf16", "Bf", b16), ("fp32", "Fp", b32)):
        N.add(f"FuClTruncSixteen{P}", rnd(m[("16", "trunc")][A], 1))
        N.add(f"FuClCalSixteen{P}", rnd(m[("16", "cal5")][A], 1))
        N.add(f"FuClDiffSixteen{P}", rnd(m[("16", "cal5")][D], 1))
        N.add(f"FuClTruncTwentyFour{P}", rnd(m[("24", "trunc")][A], 1))
        N.add(f"FuClDiffTwentyFour{P}", rnd(m[("24", "cal5")][D], 1))
    cot = rowmap("bf16", r"^closed loop, cot protocol", (0, 1))
    title = tb("bf16", r"^closed loop, cot protocol")[2]
    N.add("FuCotN", nprompts("bf16", r"^closed loop, cot protocol"))
    N.add("FuCotFullAcc", rnd(re.search(r"accuracy ([^)]*)\)", title).group(1), 1))
    body = []
    for i, b in enumerate(("8", "16", "24")):
        for j, (c, l) in enumerate([k for k in kinds if (b, k[0]) in cot]):
            r = cot[(b, c)]
            body.append([b if j == 0 else "", l, rnd(r[A], 1), rnd(r["accuracy %"], 1), "" if c == "trunc" else rnd(r["acc diff to truncation (pp)"], 1)])
        if i < 2:
            body.append("\\addlinespace")
    write_table("fu_finalcot", tabular("llrrr", ["Loops", "Final state read out", "Agreement (\\%)", "Accuracy (\\%)", "Accuracy difference (pp)"], body))
    N.add("FuCotTruncSixteen", rnd(cot[("16", "trunc")]["accuracy %"], 1))
    N.add("FuCotCalSixteen", rnd(cot[("16", "cal5")]["accuracy %"], 1))
    N.add("FuCotDiffSixteen", rnd(cot[("16", "cal5")]["acc diff to truncation (pp)"], 1))
    N.add("FuCotTruncTwentyFour", rnd(cot[("24", "trunc")]["accuracy %"], 1))


def t_runtime():
    names = [("linear", "Linear"), ("calibrated fixed, m=3", "Calibrated, $m=3$"), ("hindsight bound, m=3", "Hindsight, $m=3$"),
             ("calibrated fixed, m=8", "Calibrated, $m=8$"), ("hindsight bound, m=8", "Hindsight, $m=8$"), None,
             ("Anderson, 2 residuals", "Anderson mixing, 2 residuals"), ("Anderson, 4 residuals", "Anderson mixing, 4 residuals"),
             ("own-past fit, m=3", "Own-past weights, $m=3$"), ("own-past fit, m=5", "Own-past weights, $m=5$"),
             ("geometric (measured ratio)", "Geometric")]
    T_ = {(p, k): rowmap(p, rf"^horizon k={k}: error ratio") for p in ("bf16", "fp32") for k in (1, 2, 4)}
    body = []
    for nm in names:
        if nm is None:
            body.append("\\addlinespace")
            continue
        body.append([nm[1]] + [rnd(T_[(p, k)][nm[0]]["rho"]) for p in ("bf16", "fp32") for k in (1, 2, 4)])
    out = tabular("lrrrrrr", ["Weights", "$k=1$", "$k=2$", "$k=4$", "$k=1$", "$k=2$", "$k=4$"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & \\multicolumn{3}{c}{16-bit arithmetic} & \\multicolumn{3}{c}{32-bit arithmetic} \\\\\n"
                      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n", 1)
    write_table("fu_runtime", out)
    for p, P in (("bf16", "Bf"), ("fp32", "Fp")):
        r = T_[(p, 1)]
        N.add(f"FuRunCal{P}", rnd(r["calibrated fixed, m=3"]["rho"]))
        N.add(f"FuRunHind{P}", rnd(r["hindsight bound, m=8"]["rho"]))
        N.add(f"FuRunAnderson{P}", rnd(r["Anderson, 2 residuals"]["rho"]))
        N.add(f"FuRunOwn{P}", rnd(r["own-past fit, m=5"]["rho"]))
        N.add(f"FuRunGeo{P}", rnd(r["geometric (measured ratio)"]["rho"]))
        N.add(f"FuRunOwnThree{P}", rnd(r["own-past fit, m=3"]["rho"]))
        N.add(f"FuRunOwnFour{P}", rnd(T_[(p, 4)]["own-past fit, m=3"]["rho"]))
        N.add(f"FuRunCalFour{P}", rnd(T_[(p, 4)]["calibrated fixed, m=3"]["rho"]))


def t_inject():
    names = [("persistence", "Persistence"), ("linear", "Linear"), ("cal3t", "Calibrated for the loop, $m=3$"),
             ("hind3", "Hindsight, $m=3$"), ("hind8", "Hindsight, $m=8$"), ("anderson4", "Anderson mixing"),
             ("online3", "Own-past weights, $m=3$"), ("rand_cal3", "Exact state plus a random error of the calibrated size"),
             ("comp_exact", "Exact state outside the output subspace")]
    E, F, K = "state error / persistence", "answers changed %", "KL / KL persistence"
    m16, m32 = (rowmap(p, r"^k=1, mode=inject") for p in ("bf16", "fp32"))
    n16, n32 = (nprompts(p, r"^k=1, mode=inject") for p in ("bf16", "fp32"))
    N.add("FuInjNBf", n16)
    N.add("FuInjNFp", n32)
    body = []
    for c, l in names:
        row = [l]
        for m, n in ((m16, n16), (m32, n32)):
            row += [rnd(m[c][E]), exact0(m[c][F], n), "1" if c == "persistence" else rnd(m[c][K])] if c in m else ["", "", ""]
        body.append(row)
    sk = rowmap("bf16", r"^k=1, mode=skip")
    body.append("\\addlinespace")
    body.append("\\multicolumn{7}{l}{\\emph{Loop $t+1$ skipped and its cache entries copied, as in a jump}} \\\\")
    body.append(["Exact state", "0.00", exact0(sk["exact"][F], n16), "0", "", "", ""])
    body.append(["Persistence", "1.00", exact0(sk["persistence"][F], n16), "1", "", "", ""])
    out = tabular("lrrrrrr", ["State written in place of $h_{t+1}$", "State error ratio", "Answers changed (\\%)", "KL ratio",
                             "State error ratio", "Answers changed (\\%)", "KL ratio"], body)
    out = out.replace("\\toprule\n", f"\\toprule\n & \\multicolumn{{3}}{{c}}{{16-bit arithmetic ({n16} prompts)}} & "
                      f"\\multicolumn{{3}}{{c}}{{32-bit arithmetic ({n32} prompts)}} \\\\\n\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}\n", 1)
    write_table("fu_inject", out)
    for m, n, P in ((m16, n16, "Bf"), (m32, n32, "Fp")):
        for c, C in (("persistence", "Pers"), ("cal3t", "Cal"), ("hind8", "Hind"), ("rand_cal3", "Rand"), ("comp_exact", "Comp")):
            N.add(f"FuInj{C}Flip{P}", exact0(m[c][F], n))
            N.add(f"FuInj{C}Err{P}", rnd(m[c][E]))
            if c != "persistence":
                N.add(f"FuInj{C}Kl{P}", rnd(m[c][K]))
    N.add("FuInjPersKlBf", res("q15/k1/inject/persistence/kl", 1, 1e4))
    flips = [float(est(exact0(m16[c][F], n16))) for c, _ in names]
    N.add("FuInjFlipMinBf", f"{min(flips):.1f}")
    N.add("FuInjFlipMaxBf", f"{max(flips):.1f}")
    N.add("FuInjPersKlFp", res("q15/k1/inject/persistence/kl", 2, 1e4, "fp32"))
    sk = rowmap("bf16", r"^k=1, mode=skip")
    N.add("FuSkipExactFlip", exact0(sk["exact"][F], n16))
    N.add("FuSkipPersFlip", exact0(sk["persistence"][F], n16))
    body = []
    for t in (4, 8, 16, 24):
        body.append([t + 1] + [res(f"q15/k1/inject/t{t}/{c}/{q}", 2, 1, "fp32") for c in ("cal3t", "hind8") for q in ("err", "klratio")])
    out = tabular("rrrrr", ["Loop replaced", "State error ratio", "KL ratio", "State error ratio", "KL ratio"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & \\multicolumn{2}{c}{Calibrated for the loop, $m=3$} & \\multicolumn{2}{c}{Hindsight, $m=8$} \\\\\n"
                      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n", 1)
    write_table("fu_injanchor", out)
    for t, W in ((8, "Eight"), (16, "Sixteen"), (24, "TwentyFour")):
        for c, C in (("cal3t", "Cal"), ("hind8", "Hind")):
            N.add(f"FuInj{C}Kl{W}Fp", res(f"q15/k1/inject/t{t}/{c}/klratio", 2, 1, "fp32"))
            N.add(f"FuInj{C}Err{W}Fp", res(f"q15/k1/inject/t{t}/{c}/err", 2, 1, "fp32"))


def t_subspace():
    names = [("full state", "Full state"), ("output subspace at h_T, Fisher metric", "Output subspace, Fisher metric"),
             ("output subspace at h_T, orthonormal", "Output subspace, orthonormal"),
             ("random subspace, same dimension", "Random subspace of the same dimension"),
             ("log-probabilities, weighted by final distribution", "Log-probabilities, weighted by the final distribution"),
             ("log-probabilities of the 64 most likely tokens", "Log-probabilities of the 64 most likely tokens")]
    A = "turning angle (deg, median per prompt)"
    m16, m32 = (rowmap(p, r"^geometry by coordinate system") for p in ("bf16", "fp32"))
    body = []
    for m, lab in ((m16, "16-bit arithmetic"), (m32, "32-bit arithmetic")):
        body.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        body += [[l, rnd(m[c][A], 1), rnd(m[c]["rho linear"]), rnd(m[c]["rho calibrated"]), rnd(m[c]["rho hindsight"])] for c, l in names]
        if m is m16:
            body.append("\\addlinespace")
    write_table("fu_subspace", tabular("lrrrr", ["Coordinates", "$\\theta$ (deg)", "$\\rho$ linear", "$\\rho$ calibrated",
                                                "$\\rho$ hindsight"], body))
    for m, P in ((m16, "Bf"), (m32, "Fp")):
        N.add(f"FuAngFull{P}", rnd(m["full state"][A], 1))
        N.add(f"FuAngFisher{P}", rnd(m["output subspace at h_T, Fisher metric"][A], 1))
        N.add(f"FuAngOrtho{P}", rnd(m["output subspace at h_T, orthonormal"][A], 1))
        N.add(f"FuAngRandom{P}", rnd(m["random subspace, same dimension"][A], 1))
        N.add(f"FuAngLogp{P}", rnd(m["log-probabilities, weighted by final distribution"][A], 1))
        N.add(f"FuCalFull{P}", rnd(m["full state"]["rho calibrated"]))
        N.add(f"FuHindFull{P}", rnd(m["full state"]["rho hindsight"]))
        N.add(f"FuCalFisher{P}", rnd(m["output subspace at h_T, Fisher metric"]["rho calibrated"]))
        N.add(f"FuHindFisher{P}", rnd(m["output subspace at h_T, Fisher metric"]["rho hindsight"]))
    c16, c32 = (rowmap(p, r"^the output along the trajectory") for p in ("bf16", "fp32"))
    body = [[t, rnd(c16[t]["KL(final || readout at t)"], 3), exact0(c16[t]["same top-1 token as final %"], 389),
             rnd(c32[t]["KL(final || readout at t)"], 3), exact0(c32[t]["same top-1 token as final %"], 129)]
            for t in ("4", "8", "12", "16", "20", "24", "28")]
    out = tabular("rrrrr", ["Loop", "KL to final (nats)", "Same top token (\\%)", "KL to final (nats)", "Same top token (\\%)"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & \\multicolumn{2}{c}{16-bit arithmetic} & \\multicolumn{2}{c}{32-bit arithmetic} \\\\\n"
                      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n", 1)
    write_table("fu_converge", out)
    for t, W in (("12", "Twelve"), ("16", "Sixteen"), ("20", "Twenty"), ("24", "TwentyFour")):
        N.add(f"FuTop{W}Bf", exact0(c16[t]["same top-1 token as final %"], 389))
        N.add(f"FuTop{W}Fp", exact0(c32[t]["same top-1 token as final %"], 129))
    lg = rowmap("bf16", r"^extrapolating log-probabilities", (0, 1))
    nm = {"linear": "Linear", "half-damped linear": "Linear with half the step", "quadratic": "Quadratic"}
    body = [[k if c == "linear" else "", nm[c], rnd(lg[(k, c)]["KL persistence"], 4) if c == "linear" else "", rnd(lg[(k, c)]["KL predictor"], 4),
             exact0(res(f"q20/logit/k{k}/{c}/win", 1, 100), 389)] for k in ("1", "2", "4", "8") for c in nm]
    write_table("fu_logp", tabular("rlrrr", ["$k$", "Extrapolation of the log-probabilities", "KL, persistence (nats)", "KL, extrapolation (nats)",
                                            "Prompts where it beats persistence (\\%)"], body))
    N.add("FuLogpLinWinPct", res("q20/logit/k1/linear/win", 1, 100))
    N.add("FuLogpDampWinPct", res("q20/logit/k1/half-damped linear/win", 1, 100))


def t_jacobian():
    full = rowmap("bf16", r"^full state: does the linearization")
    blk = rowmap("bf16", r"^last position: its own block")
    spec = rowmap("bf16", r"^last position: spectrum")
    ctx = rowmap("bf16", r"^last position: own dynamics")
    N.add("FuJacN", nprompts("bf16", r"^last position: its own block"))
    loops = ("2", "4", "8", "16", "24", "31")
    body = [[t, rnd(full[t]["cos_actual"]), rnd(full[t]["cos_linear"]), rnd(full[t]["lin_err"]), rnd(full[t]["mu_random"]),
             rnd(full[t]["gain_random"])] for t in loops]
    out = tabular("rrrrrr", ["Loop", "Cosine, measured", "Cosine, linearized", "Linearization error", "$\\ip{u}{Ju}/\\norm{u}^2$",
                             "$\\norm{Ju}/\\norm{u}$"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & \\multicolumn{3}{c}{Full state, along the step} & \\multicolumn{2}{c}{Full state, random direction $u$} "
                      "\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n", 1)
    write_table("fu_jacobian", out)
    body = [[t, rnd(blk[t]["p_spec_radius"]), rnd(spec[t]["med_abs"]), rnd(spec[t]["frac_re_neg"]), rnd(blk[t]["p_sv_max"], 1),
             rnd(blk[t]["sv_med"]), rnd(blk[t]["p_trace_mean"]), rnd(ctx[t]["p_self_frac"])] for t in loops]
    out = tabular("rrrrrrrr", ["Loop", "Spectral radius", "Median modulus", "Share with negative real part", "Largest s.v.", "Median s.v.",
                               "Mean diagonal", "Own share"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & \\multicolumn{3}{c}{Eigenvalues} & \\multicolumn{4}{c}{Other properties} \\\\\n"
                      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\n", 1)
    write_table("fu_jacobian_last", out)
    N.add("FuJacCosActual", rnd(full["16"]["cos_actual"]))
    N.add("FuJacCosLinear", rnd(full["16"]["cos_linear"]))
    N.add("FuJacLinErrEarly", rnd(full["2"]["lin_err"]))
    N.add("FuJacLinErrMid", rnd(full["16"]["lin_err"]))
    N.add("FuJacRadius", rnd(blk["16"]["p_spec_radius"]))
    N.add("FuJacRadiusMax", rnd(blk["4"]["p_spec_radius"]))
    N.add("FuJacRadiusLate", rnd(blk["31"]["p_spec_radius"]))
    N.add("FuJacExpanding", rnd(blk["4"]["p_n_expanding"]))
    N.add("FuJacSvMax", rnd(blk["16"]["p_sv_max"], 1))
    N.add("FuJacSvMed", rnd(blk["16"]["sv_med"]))
    N.add("FuJacDiag", rnd(blk["16"]["p_trace_mean"]))
    N.add("FuJacMedAbs", rnd(spec["16"]["med_abs"]))
    N.add("FuJacNegShare", rnd(spec["16"]["frac_re_neg"]))
    N.add("FuJacRandMu", rnd(full["16"]["mu_random"]))
    N.add("FuJacRandGain", rnd(full["16"]["gain_random"]))
    N.add("FuJacRandAngle", f"{np.degrees(np.arccos(float(est(full['16']['mu_random'])) / float(est(full['16']['gain_random'])))):.0f}")
    st = rowmap("bf16", r"^last position: where the step sits")
    N.add("FuJacRayEarly", rnd(st["2"]["step_rayleigh"]))
    N.add("FuJacRayLate", rnd(st["24"]["step_rayleigh"]))
    N.add("FuJacCount", 8 * nprompts("bf16", r"^last position: its own block"))
    N.add("FuJacSelfMid", rnd(ctx["16"]["p_self_frac"]))
    N.add("FuJacSelfEarly", rnd(ctx["2"]["p_self_frac"]))
    N.add("FuJacCtxMid", rnd(ctx["16"]["p_ctx_frac"]))


def t_learned():
    rm = rowmap("bf16", r"^error ratio to persistence on GSM8K test prompts", (0, 1))
    bands = rowmap("bf16", r"^the same ratio by anchor band", (0, 1))
    runs = [("diag_k1", "Per-coordinate weights", "1"), ("mlp_k1", "Position-wise network", "1"),
            ("tfm_k1", "Transformer", "1"), ("tfm_k1_noctx", "Transformer without the prompt embedding", "1"),
            ("tfm_k4", "Transformer", "4"), ("tfm_final", "Transformer", "to $h_T$")]
    body = []
    for c, l, k in runs:
        f_, la = rm[(c, "full")], rm[(c, "last")]
        par = f_["parameters"].replace("M", "")
        body.append([l, k, "0.01" if float(par) < 0.05 else f"{float(par):.0f}", rnd(f_["rho learned"]), rnd(la["rho learned"]),
                     "" if f_["rho calibrated (3 states)"] in ("-", "") else rnd(f_["rho calibrated (3 states)"]),
                     rnd(f_["hindsight bound (3)"]), rnd(f_["hindsight bound (8)"])])
        C = {"diag_k1": "Diag", "mlp_k1": "Mlp", "tfm_k1": "Tfm", "tfm_k1_noctx": "TfmNoCtx", "tfm_k4": "TfmFour", "tfm_final": "TfmFinal"}[c]
        N.add(f"FuLearn{C}", rnd(f_["rho learned"]))
        N.add(f"FuLearn{C}Last", rnd(la["rho learned"]))
        N.add(f"FuLearn{C}HindThree", rnd(f_["hindsight bound (3)"]))
        N.add(f"FuLearn{C}HindEight", rnd(f_["hindsight bound (8)"]))
        N.add(f"FuLearn{C}Gap", rnd(f_["learned minus bound (8)"]))
    write_table("fu_learned", tabular("llrrrrrr", ["Predictor", "$k$", "Parameters (M)", "$\\rho$, full state", "$\\rho$, last position",
                                                  "Calibrated, $m=3$", "Hindsight, $m=3$", "Hindsight, $m=8$"], body))
    N.add("FuLearnCal", rnd(rm[("tfm_k1", "full")]["rho calibrated (3 states)"]))
    N.add("FuLearnN", 389)
    for (lo, hi), W in ((("3", "8"), "A"), (("9", "16"), "B"), (("17", "24"), "C"), (("25", "31"), "D")):
        N.add(f"FuLearnTfmBand{W}", rnd(bands[("tfm_k1", "full")][f"t = {lo}..{hi}"]))
        N.add(f"FuLearnHindBand{W}", rnd(bands[("hindsight bound (3), k=1", "full")][f"t = {lo}..{hi}"]))


def t_finetune():
    A, AC, DA, DC = ("agree with original full %", "accuracy %", "agreement: student minus original, same budget (pp)",
                     "accuracy: student minus original, same budget (pp)")
    arms = [("d2", "Distillation, two transitions into one", "Two"), ("d4", "Distillation, four transitions into one", "Four"),
            ("turn", "Turning penalty", "Turn")]
    body = []
    for a, lab, W in arms:
        d = rowmap("bf16", rf"^q23eval_{a}_direct: \d+ test prompts")
        c = rowmap("bf16", rf"^q23eval_{a}_cot: \d+ test prompts")
        g = rowmap("bf16", rf"^q23eval_{a}_direct: trajectory")
        for i, n in enumerate(("8", "16")):
            s, t = f"student@{n}", f"teacher@{n}"
            if s not in d:
                dd = ["", "", ""]
            else:
                dd = [rnd(d[t][A], 1), rnd(d[s][A], 1), rnd(d[s][DA], 1)]
            body.append([lab if i == 0 else "", n] + dd + [rnd(c[t][AC], 1), rnd(c[s][AC], 1), rnd(c[s][DC], 1)])
            if s in d:
                N.add(f"FuFt{W}DirOrig{'Eight' if n == '8' else 'Sixteen'}", rnd(d[t][A], 1))
                N.add(f"FuFt{W}Dir{'Eight' if n == '8' else 'Sixteen'}", rnd(d[s][A], 1))
                N.add(f"FuFt{W}DirDiff{'Eight' if n == '8' else 'Sixteen'}", rnd(d[s][DA], 1))
            N.add(f"FuFt{W}CotOrig{'Eight' if n == '8' else 'Sixteen'}", rnd(c[t][AC], 1))
            N.add(f"FuFt{W}Cot{'Eight' if n == '8' else 'Sixteen'}", rnd(c[s][AC], 1))
            N.add(f"FuFt{W}CotDiff{'Eight' if n == '8' else 'Sixteen'}", rnd(c[s][DC], 1))
        if a != "turn":
            body.append("\\addlinespace")
        N.add(f"FuFt{W}Full", rnd(d["student@32"][A], 1))
        N.add(f"FuFt{W}Angle", rnd(g["turning angle (deg)"]["fine-tuned"], 1))
        N.add(f"FuFt{W}Lin", rnd(g["rho linear, k=1"]["fine-tuned"]))
        N.add("FuFtOrigAngle", rnd(g["turning angle (deg)"]["original"], 1))
        N.add("FuFtOrigLin", rnd(g["rho linear, k=1"]["original"]))
        N.add(f"FuFt{W}CotFull", rnd(c["teacher@32"][AC], 1))
    out = tabular("llrrrrrr", ["Fine-tuning", "Loops", "Original", "Fine-tuned", "Difference (pp)", "Original", "Fine-tuned",
                              "Difference (pp)"], body)
    out = out.replace("\\toprule\n", "\\toprule\n & & \\multicolumn{3}{c}{Direct: agreement with the original at 32 loops (\\%)} & "
                      "\\multicolumn{3}{c}{Chain of thought: accuracy (\\%)} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n", 1)
    write_table("fu_finetune", out)
    body = [["Original model", "100", N.items["FuFtOrigAngle"], N.items["FuFtOrigLin"]]]
    for a, lab, W in arms:
        body.append([lab, N.items[f"FuFt{W}Full"], N.items[f"FuFt{W}Angle"], N.items[f"FuFt{W}Lin"]])
    write_table("fu_ftgeom", tabular("lrrr", ["Model", "Agreement at 32 loops (\\%)", "Turning angle (deg)", "$\\rho$ linear, $k=1$"], body))
    N.add("FuFtDirN", nprompts("bf16", r"^q23eval_d2_direct: \d+ test prompts"))
    N.add("FuFtCotN", nprompts("bf16", r"^q23eval_d2_cot: \d+ test prompts"))
    t = rowmap("bf16", r"^q23eval_turn_direct: \d+ test prompts")
    N.add("FuFtTurnJump", rnd(t["student@32+p1"][A], 1))
    N.add("FuFtTurnJumpDiff", rnd(t["student@32+p1"][DA], 1))
    d4 = rowmap("bf16", r"^q23eval_d4_direct: \d+ test prompts")
    N.add("FuFtFourDirOrigFour", rnd(d4["teacher@4"][A], 1))
    N.add("FuFtFourDirFour", rnd(d4["student@4"][A], 1))


def t_task():
    sets = [("length", "Length (prompt and generated tokens)"), ("confidence", "Confidence"),
            ("geometry of the prompt pass", "Geometry of the prompt pass"), ("geometry of the generated tokens", "Geometry of the generated tokens"),
            ("geometry (all)", "Geometry, all"), ("length + confidence", "Length and confidence"),
            ("length + confidence + geometry", "Length, confidence, and geometry")]
    g, s = (rowmap("bf16", rf"^\[{b}\] predicting a correct answer") for b in ("gsm8k", "synth_arith"))
    body = [[l, g[c]["features"], rnd(g[c]["AUROC"]), "" if c == "length + confidence" else rnd(g[c]["difference to length + confidence"]),
             rnd(s[c]["AUROC"]), "" if c == "length + confidence" else rnd(s[c]["difference to length + confidence"])] for c, l in sets]
    out = tabular("lrrrrr", ["Features", "Count", "AUROC", "Difference", "AUROC", "Difference"], body)
    og, os_ = (rowmap("bf16", rf"^\[{b}\] overview", 0) for b in ("gsm8k", "synth_arith"))
    ng, ns = list(og)[0], list(os_)[0]
    ag, as_ = res("q25/gsm8k/accuracy", 1, 100), res("q25/synth_arith/accuracy", 1, 100)
    out = out.replace("\\toprule\n", f"\\toprule\n & & \\multicolumn{{2}}{{c}}{{GSM8K ({ng} prompts, accuracy {ag}\\%)}} & "
                      f"\\multicolumn{{2}}{{c}}{{Synthetic ({ns} problems, accuracy {as_}\\%)}} \\\\\n\\cmidrule(lr){{3-4}}\\cmidrule(lr){{5-6}}\n", 1)
    ws = rowmap("bf16", r"^\[synth_arith\] within a prompt", (0, 1))
    wg = rowmap("bf16", r"^\[gsm8k\] within a prompt", (0, 1))
    qn = [("cos", "Mean cosine of consecutive steps"), ("latespeed", "Late step size"), ("settle", "Loop at which the state settles"),
          ("d16", "Distance to the final state at loop 16")]
    body = [[l, rnd(wg[(c, "logp")]["value"]), rnd(wg[(c, "ent")]["value"]), rnd(ws[(c, "logp")]["value"]), rnd(ws[(c, "ent")]["value"])] for c, l in qn]
    o2 = tabular("lrrrr", ["Quantity of a generated token", "Log-probability", "Entropy", "Log-probability", "Entropy"], body)
    o2 = o2.replace("\\toprule\n", "\\toprule\n & \\multicolumn{2}{c}{GSM8K} & \\multicolumn{2}{c}{Synthetic arithmetic} \\\\\n"
                    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n", 1)
    write_table("fu_tasktoken", o2)
    write_table("fu_task", out)
    N.add("FuTaskNGsm", ng)
    N.add("FuTaskNSyn", ns)
    N.add("FuTaskAccGsm", res("q25/gsm8k/accuracy", 1, 100))
    N.add("FuTaskAccSyn", res("q25/synth_arith/accuracy", 1, 100))
    N.add("FuTaskBase", rnd(g["length + confidence"]["AUROC"]))
    N.add("FuTaskGeo", rnd(g["geometry (all)"]["AUROC"]))
    N.add("FuTaskLen", rnd(g["length"]["AUROC"]))
    N.add("FuTaskAdd", rnd(g["length + confidence + geometry"]["difference to length + confidence"]))
    N.add("FuTaskAddSyn", rnd(s["length + confidence + geometry"]["difference to length + confidence"]))
    N.add("FuTaskTokSyn", rnd(s["geometry of the generated tokens"]["AUROC"]))
    N.add("FuTaskTokSynDiff", rnd(s["geometry of the generated tokens"]["difference to length + confidence"]))
    N.add("FuTaskBaseSyn", rnd(s["length + confidence"]["AUROC"]))
    sf = rowmap("bf16", r"^\[synth_arith\] single features")
    P = "same, given prompt length"
    O = "Spearman with operations"
    N.add("FuTaskStraightRaw", rnd(sf["pf_straight"][O]))
    N.add("FuTaskStraightPartial", rnd(sf["pf_straight"][P]))
    N.add("FuTaskTokCosRaw", rnd(sf["tk_cos_mean"][O]))
    N.add("FuTaskTokCosPartial", rnd(sf["tk_cos_mean"][P]))
    N.add("FuTaskTokSpeedRaw", rnd(sf["tk_latespeed_mean"][O]))
    N.add("FuTaskTokSpeedPartial", rnd(sf["tk_latespeed_mean"][P]))
    wt = rowmap("bf16", r"^\[gsm8k\] within a prompt", (0, 1))
    N.add("FuTaskWithinCos", rnd(wt[("cos", "logp")]["value"]))
    N.add("FuTaskWithinSettle", rnd(wt[("settle", "logp")]["value"]))
    names = [("pf_straight", "Prompt pass: straightness of the path"), ("pf_cos_mean", "Prompt pass: mean cosine of consecutive steps"),
             ("pl_left16", "Last prompt position: share of the path left after loop 16"),
             ("tk_cos_mean", "Generated tokens: mean cosine of consecutive steps"),
             ("tk_latespeed_mean", "Generated tokens: late step size"), ("tk_straight_mean", "Generated tokens: straightness of the path"),
             ("tk_settle_mean", "Generated tokens: loop at which the state settles"), ("conf_mean_logp", "Mean log-probability of the generated tokens")]
    gf = rowmap("bf16", r"^\[gsm8k\] single features")
    body = [[l, rnd(gf[c]["AUROC correct"]), rnd(sf[c][O]), rnd(sf[c][P])] for c, l in names]
    write_table("fu_taskfeat", tabular("lrrr", ["Feature", "AUROC for a correct answer (GSM8K)", "Correlation with operations (synthetic)",
                                                "Same, given prompt length"], body))


if __name__ == "__main__":
    for fn in (t_noise, t_bands, t_final, t_finalcl, t_runtime, t_inject, t_subspace, t_jacobian, t_learned, t_finetune, t_task,
               fig_precision, fig_jacobian):
        fn()
    N.write()
