"""Shared helpers for the manuscript analyses.

Every script reads the consolidated tables produced by 00_build_cache.py from the harness output
directory (colab/run_experiments.py, profile "main") and writes figures (PDF), LaTeX tables and number macros
into manuscript/{figures,tables,generated}. Nothing here touches model code.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MS = HERE.parent
REPO = MS.parent
RUN = Path(os.environ.get("LA_RUN", REPO / "outputs" / "hpc_run"))
RAW = RUN / "unz" / "outputs"  # unzipped harness output
CACHE = RUN / "cache"
FIG, TAB, GEN = MS / "figures", MS / "tables", MS / "generated"
for _d in (FIG, TAB, GEN):
    _d.mkdir(exist_ok=True)

UNITS = ["huginn", "ouro", "dory", "codi_prosqa", "codi_prontoqa"]
NAME = {"huginn": "Huginn", "ouro": "Ouro", "dory": "Dory", "codi_prosqa": "CODI (ProsQA)",
        "codi_prontoqa": "CODI (PrOntoQA)"}
SHORT = {"huginn": "Hug", "ouro": "Ouro", "dory": "Dory", "codi_prosqa": "CodiPros", "codi_prontoqa": "CodiPronto"}
# primary cell per unit: (benchmark, state scope, native budget)
CELL = {"huginn": ("gsm8k", "full", 32), "ouro": ("gsm8k", "full", 4), "dory": ("gsm8k", "full", 4),
        "codi_prosqa": ("prosqa", "latent", 6), "codi_prontoqa": ("prontoqa", "latent", 6)}
BENCH = {"gsm8k": "GSM8K", "svamp": "SVAMP", "synth_arith": "Synthetic arithmetic", "prosqa": "ProsQA",
         "prontoqa": "PrOntoQA"}

# ---- palette (validated with the dataviz validator: slots 1-3 pass all-pairs CVD on a white surface) ----
C_PERSIST = "#5f5f5f"   # neutral: the control
C_LIN = "#257de0"       # slot 1 blue
C_QUAD = "#f47230"      # slot 2 orange
C_CALIB = "#00b894"    # slot 3 aqua
C_EXTRA = "#6a4ce2"     # slot 7 violet (fourth series where needed)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "figure.dpi": 150,
    })
    return plt


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=170)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("wrote figure", name)


# ---- data ----
def table(unit: str, stage: str, name: str) -> pd.DataFrame:
    p = CACHE / f"{unit}__{stage}__{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def anchors(unit: str, cot: bool = False) -> pd.DataFrame:
    a = table(unit, "E1_cot" if cot else "E1_capture", "anchors")
    for c in ("ood", "uses_h0", "uses_h0_jerk"):
        a[c] = a[c].astype(bool)
    return a


def primary(unit: str, a: pd.DataFrame | None = None, T=None, bench=None, scope=None) -> pd.DataFrame:
    """Non-boundary anchors (t >= 3, so no difference touches h_0) of one cell."""
    b, sc, Tn = CELL[unit]
    a = anchors(unit) if a is None else a
    return a[(a.benchmark == (bench or b)) & (a.state_scope == (scope or sc)) & (a["T"] == (T or Tn)) & (~a.uses_h0)]


# ---- statistics ----
RNG_SEED = 20261220
NBOOT = 2000


def boot_mean(values, n=NBOOT, seed=RNG_SEED):
    """Mean of one value per prompt with a 95% percentile bootstrap interval over prompts."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n, len(v)))
    b = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_ratio_of_sums(num, den, n=NBOOT, seed=RNG_SEED):
    """sum(num)/sum(den) over prompts (one pair per prompt) with a prompt bootstrap interval."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    b = num[idx].sum(1) / den[idx].sum(1)
    return float(num.sum() / den.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_cluster(df: pd.DataFrame, stat, cluster="example_id", n=1000, seed=RNG_SEED):
    """Generic prompt-cluster bootstrap of stat(df) -> float (resamples whole prompts)."""
    est = stat(df)
    df = df.reset_index(drop=True)
    rows = [np.asarray(ix) for ix in df.groupby(cluster, sort=False).indices.values()]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(rows), len(rows))
        s = stat(df.take(np.concatenate([rows[i] for i in pick])).reset_index(drop=True))
        if s is not None and not (isinstance(s, float) and math.isnan(s)):
            vals.append(s)
    if not vals:
        return est, float("nan"), float("nan")
    return float(est), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_rate(df: pd.DataFrame, col: str, cluster="example_id", n=NBOOT, seed=RNG_SEED):
    """Pooled rate sum(col)/rows with a prompt-cluster bootstrap (ratio of per-prompt sums)."""
    g = df.groupby(cluster)[col].agg(["sum", "size"])
    return boot_ratio_of_sums(g["sum"].values, g["size"].values, n, seed)


def rate_ci(df: pd.DataFrame, col: str, cluster="example_id"):
    """Pooled event rate with a prompt-cluster bootstrap interval. When the bootstrap interval is degenerate
    (no prompt, or every prompt, has an event) fall back to the exact Clopper-Pearson interval on the number of
    prompts with at least one event (rate 0) or with at least one non-event (rate 1), which is conservative."""
    from scipy.stats import beta

    e, lo, hi = cluster_rate(df, col, cluster)
    if hi - lo < 1e-12:
        n = df[cluster].nunique()
        ub = float(1 - beta.ppf(0.025, n, 1))  # exact 97.5% bound for 0 of n prompts
        if e < 1e-12:
            return 0.0, 0.0, ub
        if e > 1 - 1e-12:
            return 1.0, 1 - ub, 1.0
    return e, lo, hi


def mcnemar_exact(x, y):
    """Exact two-sided McNemar test for paired binary outcomes. Returns (b, c, p): b = x only, c = y only."""
    from scipy.stats import binomtest

    x, y = np.asarray(x).astype(bool), np.asarray(y).astype(bool)
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return b, c, p


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ---- LaTeX output ----
def f(x, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{d}f}"


def ci(t, d=2, scale=1.0):
    """'est [lo, hi]' from an (est, lo, hi) tuple."""
    e, lo, hi = (v * scale for v in t)
    return f"{f(e, d)} [{f(lo, d)}, {f(hi, d)}]"


def pval(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


W = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 8: "Eight", 12: "Twelve",
     16: "Sixteen", 24: "TwentyFour", 32: "ThirtyTwo"}


class Numbers:
    """Collects \\newcommand macros so every number in the prose comes from the same computation as the tables."""

    def __init__(self, name):
        self.path = GEN / f"numbers_{name}.tex"
        self.items = {}

    def add(self, key, text):
        assert key.isalpha(), key
        self.items[key] = str(text)

    def write(self):
        self.path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in self.items.items()))
        print("wrote", self.path.name, len(self.items), "macros")


def write_table(name, body):
    (TAB / f"{name}.tex").write_text(body)
    print("wrote table", name)


def tabular(cols, header, rows, note=None):
    out = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(str(x) for x in r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"
