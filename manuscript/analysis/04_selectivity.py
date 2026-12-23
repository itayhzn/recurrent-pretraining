"""E2: can past-only geometry tell when extrapolation fails?  The harness pooled all horizons into one label,
which the horizon alone predicts; that analysis is retired and replaced by a fixed-horizon one."""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import *

warnings.filterwarnings("ignore")
N = Numbers("selectivity")
plt = plt_setup()


def prep(d):
    d = d.copy()
    for c, src in (("log_speed", "speed"), ("log_scale", "causal_scale"), ("log_rel_accel", "rel_accel"),
                   ("log_curv", "curvature_scaled"), ("log_rel_jerk", "rel_jerk")):
        d[c] = np.log(d[src].fillna(d[src].median()) + 1e-12)
    d["angle"] = d["angle"].fillna(0)
    d["ratio"] = d.E1 / d.E0
    return d.replace([np.inf, -np.inf], np.nan).fillna(0)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


rows_pool, rows, curves = [], [], {}
for u in UNITS:
    a = primary(u)
    use_j = u == "huginn"
    if use_j:
        a = a[~a.uses_h0_jerk]
    cal, te = a[a.split == "calib"], a[a.split == "test"]
    # --- the retired pooled label: E2/S above the calibration median over ALL horizons
    if a.k.nunique() > 1:
        calp = a[a.split.isin(["calib", "dev"])]
        tp = te.assign(y=(te.E2_past > calp.E2_past.median()).astype(int))
        e = boot_cluster(tp, lambda d: auc(d.y, d.k), n=500)
        rows_pool.append([NAME[u], tp.example_id.nunique(), len(tp), a.k.nunique(), ci(e, 3)])
        N.add(f"PoolAucK{SHORT[u]}", ci(e, 3))
    D = ["t"]
    DS = D + ["log_speed", "log_scale", "speed_trend"]
    GEO = DS + ["log_rel_accel", "angle", "log_curv", "norm_drift"] + (["log_rel_jerk"] if use_j else [])
    first = True
    for k in sorted(a.k.unique())[:2]:
        for lab, col in (("linear error in units of recent speed", "E1_past"), ("linear error relative to persistence", "ratio")):
            c, t = prep(cal[cal.k == k]), prep(te[te.k == k])
            th = c[col].median()
            c["y"], t["y"] = (c[col] > th).astype(int), (t[col] > th).astype(int)
            for nm, fs in (("d", D), ("ds", DS), ("g", GEO)):
                if c[fs].nunique().max() < 2:
                    t["s_" + nm] = 0.0
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(c[fs], c.y)
                t["s_" + nm] = clf.predict_proba(t[fs])[:, 1]
            A = {nm: boot_cluster(t, lambda d, nm=nm: auc(d.y, d["s_" + nm]), n=500) for nm in ("d", "ds", "g")}
            dl = boot_cluster(t, lambda d: auc(d.y, d.s_g) - auc(d.y, d.s_ds), n=500)
            rows.append([NAME[u] if first else "", int(k), lab, t.example_id.nunique(), len(t), f(100 * t.y.mean(), 1),
                         ci(A["d"], 3), ci(A["ds"], 3), ci(A["g"], 3), ci(dl, 3)])
            first = False
            tag = f"{SHORT[u]}K{W[int(k)]}{'S' if col == 'E1_past' else 'R'}"
            N.add(f"AucGeo{tag}", ci(A["g"], 3))
            N.add(f"AucDs{tag}", ci(A["ds"], 3))
            N.add(f"AucDelta{tag}", ci(dl, 3))
            if k == 1 and col == "E1_past":
                curves[u] = t

                def risk_at(d, nm, cov=0.4):
                    o = np.argsort(d["s_" + nm].values, kind="stable")[: max(1, int(cov * len(d)))]
                    return float(d.y.values[o].mean())

                for nm, tag2 in (("g", "Geo"), ("ds", "Ds")):
                    N.add(f"RiskForty{tag2}{SHORT[u]}", ci(boot_cluster(t, lambda d, nm=nm: risk_at(d, nm), n=500), 1, 100))
    rows.append("\\addlinespace")
write_table("e2_pooled", tabular("lrrrr", ["Model", "Prompts", "Anchors", "Horizons pooled", "AUROC of $k$ alone"], rows_pool))
write_table("e2_fixedk", tabular("lrlrrrrrrr", ["Model", "$k$", "Label (above calibration median)", "Prompts", "Anchors",
                                                "Base (\\%)", "Depth", "Depth + speed", "+ geometry",
                                                "$\\Delta$AUROC"], rows[:-1]))

fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.85), sharey=True)
for ax, u in zip(axes, UNITS):
    t = curves[u]
    for nm, col, lab, ls in (("d", C_PERSIST, "depth", ":"), ("ds", C_EXTRA, "depth + speed", "--"), ("g", "#008a17", "+ geometry", "-")):
        o = np.argsort(t["s_" + nm].values, kind="stable")
        y = t.y.values[o]
        cov = np.arange(1, len(y) + 1) / len(y)
        ax.plot(cov, 100 * np.cumsum(y) / np.arange(1, len(y) + 1), color=col, ls=ls, lw=1.3, label=lab)
    ax.set_title(NAME[u])
    ax.set_xlabel("coverage")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 1)
axes[0].set_ylabel("high-error anchors\namong accepted (%)")
axes[1].legend(loc="upper left", fontsize=5.8, borderaxespad=0.2)
fig.tight_layout(w_pad=0.4)
save(fig, "fig_selectivity")
N.write()
