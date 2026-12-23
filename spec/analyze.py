"""Tables for the wavefront measurements. usage: analyze.py <directory with settle_*, closed_*, wf_* results> [settle|closed|wf|cross ...]"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
PARTS = sys.argv[2:] or ["settle", "closed", "wf", "cross"]
RNG = np.random.default_rng(0)


def boot(groups, fn, n=1000):
    """Bootstrap over prompts. groups: one array per prompt; fn: statistic of the concatenated arrays."""
    v = [fn(np.concatenate([groups[i] for i in RNG.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def runs(d):
    fs = glob.glob(str(d / "*" / "runs-part*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


def settling(top):
    """top: [tokens, loops]. Per token: loop from which the top token equals the final one for good, and first loop with it."""
    ok = top == top[:, -1:]
    T = ok.shape[1]
    bad = ~ok
    last_bad = np.where(bad.any(1), T - np.argmax(bad[:, ::-1], 1), 0)
    return last_bad + 1, np.argmax(ok, 1) + 1


print("# Settling loops (tokens after the first, bootstrap over prompts)")
for d in sorted(ROOT.glob("settle_*")) if "settle" in PARTS else []:
    by = {}
    for f in d.glob("*/*.npz"):
        T = int(re.search(r"_T(\d+)\.npz$", f.name).group(1))
        rec = np.load(f)["rec"][1:]
        if len(rec):
            by.setdefault(T, []).append(rec[:, 0].astype(int))
    for T, tops in sorted(by.items()):
        s = [settling(t)[0].astype(float) for t in tops]
        fst = np.concatenate([settling(t)[1] for t in tops])
        a, top = np.concatenate(s), np.concatenate(tops)
        lo, hi = boot(s, np.mean)
        fixed = {D: float(np.where(top[:, D - 1] == top[:, -1], D, T).mean()) for D in range(1, T)}
        D = min(fixed, key=fixed.get)
        agree = " ".join(f"{k}:{100 * (top[:, k - 1] == top[:, -1]).mean():.0f}" for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64) if k < T)
        print(f"{d.name:24s} T={T:<4d} prompts={len(tops):3d} tokens={len(a):6d} settle mean={a.mean():5.2f} [{lo:.2f},{hi:.2f}] "
              f"median={np.median(a):.0f} p90={np.percentile(a, 90):.0f} | T/settle={T / a.mean():5.1f} | first hit={fst.mean():.2f} "
              f"| best fixed depth {D}: {fixed[D]:.2f} ticks | agree% {agree}")

print("\n# Fewer loops and adaptive exit (closed loop)")
for d in sorted(ROOT.glob("closed_*")) if "closed" in PARTS else []:
    df = runs(d)
    if df is None:
        continue
    df["cfg"] = np.where(df.kind == "fixed", "loops " + df["T"].astype(str), "exit " + df.eps.astype(str))
    base = df[(df.kind == "fixed") & (df["T"] == (4 if "ouro" in d.name else 32))].set_index("example_id")
    print(f"{d.name}: {df.example_id.nunique()} prompts")
    for cfg, g in sorted(df.groupby("cfg"), key=lambda x: x[1].mean_loops.mean()):
        g = g.set_index("example_id")
        ix = g.index.intersection(base.index)
        diff = (g.correct[ix] - base.correct[ix]).to_numpy(float)
        lo, hi = boot([np.array([x]) for x in diff], np.mean)
        ag = (g.pred[ix].fillna("-") == base.pred[ix].fillna("-")).mean()
        print(f"  {cfg:12s} mean loops {g.mean_loops.mean():6.2f} acc {100 * g.correct.mean():5.1f} vs full {100 * diff.mean():+5.1f} "
              f"[{100 * lo:+.1f},{100 * hi:+.1f}] agree {100 * ag:5.1f} same text {100 * (g.tokens[ix] == base.tokens[ix]).mean():5.1f} "
              f"ms/token {1e3 * g.time_s.sum() / g.n_tokens.sum():6.1f}")

print("\n# The wavefront decoder")
for d in sorted(ROOT.glob("wf_*")) if "wf" in PARTS else []:
    df = runs(d)
    if df is None:
        continue
    print(f"{d.name}: {df.example_id.nunique()} prompts")
    for T, dt in df.groupby("T"):
        plain = dt[dt.policy == "plain"].set_index("example_id")
        for (p, e), g in dt.groupby(["policy", "every"]):
            g = g.set_index("example_id")
            ix = g.index.intersection(plain.index)
            sp = plain.time_s[ix].sum() / g.time_s[ix].sum()
            extra = ""
            if p != "plain":
                n = (g.n_tokens - 1).clip(lower=1).sum()
                extra = (f"ticks/token {(g.ticks - T).clip(lower=0).sum() / n:5.2f} predicted {(g.settle_sum - T).clip(lower=0).sum() / n:5.2f} "
                         f"width {g.col_loops.sum() / g.ticks.sum():4.1f} work x{g.col_loops.sum() / (n * T):.2f} "
                         f"decode ms/token {1e3 * g.decode_s.sum() / n:.1f}")
            print(f"  T={T:<3d} {p + '@' + str(e):12s} n={len(g):3d} acc {100 * g.correct.mean():5.1f} same text {100 * g.same.mean():5.1f} "
                  f"speedup {sp:4.2f} ms/token {1e3 * g.time_s.sum() / g.n_tokens.sum():6.1f} {extra}")

print("\n# Plain decoding with K loops against the full-depth wavefront, same prompts (time per token of plain K / of the K=32 run)")


def time_ratio(a, b):
    ix = a.index.intersection(b.index)
    pairs = [np.array([[a.time_s[i], a.n_tokens[i], b.time_s[i], b.n_tokens[i]]]) for i in ix]

    def f(x):
        ta, na, tb, nb = x.sum(0)
        return (ta / na) / (tb / nb)

    lo, hi = boot(pairs, f)
    return f"{f(np.concatenate(pairs)):.2f} [{lo:.2f},{hi:.2f}]"


for d in sorted(ROOT.glob("wf_*T")) if "cross" in PARTS else []:
    full, less = runs(ROOT / d.name[:-1]), runs(d)
    if full is None or less is None:
        continue
    print(d.name)
    for (p, e), g in full.groupby(["policy", "every"]):
        cells = [f"K={K}: {time_ratio(h.set_index('example_id'), g.set_index('example_id'))}" for K, h in less[less.policy == "plain"].groupby("T")]
        print(f"  {p + '@' + str(e):12s} " + "  ".join(cells))
