"""Tables of the wavefront evaluation suite. usage: suite.py <results dir> <harness data dir> [acc|fair|time|settle|width ...]

acc     accuracy of plain decoding with fewer loops and of adaptive exit, paired with full depth on the same prompts
fair    smallest loop count that keeps accuracy, and the wavefront's speedup against it
time    the decoder at full depth: identical text, ticks per token, speedup (each run alone on its GPU)
settle  settling loops
width   step time against the number of columns, and the implied speedup when several prompts share the GPU"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
PARTS = sys.argv[3:] or ["acc", "time", "fair", "settle", "width"]
RNG = np.random.default_rng(0)
NAMES = dict(hug="Huginn", rll="Llama", o14="Ouro-1.4B", o26="Ouro-2.6B", o26t="Ouro-Think", dor="Dory2.0", dorL="Dory2.0-8k")
FULL = dict(hug=32, rll=32, o14=4, o26=4, o26t=4, dor=4, dorL=4)
CAP = dict(o26t=2048, dor=2048, dorL=8192)  # tokens per answer, 512 for the others
BENCH = ["gsm8k", "svamp", "bbh", "mmlu", "ifeval"]
BEST = dict(hug=("restart", 2), rll=("restart", 2), o14=("restart", 1), o26=("restart", 1), o26t=("restart", 1), dor=("draft", 1), dorL=("draft", 1))
COST = dict.fromkeys(("dor", "dorL"), lambda k: 28 + 24 * k)  # layers per token at k loops; Dory2.0 has 28 layers outside its loops
MARGIN = 0.02  # accuracy loss that still counts as "keeps accuracy"


def runs(kind, bench, tag):
    fs = glob.glob(str(ROOT / f"{kind}_{bench}_{'free' if bench == 'ifeval' else 'cot'}_{tag}" / "*" / "runs-part*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


def ci(x, n=2000):
    x = np.asarray(x, float)
    m = x[RNG.integers(len(x), size=(n, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def ratio(ta, na, tb, nb, n=2000):
    """(sum ta / sum na) / (sum tb / sum nb) with a bootstrap over prompts."""
    a = np.stack([np.asarray(v, float) for v in (ta, na, tb, nb)], 1)
    s = a[RNG.integers(len(a), size=(n, len(a)))].sum(1)
    f = lambda v: (v[..., 0] / v[..., 1]) / (v[..., 2] / v[..., 3])  # noqa: E731
    return float(f(a.sum(0))), *np.percentile(f(s), [2.5, 97.5])


def ifeval_scores(df):
    import types
    for m in ("followup_approx", "followup_flow"):
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.path.insert(0, str(Path(__file__).parent))
    import bench as bm
    ex = {r["id"]: r for r in map(json.loads, open(DATA / "data" / "ifeval.jsonl"))}
    df["correct"] = [int(all(bm.ifeval(ex[i], t))) for i, t in zip(df.example_id, df.text, strict=True)]
    return df


def closed(tag, bench):
    """One row per prompt and configuration: loop count K, or exit threshold."""
    out = []
    for t in (tag, tag + "x"):
        d = runs("closed", bench, t)
        if d is not None:
            out.append(d)
    if not out:
        return None
    d = pd.concat(out, ignore_index=True)
    if bench == "ifeval":
        d = ifeval_scores(d)
    d["cfg"] = np.where(d.kind == "fixed", d["T"].astype(str), "exit " + d.eps.astype(str))
    return d.drop_duplicates(["example_id", "cfg"], keep="last")


ACC = {}


def acc_tables(show=True):
    for tag in NAMES:
        for bench in BENCH:
            d = closed(tag, bench)
            if d is None:
                continue
            w = d.pivot(index="example_id", columns="cfg", values="correct")
            full = str(FULL[tag])
            if full not in w:
                continue
            fixed = sorted([c for c in w if not c.startswith("exit")], key=int)
            rows = []
            for c in fixed + sorted(c for c in w if c.startswith("exit")):
                p = w[[c, full]].dropna() if c != full else w[[c]].dropna()
                diff = (p[c] - p[full]) if c != full else p[c] * 0
                g = d[d.cfg == c]
                m, lo, hi = ci(diff) if len(p) else (np.nan,) * 3
                rows.append((c, len(p), 100 * p[c].mean(), 100 * m, 100 * lo, 100 * hi, g.mean_loops.mean(), g.n_tokens.mean(), (g.n_tokens >= CAP.get(tag, 512)).mean()))
            ACC[tag, bench] = {r[0]: r for r in rows}
            if show:
                print(f"\n{NAMES[tag]} {bench}: full depth {full} loops, accuracy {ACC[tag, bench][full][2]:.1f} on {ACC[tag, bench][full][1]} prompts")
                for c, n, a, m, lo, hi, ml, nt, cap in rows:
                    print(f"  {c:12s} n={n:4d} loops {ml:5.1f} acc {a:5.1f} vs full {m:+5.1f} [{lo:+.1f},{hi:+.1f}] tokens {nt:4.0f} hit cap {100 * cap:.0f}%")


def pooled():
    """Per model: all benchmarks together (each prompt counts once)."""
    print("\n## All benchmarks pooled (paired difference to full depth, points)")
    for tag in NAMES:
        parts = {}
        for bench in BENCH:
            d = closed(tag, bench)
            if d is None:
                continue
            w = d.pivot(index="example_id", columns="cfg", values="correct")
            if str(FULL[tag]) in w:
                for c in w:
                    parts.setdefault(c, []).append((w[c] - w[str(FULL[tag])]).dropna())
        print(NAMES[tag], " | ".join(f"{c}: {100 * m:+.1f} [{100 * lo:+.1f},{100 * hi:+.1f}]" for c, (m, lo, hi) in
                                      ((c, ci(np.concatenate(v))) for c, v in sorted(parts.items(), key=lambda x: (x[0][0] == "e", x[0].zfill(9)))
                                       if c != str(FULL[tag]))))


def dec(g, T):
    return np.maximum(g.ticks - T, 0).sum() / np.maximum(g.n_tokens - 1, 1).sum()


def time_tables():
    for suffix, title in (("", "32-bit, greedy, full depth"), ("B", "16-bit, greedy, full depth"), ("S", "32-bit, sampling"), ("K", "32-bit, other loop counts")):
        print(f"\n## {title}")
        for tag in NAMES:
            for bench in BENCH:
                d = runs("wf", bench, tag + suffix)
                if d is None:
                    continue
                d = d.drop_duplicates(["example_id", "T", "temp", "policy", "every"], keep="last")
                for (T, temp), x in d.groupby(["T", "temp"]):
                    pl = x[x.policy == "plain"].set_index("example_id")
                    print(f"{NAMES[tag]:9s} {bench:6s} K={T:<2d} temp={temp} n={len(pl):2d} plain {1e3 * pl.time_s.sum() / pl.n_tokens.sum():6.1f} ms/token ({pl.gpu.iloc[0][7:18]})")
                    for (p, e), g in x[x.policy != "plain"].groupby(["policy", "every"]):
                        g = g.set_index("example_id")
                        ix = g.index.intersection(pl.index)
                        s = ratio(pl.time_s[ix], pl.n_tokens[ix], g.time_s[ix], g.n_tokens[ix])
                        n = np.maximum(g.n_tokens - 1, 1).sum()
                        print(f"    {p + '@' + str(e):10s} same text {100 * g.same.mean():5.1f}% speedup {s[0]:.2f} [{s[1]:.2f},{s[2]:.2f}] ticks/token {dec(g, T):5.2f} "
                              f"settling {np.maximum(g.settle_sum - T, 0).sum() / n:5.2f} width {g.col_loops.sum() / g.ticks.sum():4.1f} extra work x{g.col_loops.sum() / (n * T):.2f}")


def fair():
    print(f"\n## Against the fewest loops that keep accuracy (largest loss still inside the interval below {100 * MARGIN:.0f} points, or point estimate below it)")
    for tag in NAMES:
        full = FULL[tag]
        for bench in BENCH:
            a, d = ACC.get((tag, bench)), runs("wf", bench, "dor" if tag == "dorL" else tag)
            if a is None:
                continue
            ks = sorted((int(c) for c in a if not c.startswith("exit") and int(c) <= full))
            strict = next(k for k in ks if k == full or all(a[str(j)][4] > -100 * MARGIN for j in ks if j >= k and j < full))
            loose = next(k for k in ks if k == full or all(a[str(j)][3] > -100 * MARGIN for j in ks if j >= k and j < full))
            line = f"{NAMES[tag]:9s} {bench:6s} smallest K: proven {strict}, point estimate {loose}"
            if d is not None:
                p, e = BEST[tag]
                x = d[(d["T"] == full) & (d.temp == 0)]
                pl, g = (y.drop_duplicates("example_id").set_index("example_id") for y in (x[x.policy == "plain"], x[(x.policy == p) & (x.every == e)]))
                ix = g.index.intersection(pl.index)
                s = ratio(pl.time_s[ix], pl.n_tokens[ix], g.time_s[ix], g.n_tokens[ix])
                f = lambda k: COST.get(tag, lambda n: n)(k) / COST.get(tag, lambda n: n)(full)  # noqa: E731,B023
                line += f" | wavefront at K={full}: {s[0]:.2f}x vs plain K={full}, about {s[0] * f(strict):.2f}x vs plain K={strict}, {s[0] * f(loose):.2f}x vs plain K={loose} (plain time taken as proportional to the layers run)"
            print(line)


def settle():
    print("\n## Settling loops from the decoder runs (tokens after the first)")
    for tag in NAMES:
        for suffix in ("", "K", "S"):
            for bench in BENCH:
                by = {}
                for f in glob.glob(str(ROOT / f"wf_{bench}_{'free' if bench == 'ifeval' else 'cot'}_{tag}{suffix}" / "*" / "*.npz")):
                    T, temp = re.search(r"_T(\d+)_t([\d.]+)\.npz$", f).groups()
                    r = np.load(f)["rec"][1:, 0]
                    if len(r):
                        bad = r != r[:, -1:]
                        by.setdefault((int(T), float(temp)), []).append(np.where(bad.any(1), r.shape[1] - np.argmax(bad[:, ::-1], 1), 0) + 1)
                for (T, temp), v in sorted(by.items()):
                    m = [ (x.sum(), len(x)) for x in v]
                    a = np.array(m, float)
                    b = a[RNG.integers(len(a), size=(1000, len(a)))].sum(1)
                    lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
                    x = np.concatenate(v)
                    print(f"{NAMES[tag]:9s} {bench:6s} K={T:<2d} temp={temp} prompts {len(v):2d} mean {x.mean():.2f} [{lo:.2f},{hi:.2f}] median {np.median(x):.0f} p90 {np.percentile(x, 90):.0f} settled at loop 1: {100 * (x == 1).mean():.0f}%")


def width():
    print("\n## Step time against the number of columns; implied decode speedup when B prompts share the GPU")
    for f in sorted(glob.glob(str(ROOT / "width_*" / "*" / "runs-part*.parquet"))):
        d = pd.read_parquet(f).sort_values("rows")
        tag = f.split("/width_")[1].split("/")[0]
        T, key = int(d["T"].iloc[0]), tag.rstrip("b")
        x = runs("wf", "gsm8k", key)
        line = f"{tag:5s} {d.gpu.iloc[0]} block ms: " + " ".join(f"{int(r)}:{1e3 * t:.1f}" for r, t in zip(d.rows, d.block_s))
        if x is not None:
            p, e = BEST[key]
            g = x[(x.policy == p) & (x.every == e) & (x["T"] == T) & (x.temp == 0)]
            s, w = dec(g, T), g.col_loops.sum() / g.ticks.sum()
            bt, rt = (lambda n, c=c: float(np.interp(n, d.rows, d[c])) for c in ("block_s", "readout_s"))
            top = d.rows.max()
            line += " | speedup by B: " + " ".join(f"{B}:{(T * bt(B) + rt(B)) / (s * (bt(B * w) + rt(B * w / e) / 1)):.2f}" for B in (1, 2, 4, 8, 16, 32, 64) if B * w <= top)
        print(line)


if "acc" in PARTS or "fair" in PARTS:
    acc_tables("acc" in PARTS)
if "acc" in PARTS:
    pooled()
for k, f in (("fair", fair), ("time", time_tables), ("settle", settle), ("width", width)):
    if k in PARTS:
        f()
