"""E0: instrumentation audit table; accuracy as a function of the recurrence budget (table + figure)."""
import json

import numpy as np
import pandas as pd

from common import *

N = Numbers("setup")
plt = plt_setup()

# ---------------------------------------------------------------- instrumentation audit (E0)
rows = []
for u in UNITS:
    s = json.load(open(RAW / "main" / u / "E0_sanity" / "summary.json"))
    if u.startswith("codi"):
        rows.append([NAME[u], s["n"], "n/a", "n/a", "n/a", "n/a",
                     f"{100 * s['repeat_identical_rate']:.0f}\\%", f"{100 * s['oracle_block_same_answer_rate']:.0f}\\%",
                     f(s["oracle_block_max_residual"], 3)])
    else:
        rows.append([NAME[u], s["n"], f(s["replay_max_abs_logit_diff"], 3), f(s["uninstr_max_abs_logit_diff"], 3),
                     f"{100 * s['uninstr_top1_agree_rate']:.0f}\\%",
                     "n/a" if s["oracle_jump_first_logit_diff"] is None else f(s["oracle_jump_first_logit_diff"], 3),
                     "n/a", "n/a", "n/a"])
    N.add(f"Ezero{SHORT[u]}N", s["n"])
write_table("e0_audit", tabular(
    "lrrrrrrrr",
    ["Model", "$n$", "Replay", "Native", "Top token", "Exact jump", "Repeat", "Exact block", "Block resid."], rows))
s = json.load(open(RAW / "main" / "huginn" / "E0_sanity" / "summary.json"))
N.add("EzeroHugUninstr", f(s["uninstr_max_abs_logit_diff"], 3))
N.add("EzeroHugSeedAgree", f"{100 * s['seed_agree_rate']:.1f}")
N.add("EzeroDoryUninstr", f(json.load(open(RAW / "main" / "dory" / "E0_sanity" / "summary.json"))["uninstr_max_abs_logit_diff"], 3))
N.add("EzeroCodiResid", f(json.load(open(RAW / "main" / "codi_prosqa" / "E0_sanity" / "summary.json"))["oracle_block_max_residual"], 3))
ut = json.load(open(RAW / "unit_tests" / "geometry_unit_tests.json"))
N.add("UnitTestsN", len(ut["checks"]))
assert ut["all_passed"]

# ---------------------------------------------------------------- accuracy by budget
acc_rows, curves = [], {}
for u in UNITS:
    a = table(u, "E1_capture", "acc")
    if u == "huginn":
        a = pd.concat([a, table(u, "E1_cot", "acc")], ignore_index=True)
    a["correct"] = a["correct"].astype(float)
    native = CELL[u][2]
    for (b, p), g in a.groupby(["benchmark", "protocol"], sort=False):
        ref = g[g["T"] == native].set_index("example_id")["correct"]
        for T, gg in g.groupby("T"):
            e = boot_mean(gg["correct"].values)
            cur = gg.set_index("example_id")["correct"]
            d = boot_mean((cur - ref.reindex(cur.index)).values)
            proto = {"direct": "direct", "cot": "chain of thought", "native": "native"}[p]
            acc_rows.append(dict(unit=u, bench=b, proto=proto, T=int(T), n=len(gg), acc=e, delta=d, native=T == native))
            curves.setdefault((u, b, proto), []).append((int(T), e))
            key = f"Acc{SHORT[u]}{ {'gsm8k': 'Gsm', 'svamp': 'Svamp', 'synth_arith': 'Synth', 'prosqa': '', 'prontoqa': ''}[b]}" \
                  f"{ {'direct': 'Direct', 'chain of thought': 'Cot', 'native': ''}[proto]}T{W[int(T)]}"
            N.add(key, ci(e, 1, 100))
body = []
last = None
for r in acc_rows:
    head = f"{NAME[r['unit']]} & {BENCH[r['bench']]} & {r['proto']}"
    if head != last and last is not None:
        body.append("\\addlinespace")
    body.append([NAME[r["unit"]] if head != last else "", BENCH[r["bench"]] if head != last else "",
                 {"native": "direct"}.get(r["proto"], r["proto"]) if head != last else "", f"{r['T']}" + ("$^\\star$" if r["native"] else ""), r["n"],
                 ci(r["acc"], 1, 100), "reference" if r["native"] else ci(r["delta"], 1, 100)])
    last = head
(TAB / "accuracy_budget.tex").write_text(
    "{\\small\\setlength{\\tabcolsep}{4.5pt}\n\\begin{longtable}{lllrrrr}\n\\caption{Task accuracy as a function of the recurrence budget $T$ (number of loops for "
    "the recurrent-depth models, number of latent thoughts for CODI). Accuracy is in percent with a 95\\% bootstrap "
    "interval over prompts. The last column is the paired difference to the native budget (marked $^\\star$) in "
    "percentage points (pp). Budgets above the native one are outside the operating regime the models were "
    "evaluated at by their authors.}\\label{tab:accuracy}\\\\\n"
    "\\toprule\nModel & Benchmark & Protocol & $T$ & $n$ & Accuracy (\\%) & $\\Delta$ to native (pp) \\\\\n\\midrule\n\\endfirsthead\n"
    "\\toprule\nModel & Benchmark & Protocol & $T$ & $n$ & Accuracy (\\%) & $\\Delta$ to native (pp) \\\\\n\\midrule\n\\endhead\n"
    + "\n".join(r if isinstance(r, str) else " & ".join(str(x) for x in r) + " \\\\" for r in body)
    + "\n\\bottomrule\n\\end{longtable}\n}\n")
print("wrote table accuracy_budget")

fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95), sharey=False)
panels = [("huginn", [("gsm8k", "chain of thought", C_LIN, "o", "GSM8K, chain of thought"),
                      ("gsm8k", "direct", C_PERSIST, "s", "GSM8K, direct"),
                      ("svamp", "direct", C_QUAD, "^", "SVAMP, direct")]),
          ("ouro", [("gsm8k", "direct", C_PERSIST, "s", "GSM8K, direct"),
                    ("synth_arith", "direct", C_CALIB, "D", "Synthetic, direct")]),
          ("dory", [("gsm8k", "direct", C_PERSIST, "s", "GSM8K, direct"),
                    ("synth_arith", "direct", C_CALIB, "D", "Synthetic, direct")]),
          ("codi", [("prontoqa", "native", C_LIN, "o", "PrOntoQA"), ("prosqa", "native", C_QUAD, "^", "ProsQA")])]
for ax, (u, series) in zip(axes, panels):
    for b, proto, col, mk, lab in series:
        uu = u if u != "codi" else f"codi_{b}"
        pts = sorted(curves[(uu, b, proto)])
        x = [p[0] for p in pts]
        y = np.array([[100 * v for v in p[1]] for p in pts])
        ax.fill_between(x, y[:, 1], y[:, 2], color=col, alpha=0.15, lw=0)
        ax.plot(x, y[:, 0], marker=mk, color=col, label=lab, ms=3.5, lw=1.3)
    nat = CELL[u if u != "codi" else "codi_prosqa"][2]
    ax.axvline(nat, color=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.set_title("CODI" if u == "codi" else NAME[u])
    ax.set_xlabel("budget $T$")
    ax.set_ylim(0, 100 if u == "codi" else None)
    ax.legend(loc="lower right" if u == "codi" else "upper left", fontsize=5.6, handlelength=1.3, borderaxespad=0.2)
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * (1.0 if u == "codi" else 1.45))
axes[0].set_ylabel("accuracy (%)")
fig.tight_layout(w_pad=0.6)
save(fig, "fig_accuracy_budget")
N.write()
