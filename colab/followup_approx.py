#!/usr/bin/env python3
"""
Approximating Huginn's loop with a small trained network. Same conventions as followup_train.py.

    python followup_approx.py --exp prep --raw RAW --data DATA                    # MMLU, BBH, IFEval -> DATA/data/*.jsonl
    python followup_approx.py --exp apx --arch mlp --tag mlp_a --fp32 ...          # train a jump network
    python followup_approx.py --exp apxeval --ckpts OUT/apx_mlp_a init:blk0 --bench bbh --protocol direct --fp32 ...

A jump network M sees, for every position, the state h_t, the embedding that the model injects at every loop, the loop
index t and a jump size k, and predicts h_{t+k}. Huginn stays frozen. Architectures:
    mlp   per-position residual network (a few percent of the cost of one loop)
    blk   one copy of a recurrent block of Huginn (with its attention and its own cache entries), fine-tuned
    lin   control: one linear map per anchor loop, to the final state (a learned readout adapter)
    ext   control: scalar weights on the last steps per (t, k) (a learned extrapolation)
At inference a schedule mixes real loops and jumps, the same for every token:
    t{n}        n real loops (truncation)                       f{n}     n real loops, then one jump to the end
    s{n}r{r}    n real loops, a jump to loop T-r, r real loops   a{w}k{k} w real loops, then (jump k, 1 real loop) repeated
Training prompts never include a test prompt: GSM8K calibration prompts, SVAMP, synthetic arithmetic, the MMLU dev and
validation questions and a quarter of the examples of the BBH tasks that are not held out. IFEval and five BBH tasks are
never trained on.
"""
from __future__ import annotations

import copy
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import followup_huginn as fh  # noqa: E402
import followup_train as ft  # noqa: E402
import run_experiments as rx  # noqa: E402
from followup_huginn import log  # noqa: E402

HELD_OUT_BBH = ("tracking_shuffled_objects_five_objects", "logical_deduction_five_objects", "navigate",
                "multistep_arithmetic_two", "web_of_lies")
SYS2 = "You are a helpful assistant."
NUMERIC = ("gsm8k", "svamp", "synth_arith")


# ======================================================================================================================
# Data: MMLU, BBH, IFEval next to the harness benchmarks
# ======================================================================================================================

def exp_prep(args):
    """Convert the raw files (hub layout: mmlu/all/*.parquet, bbh/<task>/test-*.parquet, ifeval/*.jsonl)."""
    import pandas as pd

    raw, out = Path(args.raw), Path(args.data) / "data"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("dev", "validation", "test"):
        df = pd.read_parquet(raw / "mmlu" / "all" / f"{split}-00000-of-00001.parquet")
        for i, r in enumerate(df.itertuples()):
            rows.append(dict(id=f"mmlu-{split}-{i:05d}", question=r.question, choices=[str(c) for c in r.choices],
                             answer="ABCD"[int(r.answer)], kind="mc", task=r.subject,
                             split="test" if split == "test" else "train"))
    rx._write_jsonl(rows, out / "mmlu.jsonl")
    n_mmlu = len(rows)
    rows = []
    for p in sorted((raw / "bbh").glob("*/test-*.parquet")):
        task = p.parent.name
        df = pd.read_parquet(p)
        for i, r in enumerate(df.itertuples()):
            ex_id = f"bbh-{task}-{i:03d}"
            u = (rx.stable_hash("bbhsplit:" + ex_id) % 10_000) / 10_000
            rows.append(dict(id=ex_id, question=r.input, answer=str(r.target), kind="short", task=task,
                             split="test" if (task in HELD_OUT_BBH or u >= 0.25) else "train"))
    rx._write_jsonl(rows, out / "bbh.jsonl")
    n_bbh = len(rows)
    rows = []
    for line in open(raw / "ifeval" / "ifeval_input_data.jsonl"):
        r = json.loads(line)
        rows.append(dict(id=f"ifeval-{r['key']}", question=r["prompt"], answer="", kind="free", task="ifeval",
                         split="test", meta=dict(key=r["key"], instruction_id_list=r["instruction_id_list"],
                                                 kwargs=r["kwargs"])))
    rx._write_jsonl(rows, out / "ifeval.jsonl")
    log(f"prep: mmlu {n_mmlu}, bbh {n_bbh}, ifeval {len(rows)} -> {out}")


def load2(data, bench):
    if bench in NUMERIC or bench in ("prosqa", "prontoqa"):
        exs = rx.load_bench(Path(data), bench)
        for e in exs:
            e["kind"], e["task"] = "num", bench
        return exs
    return [json.loads(line) for line in open(Path(data) / "data" / f"{bench}.jsonl")]


def pools(args):
    """(train sources, val). Each source is a list of examples. Sources are sampled uniformly during training."""
    train, val, _ = ft.train_pool(args)
    for e in train + val:
        e.setdefault("kind", "num")
    sources = [train]
    if args.model != "mock":
        val = val[: args.n_val - 2 * (args.n_val // 3)]  # a third of the validation prompts from each source
        for bench in ("mmlu", "bbh"):
            try:
                tr = [e for e in load2(args.data, bench) if e["split"] == "train"]
            except FileNotFoundError:
                log(f"pools: {bench} not prepared, skipped")
                continue
            held = rx.ordered_sample(tr, args.n_val // 3, salt="val")
            ids = {e["id"] for e in held}
            val = val + held
            sources.append([e for e in tr if e["id"] not in ids])
    log("pools: train sources " + ", ".join(str(len(s)) for s in sources) + f"; {len(val)} validation prompts")
    return sources, val


def test_set(args, bench, n):
    if bench == "gsm8k":
        _, _, test = ft.train_pool(args)
        for e in test:
            e["kind"], e["task"] = "num", bench
        return test[:n]
    exs = [e for e in load2(args.data, bench) if e["split"] == "test"]
    if bench in NUMERIC:
        return rx.ordered_sample(exs, n)
    by = {}
    for e in rx.ordered_sample(exs, len(exs)):  # hashed order within each task, tasks interleaved
        by.setdefault(e["task"], []).append(e)
    out, r = [], 0
    while len(out) < min(n, len(exs)):
        for task in sorted(by):
            if r < len(by[task]) and len(out) < n:
                out.append(by[task][r])
        r += 1
    return out


def protocols_of(ex):
    return {"num": ("direct", "cot"), "mc": ("mcq", "cot"), "short": ("direct", "cot"), "free": ("free",)}[ex.get("kind", "num")]


def prompt_ids2(ad, ex, proto):
    kind = ex.get("kind", "num")
    if kind == "num" or ad.name != "huginn":
        return ad.prompt_ids(ex, "cot" if proto == "cot" else "direct")
    q = ex["question"].strip()
    if kind == "mc":
        q += "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", ex["choices"]))
        tail = ("\nThink step by step, then finish with 'The answer is X.', where X is the letter of the correct option."
                if proto == "cot" else "\nRespond with only the letter of the correct option.")
    elif kind == "short":
        tail = ("\nThink step by step, then finish with 'The answer is X.'" if proto == "cot"
                else "\nRespond with only the final answer.")
    else:
        tail = ""
    msgs = [{"role": "system", "content": SYS2}, {"role": "user", "content": q + tail}]
    text = ad.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if proto in ("direct", "mcq"):
        text += "The answer is:"
    return ad.tok.encode(text, add_special_tokens=False)


def train_ids(ad, ex, rng, max_len):
    """A training sequence: a prompt under a random protocol, half of the time followed by a teacher-forced response."""
    proto = rng.choice(protocols_of(ex))
    ids = prompt_ids2(ad, ex, proto)
    if ad.name == "huginn" and rng.random() < 0.5:
        if proto == "cot":
            resp = ex.get("rationale") or f"The answer is {ex['answer']}."
        else:
            resp = f" {ex['answer']}"
        ids = ids + ad.tok.encode(resp, add_special_tokens=False)
    return ids[:max_len]


def norm_short(s):
    s = (s or "").strip().split("\n")[0].strip().lower()
    s = re.sub(r"[()\"'*]", "", s).rstrip(". ").strip()
    return re.sub(r"\s+", " ", s)


def option_ids(ad):
    out = {}
    for c in "ABCD":
        ids = {e[0] for e in (ad.tok.encode(s, add_special_tokens=False) for s in (c, " " + c)) if len(e) == 1}
        out[c] = sorted(ids) or [ad.tok.encode(" " + c, add_special_tokens=False)[-1]]
    return out


def score2(ex, text, proto, first_lp=None, opts=None):
    """(key, correct): key is the normalized answer used for agreement, correct is 1, 0 or -1 (scored elsewhere)."""
    kind = ex.get("kind", "num")
    if kind == "num":
        pred, ok = rx._score(ex, text, "cot" if proto == "cot" else "direct")
        return (None if pred is None else f"{float(pred):.4f}"), int(bool(ok))
    if kind == "free":
        return None, -1
    if proto == "mcq":
        key = max(opts, key=lambda c: max(float(first_lp[i]) for i in opts[c]))
        return key, int(key == ex["answer"])
    if proto == "cot":
        m = re.findall(r"answer is[:\s]*([^\n]*)", text, flags=re.I)
        cand = m[-1] if m else (text.strip().split("\n")[-1] if text.strip() else "")
    else:
        cand = text
    key, gold = norm_short(cand), norm_short(ex["answer"])
    if len(gold) == 1 and gold.isalpha() and re.match(r"^[a-z]($|[^a-z0-9])", key):
        key = key[0]  # "(A) the red ball" -> "a"
    return key, int(key == gold)


def stop_short(text):
    t = text.strip()
    return len(t) > 0 and (text.endswith("\n") or t.endswith("."))


# ======================================================================================================================
# The jump network
# ======================================================================================================================

def _rms(x):
    return x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8


def make_jump(ad, T, arch, hist=0, width=2048, depth=3, t_set=None, blk_src=0, raw=False):
    import torch
    from torch import nn

    d = ad.d
    nc = (T + 1) * (T + 1)

    class Res(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.norm, self.fc1, self.fc2 = nn.LayerNorm(w), nn.Linear(w, w), nn.Linear(w, w)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x):
            return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))

    class JumpNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch, self.hist, self.T = arch, hist, T
            self.final_only, self.max_end = False, T  # set from the training configuration when a checkpoint is loaded
            self.t_set = sorted(t_set) if t_set else None
            self.register_buffer("scale", torch.ones(T + 1, T + 1))  # rms of h_{t+k} - h_t over rms of h_t
            n_in = d * (2 + hist)
            if arch == "ext":
                self.b = nn.Parameter(torch.zeros(nc, max(hist, 1)))
            elif arch == "lin":
                self.maps = nn.ModuleDict({str(t): nn.Linear(n_in, d) for t in self.t_set})
                for m in self.maps.values():
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            elif arch == "mlp":
                self.inp = nn.Linear(n_in, width)
                self.cond = nn.Embedding(nc, width)
                nn.init.normal_(self.cond.weight, std=0.02)
                self.blocks = nn.ModuleList([Res(width) for _ in range(depth)])
                self.norm = nn.LayerNorm(width)
                self.out = nn.Linear(width, d)
                nn.init.zeros_(self.out.weight)
                nn.init.zeros_(self.out.bias)
            elif arch == "blk":
                tr = ad.model.transformer
                self.adapter = copy.deepcopy(tr.adapter).float()
                self.block = copy.deepcopy(tr.core_block[blk_src]).float()
                self.cond = nn.Embedding(nc, d)
                nn.init.zeros_(self.cond.weight)
                self.out = nn.Linear(d, d)  # the block output is not in the format of a state; start from h_t
                nn.init.zeros_(self.out.weight)
                nn.init.zeros_(self.out.bias)
                for p in self.parameters():
                    p.requires_grad_(True)
            else:
                raise ValueError(arch)

        def supports(self, t, k):
            if self.arch == "lin":
                return t in self.t_set and t + k == self.T
            return t + k <= self.max_end and (not self.final_only or t + k == self.T)

        def forward(self, h, e, vs, t, k, freqs=None, cache=None):
            """h: state at loop t, e: injected embedding, both [N, S, d] in float32; vs: the last `hist` steps, newest
            first; t, k: [N]. Returns the predicted state at loop t + k."""
            c = t * (self.T + 1) + k
            if self.arch == "blk":
                x = self.adapter(torch.cat([h, e], -1)) + self.cond(c)[:, None, :]
                idx = torch.tensor(1000 + int(t[0]), dtype=torch.long)  # own cache entries, one set per anchor loop
                y = self.block(x, freqs, idx, None, cache)
                if raw:  # untrained control: the output of the first layer of the transition, taken as the state
                    return y
                return h + self.out(y) * (self.scale[t, k][:, None, None] * _rms(h))
            sc = self.scale[t, k][:, None, None] * _rms(h)
            if self.arch == "ext":
                b = self.b[c]
                return h + sum(b[:, j, None, None] * vs[j] for j in range(len(vs)))
            x = torch.cat([h / _rms(h), e / _rms(e)] + [v / _rms(vs[0]) for v in vs], -1)
            if self.arch == "lin":
                out = torch.zeros_like(h)
                for tv in t.unique().tolist():
                    sel = t == tv
                    out[sel] = self.maps[str(tv)](x[sel])
                return h + out * sc
            z = self.inp(x) + self.cond(c)[:, None, :]
            for blk in self.blocks:
                z = blk(z)
            return h + self.out(self.norm(z)) * sc

        @torch.no_grad()
        def jump(self, states, ctx, t, k, cache):
            """states: the states since the last jump, newest last ([1, S, d], model dtype)."""
            h = states[-1].float()
            vs = [states[-1 - j].float() - states[-2 - j].float() for j in range(self.hist)]
            tt = torch.tensor([t], device=h.device)
            kk = torch.tensor([k], device=h.device)
            return self(h, ctx.emb.float(), vs, tt, kk, ctx.extra.get("freqs"), cache)

    return JumpNet()


def teacher_batch(ad, ids_list, T):
    """Frozen model on a padded batch: (ctx, mask, X [T+1, B, L, d] float32)."""
    import torch

    with torch.no_grad():
        ctx, mask = ft.encode_batch(ad, ids_list)
        h = ft.random_init(ad, ctx, len(ids_list))
        Hs = [h.float()]
        for t in range(T):
            h = ad.step(h, ctx, t, None)
            Hs.append(h.float())
    return ctx, mask, torch.stack(Hs)


def calibrate_scale(ad, model, sources, rng, T, B, max_len, n_batches=3):
    import torch

    num = torch.zeros(T + 1, T + 1, dtype=torch.float64)
    for _ in range(n_batches):
        batch = [train_ids(ad, rng.choice(rng.choice(sources)), rng, max_len) for _ in range(B)]
        _, mask, X = teacher_batch(ad, batch, T)
        w = mask[..., None].float()
        for t in range(T):
            hs = ((X[t] ** 2) * w).sum()
            for k in range(1, T - t + 1):
                num[t, k] += float((((X[t + k] - X[t]) ** 2) * w).sum() / hs) ** 0.5
        del X
    sc = (num / n_batches).float().clamp_min(1e-4)
    sc[num == 0] = 1.0
    model.scale.copy_(sc.to(model.scale.device))


def sample_tk(rng, T, mode, t_min, t_set, roll):
    hi = T - roll
    if t_set:
        t = rng.choice([x for x in t_set if x < hi])
    else:
        t = rng.randrange(t_min, hi)
    if mode == "final":
        return t, hi - t
    u = rng.random()
    if u < 0.35:
        return t, hi - t
    if u < 0.6:
        return t, min(rng.choice((1, 2, 3)), hi - t)
    return t, rng.randint(1, hi - t)


def _nerr(pred, tgt, base, w):
    num = (((pred - tgt) ** 2) * w).sum((1, 2))
    den = (((tgt - base) ** 2) * w).sum((1, 2)) + 1e-4 * ((tgt ** 2) * w).sum((1, 2))
    return num / den


def _kl_all(ad, tgt, pred, ctx, mask):
    import torch

    with torch.no_grad():
        lt = torch.log_softmax(ft.readout_all(ad, tgt.to(ad.dtype), ctx).float(), -1)
    lp = torch.log_softmax(ft.readout_all(ad, pred.to(ad.dtype), ctx).float(), -1)
    return ((lt.exp() * (lt - lp)).sum(-1) * mask).sum() / mask.sum()


def mon_anchors(T):
    return [n for n in (8, 12, 16, 20, 24) if n < T] or [max(2, T // 2)]


def monitor(ad, model, val, T):
    """Prompt pass of the validation prompts. For a finisher schedule the prompt pass is exactly the jump from the true
    state, so these numbers are closed-loop for the first token: error ratio to the final state and KL to the output
    of the full budget, for the jump and for truncation at the same anchor."""
    import torch

    model.eval()
    acc = {}
    for ex in val:
        proto = protocols_of(ex)[0]
        ctx, H = fh.prefill_states(ad, prompt_ids2(ad, ex, proto), rx.example_seed(ex["id"]), T)
        X = torch.stack([h[0] for h in H]).float()
        e = ctx.emb.float()
        lpT = torch.log_softmax(ad.readout(H[T], ctx, None).float(), -1)
        for n in mon_anchors(T):
            for k in sorted({1, T - n}):
                if not model.supports(n, k) or n < model.hist + 1:
                    continue
                vs = [X[n - j][None] - X[n - j - 1][None] for j in range(model.hist)]
                tt, kk = torch.tensor([n], device=X.device), torch.tensor([k], device=X.device)
                with torch.no_grad():
                    pred = model(X[n][None], e, vs, tt, kk, ctx.extra.get("freqs"), None).float()
                tgt = X[n + k][None]
                r = [float((pred - tgt).norm() / (X[n][None] - tgt).norm()),
                     float((pred[:, -1] - tgt[:, -1]).norm() / (X[n][None][:, -1] - tgt[:, -1]).norm())]
                if k == T - n:
                    for s in (pred, X[n][None]):
                        lp = torch.log_softmax(ad.readout(s.to(ad.dtype), ctx, None).float(), -1)
                        r += [float((lpT.exp() * (lpT - lp)).sum()), int(lp.argmax() == lpT.argmax())]
                acc.setdefault((n, "final" if k == T - n and k != 1 else f"k{k}"), []).append(r)
    model.train()
    out = {}
    for (n, kind), v in acc.items():
        a = np.array(v)
        d = dict(rho=float(a[:, 0].mean()), rho_last=float(a[:, 1].mean()))
        if a.shape[1] > 2:
            d.update(kl_jump=float(a[:, 2].mean()), top1_jump=float(a[:, 3].mean()), kl_trunc=float(a[:, 4].mean()),
                     top1_trunc=float(a[:, 5].mean()))
        out[f"{kind}@{n}"] = d
    fin = [v for k_, v in out.items() if "kl_jump" in v]
    out["score"] = float(np.mean([v["kl_jump"] for v in fin])) if fin else float(np.mean([v["rho"] for v in out.values()]))
    return out


def _publish(src, dst, tries=6):
    """Copy a checkpoint from the node to the shared disk (slow, and it fails now and then), atomically."""
    for i in range(tries):
        try:
            part = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, part)
            os.replace(part, dst)
            return True
        except OSError as e:
            log(f"publish {dst.name}: {e!r} (try {i + 1})")
            time.sleep(20)
    return False


def exp_apx(args):
    import torch

    ad = fh.get_adapter(args)
    T = args.T or fh.T_of(args)
    out_dir = Path(args.out) / f"apx_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "DONE").exists() and not args.force:
        log(f"apx[{args.tag}] already done")
        return
    sources, val = pools(args)
    cfg = dict(arch=args.arch, hist=args.hist, width=args.width, depth=args.depth, t_set=args.t_set or None,
               blk_src=args.blk_src)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = make_jump(ad, T, **cfg).to(ad.device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    lr = args.lr_apx or dict(mlp=3e-4, lin=3e-4, ext=1e-2, blk=4e-5)[args.arch]
    groups = [dict(params=params, mult=1.0)]
    if args.arch == "blk":  # the copied weights move slowly, the new conditioning embedding starts at zero
        new = list(model.cond.parameters()) + list(model.out.parameters())
        groups = [dict(params=[p for p in params if all(p is not c for c in new)], mult=1.0), dict(params=new, mult=10.0)]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0 if args.arch in ("ext", "blk") else 0.01)
    B = 1 if ad.name != "huginn" else args.batch
    hist, elapsed0, step, best = [], 0.0, 0, float("inf")
    # Checkpoints stay on the node (the shared disk is slow and has a tight quota). Only small files go to out_dir.
    loc = Path(args.ckpt_dir or os.environ.get("TMPDIR", "/tmp")) / f"apx_ckpt_{args.tag}"
    loc.mkdir(parents=True, exist_ok=True)
    last = loc / "model_last.pt"
    if last.exists() and (loc / "history.json").exists() and (loc / "model.pt").exists() and not args.force:
        model.load_state_dict(torch.load(last, map_location=ad.device))  # resume on the same node
        hj = rx.jload(loc / "history.json")
        hist = hj["history"]
        elapsed0, step = hist[-1]["minutes"] * 60, hist[-1]["step"]
        best = min(h["score"] for h in hist)
        log(f"apx[{args.tag}] resumed at {elapsed0 / 60:.1f} min, step {step}")
    else:
        calibrate_scale(ad, model, sources, rng, T, B, args.max_len)
    rx.jdump(dict(cfg, T=T, tag=args.tag, params=n_par, mode=args.mode, roll=args.roll, lam_out=args.lam_out,
                  lam_roll=args.lam_roll, seed=args.seed, fp32=bool(args.fp32)), out_dir / "config.json")
    log(f"apx[{args.tag}] arch={args.arch} hist={args.hist} mode={args.mode} roll={args.roll}: {n_par / 1e6:.1f}M "
        f"trainable, lr {lr:g}")
    t_start, budget = time.time() - elapsed0, args.minutes * 60
    next_eval = len(hist) / args.n_evals
    t_min = max(args.t_min, args.hist + 1)
    while True:
        frac = (time.time() - t_start) / budget
        if frac >= next_eval or frac >= 1:
            mon = monitor(ad, model, val, T)
            hist.append(dict(step=step, minutes=(time.time() - t_start) / 60, **mon))
            keys = [k_ for k_ in mon if k_.startswith("final@")]
            log(f"apx[{args.tag}] step {step} ({frac:.0%}) score {mon['score']:.4f} | " + " | ".join(
                f"{k_}: rho {mon[k_]['rho']:.3f}/{mon[k_]['rho_last']:.3f} kl {mon[k_]['kl_jump']:.4f} vs "
                f"{mon[k_]['kl_trunc']:.4f} top1 {mon[k_]['top1_jump']:.2f} vs {mon[k_]['top1_trunc']:.2f}" for k_ in keys))
            sd = {k_: v.detach().cpu() for k_, v in model.state_dict().items()}
            if mon["score"] < best or not (loc / "model.pt").exists():
                best = min(best, mon["score"])
                torch.save(sd, loc / "model.pt")
            torch.save(sd, last)
            rx.jdump(dict(history=hist, params=n_par), loc / "history.json")
            rx.jdump(dict(history=hist, params=n_par), out_dir / "history.json")
            next_eval += 1.0 / args.n_evals
            if frac >= 1:
                break
        batch = [train_ids(ad, rng.choice(rng.choice(sources)), rng, args.max_len) for _ in range(B)]
        ctx, mask, X = teacher_batch(ad, batch, T)
        E = ctx.emb.float()
        freqs = ctx.extra.get("freqs")
        for _ in range(args.grad_steps):
            bi, ti, ki = [], [], []
            for b in range(B):
                for _a in range(args.anchors_per_prompt):
                    t, k = sample_tk(rng, T, args.mode, t_min, args.t_set, args.roll)
                    bi.append(b)
                    ti.append(t)
                    ki.append(k)
            bi_t = torch.tensor(bi, device=ad.device)
            ti_t = torch.tensor(ti, device=ad.device)
            ki_t = torch.tensor(ki, device=ad.device)
            hh, tgt = X[ti_t, bi_t], X[ti_t + ki_t, bi_t]
            vs = [X[ti_t - j, bi_t] - X[ti_t - j - 1, bi_t] for j in range(args.hist)]
            mk = mask[bi_t]
            w = mk[..., None].float()
            for g in opt.param_groups:
                g["lr"] = ft.cosine_lr(min(frac, 1.0), lr) * g["mult"]
            pred = model(hh, E[bi_t], vs, ti_t, ki_t, freqs, None).float()
            loss = _nerr(pred, tgt, hh, w).mean()
            stats = dict(state=float(loss.detach()))
            n_o = min(args.n_out, len(bi))
            sub = rx.Ctx(emb=ctx.emb[bi_t[:n_o]], extra=ctx.extra, S=ctx.S, start=0)
            if args.lam_out > 0:
                kl = _kl_all(ad, tgt[:n_o], pred[:n_o], sub, mk[:n_o])
                stats["kl"] = float(kl.detach())
                loss = loss + args.lam_out * kl
            if args.roll > 0:  # real loops after the jump, through the frozen model
                s = pred[:n_o].to(ad.dtype)
                for r in range(args.roll):
                    s = ad.step(s, sub, ti[0] + ki[0] + r, None)
                tgt_r = X[ti_t[:n_o] + ki_t[:n_o] + args.roll, bi_t[:n_o]]
                lr_state = _nerr(s.float(), tgt_r, hh[:n_o], w[:n_o]).mean()
                lr_kl = _kl_all(ad, tgt_r, s.float(), sub, mk[:n_o])
                stats.update(roll_state=float(lr_state.detach()), roll_kl=float(lr_kl.detach()))
                loss = loss + args.lam_roll * (lr_state + lr_kl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"apx[{args.tag}] step {step} " + " ".join(f"{k_}={v:.4f}" for k_, v in stats.items())
                    + f" lr={opt.param_groups[0]['lr']:.2e} {(time.time() - t_start - elapsed0) / max(1, step):.2f}s/step")
        del X
    last.unlink(missing_ok=True)
    if args.publish:
        if not _publish(loc / "model.pt", out_dir / "model.pt"):
            raise RuntimeError("could not publish the best checkpoint")
    rx.jdump(dict(host=os.uname().nodename, path=str(loc / "model.pt")), out_dir / "local.json")
    log(f"apx[{args.tag}] best score {best:.4f} after {step} steps")
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ======================================================================================================================
# Schedules and generation
# ======================================================================================================================

def parse_sched(name, T):
    """-> list of ("r", n) real loops and ("j", k) jumps over the logical loops, or None if the name does not fit T."""
    m = re.fullmatch(r"[tL](\d+)", name)
    if m:
        return [("r", int(m.group(1)))] if int(m.group(1)) <= T else None
    m = re.fullmatch(r"f(\d+)", name)
    if m:
        n = int(m.group(1))
        return [("r", n), ("j", T - n)] if 0 < n < T else None
    m = re.fullmatch(r"s(\d+)r(\d+)", name)
    if m:
        n, r = int(m.group(1)), int(m.group(2))
        return [("r", n), ("j", T - r - n), ("r", r)] if n + r < T and n > 0 else None
    m = re.fullmatch(r"a(\d+)k(\d+)", name)
    if m:
        w, k = int(m.group(1)), int(m.group(2))
        if w <= 0 or w + k + 1 > T:
            return None
        ops, t = [("r", w)], w
        while t + k + 1 <= T:
            ops += [("j", k), ("r", 1)]
            t += k + 1
        if t < T:
            ops.append(("r", T - t))
        return ops
    raise ValueError(f"unknown schedule {name}")


def sched_ok(ops, M):
    t = 0
    for i, (op, n) in enumerate(ops):
        if op == "j":
            if i == 0 or ops[i - 1][0] != "r" or ops[i - 1][1] < max(1, M.hist) or not M.supports(t, n):
                return False
        t += n
    return True


def sched_cost(ops):
    return sum(n for op, n in ops if op == "r"), sum(1 for op, _ in ops if op == "j")


def gen_sched(ad, M, ops, ids, seed, max_new, stop_fn=None):
    """Greedy cached decoding in which every token follows the same schedule of real loops and jumps."""
    import torch

    ids = list(ids)
    out = dict(tokens=[], first_lp=None)
    rx._sync(ad)
    t0 = time.perf_counter()
    cache = ad.new_cache(len(ids) + max_new + 2)
    with torch.inference_mode():
        for i in range(max_new + 1):
            chunk, start = (ids, 0) if i == 0 else ([ids[-1]], len(ids) - 1)
            ctx = ad.encode(chunk, cache, start)
            h = ad.init_state(ctx, seed, start)
            t, states = 0, [h]
            for op, n in ops:
                if op == "r":
                    for _ in range(n):
                        h = ad.step(h, ctx, t, cache)
                        t += 1
                        states = (states + [h])[-4:]
                else:
                    h = M.jump(states, ctx, t, n, cache).to(ad.dtype)
                    t += n
                    states = [h]
            logits = ad.readout(h, ctx, cache)
            if cache is not None:
                cache.advance()
            if i == 0:
                out["first_lp"] = torch.log_softmax(logits.float(), -1)
            if i == max_new:
                break
            nxt = int(torch.argmax(logits).item())
            out["tokens"].append(nxt)
            ids.append(nxt)
            if nxt in ad.stop_ids or (stop_fn is not None and stop_fn(ad.decode(out["tokens"]))):
                break
    rx._sync(ad)
    out["time_s"] = time.perf_counter() - t0
    out["text"] = ad.decode([t_ for t_ in out["tokens"] if t_ not in ad.stop_ids])
    return out


def load_jump(ad, T, spec):
    """spec: a training output dir, or 'init:blk<i>' for an untrained copy of recurrent block i (partial transition)."""
    import torch

    if spec.startswith("init:blk"):
        M = make_jump(ad, T, "blk", blk_src=int(spec[8:]), raw=True).to(ad.device).eval()
        return spec.replace(":", "_"), M
    p = Path(spec)
    cfg = rx.jload(p / "config.json")
    M = make_jump(ad, T, cfg["arch"], cfg["hist"], cfg["width"], cfg["depth"], cfg["t_set"], cfg["blk_src"])
    w = p / "model.pt" if (p / "model.pt").exists() else Path(rx.jload(p / "local.json")["path"])
    M.load_state_dict(torch.load(w, map_location="cpu"))
    M.final_only = cfg.get("mode") == "final"  # trained only to jump to the end
    M.max_end = T - int(cfg.get("roll") or 0)  # trained with real loops after the jump: it never lands past T - roll
    return cfg["tag"], M.to(ad.device).eval()


def default_scheds(T):
    f = max(1, T // 32)
    names = [f"f{8 * f}", f"f{12 * f}", f"f{16 * f}", f"f{20 * f}", f"f{24 * f}",
             f"s{6 * f}r2", f"s{10 * f}r2", f"s{14 * f}r2", f"s{18 * f}r2", f"s{12 * f}r4",
             f"a{4 * f}k1", f"a{4 * f}k3", f"a{8 * f}k3"]
    return names


def exp_apxeval(args):
    import torch

    ad = fh.get_adapter(args)
    T = args.T or fh.T_of(args)
    models = dict(load_jump(ad, T, s) for s in args.ckpts)
    mods = None
    if args.lora:  # the distilled low-rank adapter of the earlier experiment, as a trained baseline ("L<n>")
        mods = ft.install_lora(ad, args.rank, args.rank)
        ft.lora_load(mods, torch.load(args.lora, map_location="cpu"))
        ft.lora_on(mods, False)
    proto, bench = args.protocol, args.bench
    st = fh.stage_dir(args, f"apxeval_{bench}_{proto}")
    exs = fh.shard(test_set(args, bench, args.n), args)
    truncs = [f"t{n}" for n in args.budgets if n < T]
    configs = [("base", f"t{T}")] + [("base", s) for s in truncs]
    if mods is not None:
        configs += [("lora", f"L{n}") for n in args.lora_budgets if n <= T]
    for name, M in models.items():
        for s in (args.scheds or default_scheds(T)):
            ops = parse_sched(s, T)
            if ops is not None and sched_ok(ops, M):
                configs.append((name, s))
    log(f"apxeval[{bench}/{proto}] {len(exs)} prompts, {len(configs)} configs: " + " ".join(f"{m}:{s}" for m, s in configs))
    opts = option_ids(ad) if proto == "mcq" else None
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        kind = ex.get("kind", "num")
        ids = prompt_ids2(ad, ex, proto)
        seed = rx.example_seed(ex["id"])
        if proto == "mcq":
            max_new, stop = 0, None
        elif proto == "direct":
            max_new, stop = (12, ad.answer_complete) if kind == "num" else (args.max_new_direct, stop_short)
        else:
            max_new, stop = args.max_new, None
        rows, ref = [], None
        for name, s in configs:
            ops = parse_sched(s, T)
            if mods is not None:
                ft.lora_on(mods, name == "lora")
            g = gen_sched(ad, models.get(name), ops, ids, seed, max_new, stop)
            key, ok = score2(ex, g["text"], proto, g["first_lp"], opts)
            if ref is None:
                ref = dict(g, key=key)
            lcp = 0
            for a, b in zip(g["tokens"], ref["tokens"]):
                if a != b:
                    break
                lcp += 1
            real, mc = sched_cost(ops)
            lr, lp = ref["first_lp"], g["first_lp"]
            rows.append(dict(example_id=ex["id"], bench=bench, task=ex.get("task", bench), protocol=proto, model=name,
                             sched=s, real_loops=real, m_calls=mc, pred=key, correct=ok,
                             agree_ref=int(key == ref["key"]), same_text=int(g["text"] == ref["text"]), lcp=lcp,
                             n_tokens=len(g["tokens"]), ref_tokens=len(ref["tokens"]), time_s=g["time_s"],
                             kl_first=float((lr.exp() * (lr - lp)).sum()), top1_first=int(lp.argmax() == lr.argmax()),
                             text=g["text"]))
        if mods is not None:
            ft.lora_on(mods, False)
        st.add("runs", rows)
        st.example_done(ex["id"], flush_every=2)
        if n_done % 5 == 0:
            log(f"apxeval[{bench}/{proto}] {n_done + 1}/{len(exs)}")
    st.finish({})


def build_parser():
    ap = ft.build_parser()
    for a in ap._actions:
        if a.dest == "protocol":
            a.choices = ["direct", "cot", "mcq", "free"]
        if a.dest == "arch":
            a.choices = ["lin", "diag", "mlp", "tfm", "ext", "blk"]
        if a.dest == "max_len":
            a.default = 288
    ap.add_argument("--raw", default=None, help="prep: directory with the raw benchmark files")
    ap.add_argument("--hist", type=int, default=0, help="number of past steps the network sees")
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--blk-src", type=int, default=0)
    ap.add_argument("--t-set", type=int, nargs="*", default=[], help="train only at these anchor loops")
    ap.add_argument("--t-min", type=int, default=3)
    ap.add_argument("--mode", default="multi", choices=["multi", "final"])
    ap.add_argument("--roll", type=int, default=0, help="real loops after the jump during training")
    ap.add_argument("--lam-roll", type=float, default=1.0)
    ap.add_argument("--n-out", type=int, default=4, help="samples per step that get the output and roll-out terms")
    ap.add_argument("--lr-apx", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-dir", default=None, help="node-local directory for checkpoints (default: TMPDIR)")
    ap.add_argument("--publish", action="store_true", help="also copy the best checkpoint to the output directory")
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--scheds", nargs="*", default=[])
    ap.add_argument("--lora-budgets", type=int, nargs="*", default=[8, 16])
    ap.add_argument("--max-new-direct", type=int, default=16)
    return ap


if __name__ == "__main__":
    fh.main(extra_exps=dict(prep=exp_prep, apx=exp_apx, apxeval=exp_apxeval), parser=build_parser())
