#!/usr/bin/env python3
"""
Training follow-ups on Huginn (Q22, Q23 of the manuscript). Same conventions as followup_huginn.py.

    python followup_train.py --exp q22 --arch tfm --target k1 --tag tfm_k1 ...       # learned next-state predictor
    python followup_train.py --exp q23 --arm distill --kd 4 --tag d4 ...             # distill kd transitions into one
    python followup_train.py --exp q23 --arm turn --lam-turn 1 --tag turn1 ...       # penalize turning
    python followup_train.py --exp q23eval --lora OUT/q23_d4/lora.pt --tag d4 --configs teacher@8 student@8 ...

Training prompts never include a GSM8K test-split prompt: GSM8K calibration prompts, SVAMP and freshly generated
synthetic arithmetic are used for training, GSM8K development prompts for validation, GSM8K test prompts for the
reported numbers. Huginn stays frozen in 16-bit; Q23 trains low-rank adapters (kept in 32-bit) on the recurrent block.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import followup_huginn as fh  # noqa: E402
import run_experiments as rx  # noqa: E402
from followup_huginn import log  # noqa: E402

PAD = 65509


# ======================================================================================================================
# Data and batched teacher
# ======================================================================================================================

def train_pool(args):
    """(train, val, test) example lists. Test = GSM8K test split within the first n_pool prompts of the hashed order."""
    data = Path(args.data)
    gs = rx.load_bench(data, "gsm8k")
    raw = data / "data" / "raw" / "gsm8k_test.jsonl"
    if raw.exists():  # gold rationales, used only as teacher-forced text for Q23 training sequences
        rat = [json.loads(line)["answer"] for line in open(raw)]
        for e in gs:
            i = int(e["id"].split("-")[1])
            body = re.sub(r"<<[^>]*>>", "", rat[i].split("####")[0]).strip()
            e["rationale"] = body + f"\nThe answer is {e['answer']}."
    train = [e for e in gs if e["split"] == "calib"]
    val = rx.ordered_sample([e for e in gs if e["split"] == "dev"], args.n_val)
    test = [e for e in rx.ordered_sample(gs, args.n_pool) if e["split"] == "test"]
    if args.model != "mock":
        try:
            train += rx.load_bench(data, "svamp")
        except FileNotFoundError:
            pass
    syn = rx._synth_arith(n_per_level=args.synth_per_level, seed=11)
    for e in syn:
        e["id"] = "train-" + e["id"]
        e["split"] = "train"
    train += syn
    return train, val, test


def seq_ids(ad, ex, rng, with_response, max_len):
    proto = "cot" if rng.random() < 0.5 else "direct"
    ids = ad.prompt_ids(ex, proto)
    if with_response and ad.name == "huginn":
        if proto == "cot":
            resp = ex.get("rationale") or f"The answer is {ex['answer']}."
        else:
            resp = f" {ex['answer']}"
        ids = ids + ad.tok.encode(resp, add_special_tokens=False)
    return ids[:max_len]


def encode_batch(ad, ids_list):
    """Right-padded batch. Attention is causal, so real positions never see the padding. Returns (ctx, mask)."""
    import torch

    if ad.name != "huginn":
        assert len(ids_list) == 1
        ctx = ad.encode(ids_list[0], None, 0)
        return ctx, torch.ones(1, ctx.S, dtype=torch.bool, device=ad.device)
    m = ad.model
    B, L = len(ids_list), max(len(x) for x in ids_list)
    ids = torch.full((B, L), PAD, dtype=torch.long, device=ad.device)
    mask = torch.zeros(B, L, dtype=torch.bool, device=ad.device)
    for i, x in enumerate(ids_list):
        ids[i, :len(x)] = torch.tensor(x, device=ad.device)
        mask[i, :len(x)] = True
    freqs = m.freqs_cis[:, :L]
    x = m.transformer.wte(ids)
    if ad.emb_scale != 1:
        x = x * ad.emb_scale
    bidx = torch.tensor(-1, dtype=torch.long)
    for blk in m.transformer.prelude:
        bidx += 1
        x = blk(x, freqs, bidx, None, None)
    return rx.Ctx(emb=x, extra=dict(freqs=freqs), S=L, start=0), mask


def random_init(ad, ctx, B):
    import torch

    if ad.name != "huginn":
        return ad.init_state(ctx, random.randrange(2**30), 0)
    x = torch.empty(B, ctx.S, ad.d, device=ad.device, dtype=torch.float32)
    torch.nn.init.trunc_normal_(x, mean=0.0, std=ad.init_std, a=-3 * ad.init_std, b=3 * ad.init_std)
    return x.to(ad.dtype)


def readout_all(ad, h, ctx):
    """Next-token logits at every position ([B, L, V]); differentiable in h."""
    import torch

    if ad.name != "huginn":
        x = h[0]
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
        return (x @ ad.Wo)[None]
    m = ad.model
    x = m.transformer.ln_f(h)
    bidx = torch.tensor(0, dtype=torch.long)
    for blk in m.transformer.coda:
        bidx -= 1
        x = blk(x, ctx.extra["freqs"], bidx, None, None)
    return m.lm_head(m.transformer.ln_f(x))


def amp(ad):
    import torch

    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=ad.device.type == "cuda")


def cosine_lr(frac, lr, warm=0.03, floor=0.1):
    if frac < warm:
        return lr * frac / warm
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))


# ======================================================================================================================
# Q22: a learned predictor that sees the prompt
# ======================================================================================================================

def make_predictor(d, T, arch, use_ctx=True, use_state=True, width=1024, layers=4, heads=8):
    import torch
    from torch import nn

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch = arch
            self.b = nn.Parameter(torch.zeros(2))  # scalar weights on the last step and on its change
            self.n_in = d * (2 + int(use_state) + int(use_ctx))
            if arch == "diag":
                self.bd = nn.Parameter(torch.zeros(2, d))
            elif arch == "mlp":
                self.net = nn.Sequential(nn.Linear(self.n_in, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU())
                self.temb = nn.Embedding(T + 1, 2048)
                self.out = nn.Linear(2048, d)
            elif arch == "tfm":
                self.inp = nn.Linear(self.n_in, width)
                self.temb = nn.Embedding(T + 1, width)
                layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
                self.norm = nn.LayerNorm(width)
                self.out = nn.Linear(width, d)
            if arch in ("mlp", "tfm"):
                nn.init.zeros_(self.out.weight)
                nn.init.zeros_(self.out.bias)

        def forward(self, h, v1, v2, e, t, mask):
            """h, v1 = h_t - h_{t-1}, v2 = h_{t-1} - h_{t-2}, e (context): [N, S, d]; t: [N]. Returns the predicted
            displacement h_target - h_t, in units set by the size of the last step at each position."""
            rms = lambda x: x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8  # noqa: E731
            sig = rms(v1)
            base = self.b[0] * v1 + self.b[1] * (v1 - v2)
            if arch == "lin":
                return base
            if arch == "diag":
                return base + self.bd[0] * v1 + self.bd[1] * (v1 - v2)
            feats = [v1 / sig, v2 / sig]
            if use_state:
                feats.append(h / rms(h))
            if use_ctx:
                feats.append(e / rms(e))
            x = torch.cat(feats, -1)
            if arch == "mlp":
                x = self.net(x) + self.temb(t)[:, None, :]
                return base + self.out(torch.nn.functional.gelu(x)) * sig
            x = self.inp(x) + self.temb(t)[:, None, :]
            S = x.shape[1]
            causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=x.device), 1)
            x = self.enc(x, mask=causal, src_key_padding_mask=~mask)
            return base + self.out(self.norm(x)) * sig

    return Predictor()


def _target_k(target, t, T):
    return T - t if target == "final" else int(target[1:])


def q22_eval(ad, model, exs, T, target, arr_dir=None, chunk=6):
    """Per (prompt, anchor): squared errors of persistence and of the predictor, full state and last position.
    Uses the deterministic per-prompt seed of the study."""
    import torch

    rows = []
    model.eval()
    for ex in exs:
        ctx, H = fh.prefill_states(ad, ad.prompt_ids(ex, "direct"), rx.example_seed(ex["id"]), T)
        X = torch.stack([h[0] for h in H]).float()  # [T+1, S, d]
        if arr_dir is not None:
            np.savez_compressed(arr_dir / f"{ex['id']}.npz", G_full=fh.step_gram(H), G_last=fh.step_gram(H, "last"))
        e = ctx.emb.float()
        ts = [t for t in range(3, T) if t + _target_k(target, t, T) <= T]
        mask = torch.ones(1, X.shape[1], dtype=torch.bool, device=X.device)
        for s in range(0, len(ts), chunk):
            tt = ts[s:s + chunk]
            ti = torch.tensor(tt, device=X.device)
            tgt = torch.stack([X[t + _target_k(target, t, T)] for t in tt])
            h, v1, v2 = X[ti], X[ti] - X[ti - 1], X[ti - 1] - X[ti - 2]
            with torch.no_grad(), amp(ad):
                pred = model(h, v1, v2, e.expand(len(tt), -1, -1), ti, mask.expand(len(tt), -1)).float()
            dsp = tgt - h
            for i, t in enumerate(tt):
                rows.append(dict(example_id=ex["id"], split=ex["split"], t=t, k=_target_k(target, t, T),
                                 e0_full=float((dsp[i] ** 2).sum()), ep_full=float(((pred[i] - dsp[i]) ** 2).sum()),
                                 e0_last=float((dsp[i, -1] ** 2).sum()), ep_last=float(((pred[i, -1] - dsp[i, -1]) ** 2).sum()),
                                 speed2=float((v1[i] ** 2).sum())))
    model.train()
    return rows


def _rho(rows, scope="full"):
    """The manuscript's statistic: per prompt, median error over anchors divided by median persistence error."""
    import pandas as pd

    df = pd.DataFrame(rows)
    df["ep"], df["e0"] = np.sqrt(df[f"ep_{scope}"]), np.sqrt(df[f"e0_{scope}"])
    per = df.groupby("example_id").agg(p=("ep", "median"), b=("e0", "median"))
    return float((per.p / per.b).mean())


def exp_q22(args):
    import torch

    ad = fh.get_adapter(args)
    T = args.T or fh.T_of(args)
    st = rx.Stage(Path(args.out) / f"q22_{args.tag}", "run", args.force)
    arr = st.dir / "arrays"
    arr.mkdir(exist_ok=True)
    train, val, test = train_pool(args)
    log(f"q22 arch={args.arch} target={args.target}: {len(train)} train / {len(val)} val / {len(test)} test prompts")
    torch.manual_seed(0)
    rng = random.Random(0)
    model = make_predictor(ad.d, T, args.arch, use_ctx=not args.no_ctx, use_state=not args.no_state).to(ad.device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    B = 1 if ad.name != "huginn" else args.batch
    t_start, budget = time.time(), args.minutes * 60
    step, best, best_sd, hist = 0, float("inf"), None, []
    next_eval = 0.0
    while True:
        frac = (time.time() - t_start) / budget
        if frac >= next_eval or frac >= 1:
            rows = q22_eval(ad, model, val, T, args.target)
            r = _rho(rows)
            hist.append(dict(step=step, minutes=(time.time() - t_start) / 60, val_rho=r, b=model.b.detach().tolist()))
            log(f"q22[{args.tag}] step {step} ({frac:.0%}) val rho={r:.4f} b={[round(x, 3) for x in model.b.tolist()]}")
            if r < best:
                best, best_sd = r, {k: v.detach().clone() for k, v in model.state_dict().items()}
            next_eval += 1.0 / args.n_evals
            rx.jdump(dict(history=hist, params=n_par), st.dir / "history.json")
            if frac >= 1:
                break
        batch = [seq_ids(ad, rng.choice(train), rng, False, args.max_len) for _ in range(B)]
        with torch.no_grad():
            ctx, mask = encode_batch(ad, batch)
            h = random_init(ad, ctx, B)
            Hs = [h]
            for t in range(T):
                h = ad.step(h, ctx, t, None)
                Hs.append(h)
            X = torch.stack(Hs)  # [T+1, B, L, d]
            e = ctx.emb.float()
        for _ in range(args.grad_steps):
            bi, ti = [], []
            for b in range(B):
                valid = [t for t in range(3, T) if t + _target_k(args.target, t, T) <= T]
                for t in rng.sample(valid, min(args.anchors_per_prompt, len(valid))):
                    bi.append(b)
                    ti.append(t)
            bi_t, ti_t = torch.tensor(bi, device=ad.device), torch.tensor(ti, device=ad.device)
            hh = X[ti_t, bi_t].float()
            v1 = hh - X[ti_t - 1, bi_t].float()
            v2 = X[ti_t - 1, bi_t].float() - X[ti_t - 2, bi_t].float()
            kk = torch.tensor([_target_k(args.target, t, T) for t in ti], device=ad.device)
            dsp = X[ti_t + kk, bi_t].float() - hh
            mk = mask[bi_t]
            for g in opt.param_groups:
                g["lr"] = cosine_lr(frac, args.lr)
            with amp(ad):
                pred = model(hh, v1, v2, e[bi_t], ti_t, mk)
            w = mk[..., None].float()
            num = (((pred.float() - dsp) ** 2) * w).sum((1, 2))
            den = ((dsp ** 2) * w).sum((1, 2)) + 1e-12
            loss = (num / den).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"q22[{args.tag}] step {step} loss(rho^2)={loss.item():.4f} lr={opt.param_groups[0]['lr']:.2e}")
    if best_sd is not None:
        model.load_state_dict(best_sd)
    rows = q22_eval(ad, model, test, T, args.target, arr_dir=arr)
    st.add("test", [dict(r, arch=args.arch, target=args.target, tag=args.tag) for r in rows])
    summ = dict(tag=args.tag, arch=args.arch, target=args.target, params=n_par, steps=step, best_val_rho=best,
                test_rho_full=_rho(rows), test_rho_last=_rho(rows, "last"), n_test=len(test), b=model.b.detach().tolist())
    log(f"q22[{args.tag}] TEST rho full={summ['test_rho_full']:.4f} last={summ['test_rho_last']:.4f}")
    torch.save(model.state_dict(), st.dir / "predictor.pt")
    st.finish(summ)


# ======================================================================================================================
# Q23: train the model so that it can be fast-forwarded (low-rank adapters on the recurrent block)
# ======================================================================================================================

def install_lora(ad, r, alpha):
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.scale, self.on = base, alpha / r, True
            dev = base.weight.device
            self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev) / math.sqrt(base.in_features))
            self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

        def forward(self, x):
            y = self.base(x)
            if self.on:
                z = torch.nn.functional.linear(torch.nn.functional.linear(x.to(self.A.dtype), self.A), self.B)
                y = y + (z * self.scale).to(y.dtype)
            return y

    tr = ad.model.transformer
    mods = []
    for blk in tr.core_block:
        for parent, name in ((blk.attn, "Wqkv"), (blk.attn, "proj"), (blk.mlp, "fc"), (blk.mlp, "proj")):
            wrapped = LoRALinear(getattr(parent, name))
            setattr(parent, name, wrapped)
            mods.append(wrapped)
    tr.adapter = LoRALinear(tr.adapter)
    mods.append(tr.adapter)
    return mods


def lora_on(mods, on):
    for m in mods:
        m.on = on


def lora_state(mods):
    return {f"{i}.{n}": getattr(m, n).detach().cpu() for i, m in enumerate(mods) for n in ("A", "B")}


def lora_load(mods, sd):
    import torch

    with torch.no_grad():
        for i, m in enumerate(mods):
            m.A.copy_(sd[f"{i}.A"].to(m.A.device))
            m.B.copy_(sd[f"{i}.B"].to(m.B.device))


def _mdot(a, b, w):
    return ((a.float() * b.float()) * w).sum((1, 2))


def q23_monitor(ad, mods, exs, T, kd):
    """Quick validation on prompt passes: distance to the teacher's final state and first-token KL to the teacher's
    full-budget output, for the student and for the teacher at the same reduced budgets."""
    import torch

    out = {}
    budgets = sorted({T // 4, T // 2, T})
    acc = {(w, n): [] for w in ("teacher", "student") for n in budgets}
    cosv = []
    for ex in exs:
        ids = ad.prompt_ids(ex, "direct")
        seed = rx.example_seed(ex["id"])
        with torch.no_grad(), amp(ad):
            lora_on(mods, False)
            ctx, Ht = fh.prefill_states(ad, ids, seed, T)
            lpT = torch.log_softmax(ad.readout(Ht[T], ctx, None).float(), -1)
            lora_on(mods, True)
            _, Hs = fh.prefill_states(ad, ids, seed, T)
            for who, H in (("teacher", Ht), ("student", Hs)):
                lora_on(mods, who == "student")
                for n in budgets:
                    lp = torch.log_softmax(ad.readout(H[n], ctx, None).float(), -1)
                    acc[(who, n)].append((float((H[n].float() - Ht[T].float()).norm() / Ht[T].float().norm()),
                                          float((lpT.exp() * (lpT - lp)).sum()),
                                          int(lp.argmax() == lpT.argmax())))
            G = fh.step_gram(Hs)
            d = np.sqrt(np.diag(G))
            cosv.append(float(np.mean([G[t, t - 1] / (d[t] * d[t - 1] + 1e-30) for t in range(2, T)])))
    for (who, n), v in acc.items():
        a = np.array(v)
        out[f"{who}@{n}"] = dict(dist=float(a[:, 0].mean()), kl=float(a[:, 1].mean()), top1=float(a[:, 2].mean()))
    out["student_mean_cos"] = float(np.mean(cosv))
    lora_on(mods, True)
    return out


def exp_q23(args):
    import torch

    ad = fh.get_adapter(args)
    T = args.T or fh.T_of(args)
    out_dir = Path(args.out) / f"q23_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, _ = train_pool(args)
    mods = install_lora(ad, args.rank, args.rank)
    params = [p for m in mods for p in (m.A, m.B)]
    log(f"q23[{args.tag}] arm={args.arm} kd={args.kd}: {sum(p.numel() for p in params) / 1e6:.1f}M trainable, "
        f"{len(train)} train prompts")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(0)
    torch.manual_seed(0)
    t_start, budget = time.time(), args.minutes * 60
    step, hist, next_eval = 0, [], 0.0
    step_fn = lambda h, ctx, t: ad.step(h, ctx, t, None)  # noqa: E731
    while True:
        frac = (time.time() - t_start) / budget
        if frac >= next_eval or frac >= 1:
            mon = q23_monitor(ad, mods, val, T, args.kd)
            hist.append(dict(step=step, minutes=(time.time() - t_start) / 60, **mon))
            keys = [f"teacher@{T // 4}", f"student@{T // 4}", f"teacher@{T // 2}", f"student@{T // 2}", f"student@{T}"]
            log(f"q23[{args.tag}] step {step} ({frac:.0%}) " + " | ".join(
                f"{k}: dist {mon[k]['dist']:.3f} kl {mon[k]['kl']:.3f} top1 {mon[k]['top1']:.2f}" for k in keys)
                + f" | student mean cos {mon['student_mean_cos']:.3f}")
            rx.jdump(dict(history=hist, args={k: v for k, v in vars(args).items()}), out_dir / "history.json")
            torch.save(lora_state(mods), out_dir / "lora.pt")
            next_eval += 1.0 / args.n_evals
            if frac >= 1:
                break
        batch = [seq_ids(ad, rng.choice(train), rng, True, args.max_len) for _ in range(args.batch)]
        for g in opt.param_groups:
            g["lr"] = cosine_lr(frac, args.lr)
        opt.zero_grad(set_to_none=True)
        stats = {}
        with torch.no_grad(), amp(ad):
            lora_on(mods, False)
            ctx, mask = encode_batch(ad, batch)
            w = mask[..., None].float()
            h0 = random_init(ad, ctx, len(batch))
            hT = h0
            for t in range(T):
                hT = step_fn(hT, ctx, t)
            lpT = torch.log_softmax(readout_all(ad, hT, ctx).float(), -1)

        def out_kl(pred):
            lp = torch.log_softmax(readout_all(ad, pred, ctx).float(), -1)
            return ((lpT.exp() * (lpT - lp)).sum(-1) * mask).sum() / mask.sum()

        if args.arm == "distill":  # one student transition should equal kd teacher transitions, on the student's path
            n_s = T // args.kd
            s = h0
            for j in range(n_s):
                with torch.no_grad(), amp(ad):
                    lora_on(mods, False)
                    tgt = s
                    for i in range(args.kd):
                        tgt = step_fn(tgt, ctx, j * args.kd + i)
                lora_on(mods, True)
                with amp(ad):
                    pred = step_fn(s, ctx, j)
                    num = (((pred.float() - tgt.float()) ** 2) * w).sum((1, 2))
                    den = (((tgt.float() - s.float()) ** 2) * w).sum((1, 2)) + 1e-4 * ((tgt.float() ** 2) * w).sum((1, 2))
                    loss = (num / den).mean() / n_s
                    stats["step"] = stats.get("step", 0.0) + float(loss.detach())
                    if j == n_s - 1:
                        kl = out_kl(pred)
                        stats["kl"] = float(kl.detach())
                        loss = loss + args.lam_out * kl
                loss.backward()
                s = pred.detach()
        else:  # "turn": penalize turning between consecutive steps on the student's own path, stay close to the teacher
            with torch.no_grad(), amp(ad):
                lora_on(mods, True)
                S_ = [h0]
                for t in range(T):
                    S_.append(step_fn(S_[-1], ctx, t))
            locs = sorted(set(rng.sample(range(1, T - 1), args.n_local)) | {T - 1})
            for t in locs:
                s, sp = S_[t], S_[t - 1]
                with torch.no_grad(), amp(ad):
                    lora_on(mods, False)
                    tgt = step_fn(s, ctx, t)
                lora_on(mods, True)
                with amp(ad):
                    pred = step_fn(s, ctx, t)
                    v, vp = pred.float() - s.float(), s.float() - sp.float()
                    cos = _mdot(v, vp, w) / (_mdot(v, v, w).sqrt() * _mdot(vp, vp, w).sqrt() + 1e-12)
                    num = (((pred.float() - tgt.float()) ** 2) * w).sum((1, 2))
                    den = (((tgt.float() - s.float()) ** 2) * w).sum((1, 2)) + 1e-4 * ((tgt.float() ** 2) * w).sum((1, 2))
                    loss = (args.lam_turn * (1 - cos).mean() + args.lam_cons * (num / den).mean()) / len(locs)
                    stats["cos"] = stats.get("cos", 0.0) + float(cos.detach().mean()) / len(locs)
                    stats["cons"] = stats.get("cons", 0.0) + float((num / den).detach().mean()) / len(locs)
                    if t == T - 1:
                        kl = out_kl(pred)
                        stats["kl"] = float(kl.detach())
                        loss = loss + args.lam_out * kl
                loss.backward()
            del S_
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 10 == 0:
            log(f"q23[{args.tag}] step {step} " + " ".join(f"{k}={v:.4f}" for k, v in stats.items())
                + f" lr={opt.param_groups[0]['lr']:.2e} {(time.time() - t_start) / step:.1f}s/step")
    log(f"q23[{args.tag}] saved {out_dir / 'lora.pt'} after {step} steps")
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


class Periodic(rx.Controller):
    """After `warm` loops: whenever two freshly computed states are available, jump k loops by linear extrapolation."""

    def __init__(self, k, warm=4):
        self.k, self.warm = k, warm
        self.name = f"periodic{k}"

    def decide(self, t, fresh, T):
        if t >= self.warm and len(fresh) >= 2 and t + self.k <= T:
            return rx.Action("jump", self.k, rx.extrapolate([fresh[-2][1], fresh[-1][1]], self.k, 1), order=1, tag="lin")
        return rx.STEP


def parse_config(c):
    """'teacher@16', 'student@8', 'student@32+p2' (periodic linear jumps of 2 loops)."""
    who, rest = c.split("@")
    n, _, p = rest.partition("+p")
    return who, int(n), (int(p) if p else 0)


def exp_q23eval(args):
    import torch

    done = Path(args.lora).parent / "DONE"
    while args.wait and not done.exists():  # queued behind a training run that is still going
        time.sleep(30)
    ad = fh.get_adapter(args)
    T = args.T or fh.T_of(args)
    mods = install_lora(ad, args.rank, args.rank)
    lora_load(mods, torch.load(args.lora, map_location="cpu"))
    proto = args.protocol
    i, n = args.shard
    st = rx.Stage(Path(args.out) / f"q23eval_{args.tag}_{proto}", f"shard{i}of{n}", args.force)
    arr = st.dir / "arrays"
    arr.mkdir(exist_ok=True)
    _, _, test = train_pool(args)
    exs = fh.shard(test[: args.n], args)
    max_new = 12 if proto == "direct" else args.max_new
    stop = ad.answer_complete if proto == "direct" else None
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        ids = ad.prompt_ids(ex, proto)
        seed = rx.example_seed(ex["id"])
        rows = []
        with amp(ad):
            lora_on(mods, False)
            ref = rx.generate(ad, ids, T, seed, max_new, stop_fn=stop)
            ref_pred, ref_ok = rx._score(ex, ref["text"], proto)
            rows.append(dict(config=f"teacher@{T}", pred=ref_pred, correct=ref_ok, agree_ref=1, same_text=1,
                             loops=ref["work"]["loops"], n_tokens=len(ref["tokens"]), time_s=ref["time_s"]))
            for c in args.configs:
                who, nb, p = parse_config(c)
                if c == f"teacher@{T}":
                    continue
                lora_on(mods, who == "student")
                ctrl = (lambda ph, i_, p_=p: Periodic(p_)) if p else None
                g = rx.generate(ad, ids, nb, seed, max_new, controller_fn=ctrl, stop_fn=stop)
                pred, ok = rx._score(ex, g["text"], proto)
                rows.append(dict(config=c, pred=pred, correct=ok,
                                 agree_ref=int(rx.num_equal(pred, ref_pred) or (pred is None and ref_pred is None)),
                                 same_text=int(g["text"] == ref["text"]), loops=g["work"]["loops"],
                                 n_tokens=len(g["tokens"]), time_s=g["time_s"]))
            if proto == "direct":  # trajectory geometry of the student on the prompt pass
                lora_on(mods, True)
                _, Hs = fh.prefill_states(ad, ids, seed, T)
                lora_on(mods, False)
                _, Ht = fh.prefill_states(ad, ids, seed, T)
                Xs, Xt = torch.stack(Hs).double(), torch.stack(Ht).double()
                np.savez_compressed(arr / f"{ex['id']}.npz", G_student=fh.step_gram(Hs), G_teacher=fh.step_gram(Ht),
                                    dist_student=((Xs - Xt[-1]).flatten(1).norm(dim=1) / Xt[-1].norm()).cpu().numpy(),
                                    dist_teacher=((Xt - Xt[-1]).flatten(1).norm(dim=1) / Xt[-1].norm()).cpu().numpy())
        st.add("runs", [dict(r, example_id=ex["id"], split=ex["split"], protocol=proto, tag=args.tag) for r in rows])
        st.example_done(ex["id"], flush_every=2)
        if n_done % 5 == 0:
            log(f"q23eval[{args.tag}/{proto}] {n_done + 1}/{len(exs)}")
    st.finish({})


def build_parser():
    ap = fh.build_parser()
    ap.add_argument("--T", type=int, default=None, help="override the budget (tests only)")
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--n-evals", type=int, default=6)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--synth-per-level", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)
    # q22
    ap.add_argument("--arch", default="tfm", choices=["lin", "diag", "mlp", "tfm"])
    ap.add_argument("--target", default="k1", help="k1, k2, k4, ... or final")
    ap.add_argument("--no-ctx", action="store_true")
    ap.add_argument("--no-state", action="store_true")
    ap.add_argument("--grad-steps", type=int, default=2)
    ap.add_argument("--anchors-per-prompt", type=int, default=5)
    # q23
    ap.add_argument("--arm", default="distill", choices=["distill", "turn"])
    ap.add_argument("--kd", type=int, default=4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lam-out", type=float, default=1.0)
    ap.add_argument("--lam-turn", type=float, default=1.0)
    ap.add_argument("--lam-cons", type=float, default=0.3)
    ap.add_argument("--n-local", type=int, default=6)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--wait", action="store_true", help="q23eval: wait until the training run has written DONE")
    return ap


if __name__ == "__main__":
    fh.main(extra_exps=dict(q22=exp_q22, q23=exp_q23, q23eval=exp_q23eval), parser=build_parser())
