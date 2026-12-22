#!/usr/bin/env python3
"""
Flow matching on the whole loop of a recurrent-depth model. Same conventions as followup_approx.py.

    python followup_flow.py --exp check --model ouro14 --model-path DIR ...            # adapter and cache fidelity
    python followup_flow.py --exp flow --model huginn --tag hug_fm_x --mode fm --loss x ...
    python followup_flow.py --exp floweval --model huginn --ckpts OUT/flow_hug_fm_x --bench gsm8k --protocol direct ...
    python followup_flow.py --exp seeds --model huginn --bench gsm8k --protocol cot ...   # dependence on the start state

The frozen model runs its full budget of T loops from the start state h_start (random noise for Huginn and for the
retrofitted Llama, the token embeddings for Ouro) to the final state h_end. The student is a copy of the model's own
recurrent block with a time embedding, so one student step costs one loop. It sees a point on the straight line
x_s = (1 - s) h_start + s h_end and predicts the endpoint f(x_s, s). Its velocity is v = (f - x_s) / (1 - s), and the
target velocity is h_end - h_start. Two weightings of the same regression:
    --loss v   |v - (h_end - h_start)|^2 / |h_end - h_start|^2            (velocity matching)
    --loss x   |f - h_end|^2 / |h_end - h_start|^2                         (the same error without the 1 / (1 - s)^2)
Options: an output term (KL of the next-token distributions through the frozen readout), and --unroll, which takes
some training points from the student's own sampler instead of from the line (the points that inference visits).
Sampling with K steps on a uniform grid: x <- x + (f - x) / (K - k) for k = 0 .. K-1, so the last step returns f.
Control (--mode rec): the same block copy applied K times as a plain recurrence and trained end to end to land on
h_end, with no interpolation (ordinary distillation of the loop into K loops).
Everything runs in single precision.
"""
from __future__ import annotations

import copy
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import followup_approx as fa  # noqa: E402
import followup_huginn as fh  # noqa: E402
import followup_train as ft  # noqa: E402
import run_experiments as rx  # noqa: E402
from followup_huginn import log  # noqa: E402

REPOS = dict(huginn="tomg-group-umd/huginn-0125", rllama="smcleish/Recurrent-Llama-3.2-train-recurrence-32",
             ouro14="ByteDance/Ouro-1.4B")
COT_SHOTS = (
    "Question: Tom has 3 boxes with 4 pencils in each box. He gives 5 pencils to his sister. How many pencils does "
    "Tom have left?\nAnswer: Let's think step by step. Tom starts with 3 * 4 = 12 pencils. After giving away 5, he "
    "has 12 - 5 = 7 pencils. The answer is 7.\n\n"
    "Question: A ticket costs $8. Sara buys 6 tickets and pays with a $100 bill. How much change does she get?\n"
    "Answer: Let's think step by step. The tickets cost 6 * 8 = 48 dollars. Her change is 100 - 48 = 52 dollars. "
    "The answer is 52.\n\n")


# ======================================================================================================================
# Adapters: batched, with a cache for decoding, and with the recurrent block as a separate module
# ======================================================================================================================

class HugBlock(nn.Module):
    def __init__(self, adapter, layers):
        super().__init__()
        self.adapter, self.layers = adapter, layers


class OuroBlock(nn.Module):
    def __init__(self, layers, norm):
        super().__init__()
        self.layers, self.norm = layers, norm


class CatCache:
    """Keys and values per (loop, layer) index, grown by concatenation."""

    def __init__(self):
        self.k, self.v = {}, {}

    def begin(self, S):
        pass

    def advance(self):
        pass

    def update(self, key_states, value_states, idx, *a, **kw):
        i = int(idx)
        if i in self.k:
            key_states = torch.cat([self.k[i], key_states], 2)
            value_states = torch.cat([self.v[i], value_states], 2)
        self.k[i], self.v[i] = key_states, value_states
        return key_states, value_states

    def get_seq_length(self, *a, **kw):
        return next(iter(self.k.values())).shape[2] if self.k else 0


class HugLike:
    """Huginn-0125 and the retrofitted recurrent Llama (the same code family): prelude, adapter + core block, coda."""

    SYSTEM = rx.HuginnAdapter.SYSTEM
    prompt_ids = rx.HuginnAdapter.prompt_ids  # chat prompts of the harness (Huginn only)
    answer_complete = rx.DepthAdapter.answer_complete

    def __init__(self, name):
        self.name, self.chat = name, name == "huginn"

    def load(self, args):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = args.model_path or snapshot_download(REPOS[self.name], revision=args.revision)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32,
                                                          low_cpu_mem_usage=True).to(self.device).eval()
        m, cfg = self.model, self.model.config
        self.d, self.T = cfg.n_embd, int(cfg.mean_recurrence)
        self.P, self.C = len(m.transformer.prelude), len(m.transformer.core_block)
        self.emb_scale = float(m.emb_scale)
        self.init_std = float(cfg.init_values["std"]) * self.emb_scale
        self.pre_norm = self.name == "huginn"  # Huginn normalizes the state before the coda, the Llama does not
        self.teacher = HugBlock(m.transformer.adapter, m.transformer.core_block)
        if self.chat:
            self.stop_ids, self.pad_id = {65504, 65505, 65508}, 65509
            for s in ("<|end_turn|>", "<|end_text|>"):
                i = self.tok.convert_tokens_to_ids(s)
                if isinstance(i, int) and i >= 0:
                    self.stop_ids.add(i)
        else:
            self.stop_ids = {self.tok.eos_token_id}
            self.pad_id = self.tok.eos_token_id

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)

    def tkey(self, t):
        return self.P + self.C * t

    def skey(self, k):
        return 100_000 + self.C * k

    def new_cache(self, max_len):
        cfg = self.model.config
        return rx.SlotCache(cfg.num_key_value_heads, self.d // cfg.num_attention_heads, max_len, self.dtype, self.device)

    def _freqs(self, x, start, S):
        m = self.model
        if hasattr(m, "freqs_cis"):
            return m.freqs_cis[:, start:start + S]
        return m.rotary_emb(x, torch.arange(start, start + S, device=self.device)[None])

    def encode(self, ids_t, cache, start):
        m = self.model
        S = ids_t.shape[1]
        if cache is not None:
            cache.begin(S)
        x = m.transformer.wte(ids_t)
        if self.emb_scale != 1:
            x = x * self.emb_scale
        fr = self._freqs(x, start, S)
        for i, blk in enumerate(m.transformer.prelude):
            x = blk(x, fr, torch.tensor(i, dtype=torch.long), None, cache)
        return rx.Ctx(emb=x, extra=dict(freqs=fr), S=S, start=start)

    def init_state(self, ctx, seed, start):
        """seed None: fresh noise for a batch. Otherwise noise that depends on (seed, position) only (batch of one)."""
        if seed is not None:
            return rx._trunc_normal_positional(ctx.S, self.d, start, seed, self.init_std, self.device, self.dtype)
        x = torch.empty(ctx.emb.shape[0], ctx.S, self.d, device=self.device, dtype=torch.float32)
        torch.nn.init.trunc_normal_(x, mean=0.0, std=self.init_std, a=-3 * self.init_std, b=3 * self.init_std)
        return x

    def run_block(self, blk, x, ctx, key, cache):
        y = blk.adapter(torch.cat([x, ctx.emb], -1))
        for j, layer in enumerate(blk.layers):
            y = layer(y, ctx.extra["freqs"], torch.tensor(key + j, dtype=torch.long), None, cache)
        return y

    def copy_block(self):
        return copy.deepcopy(self.teacher).float()

    def readout(self, h, ctx, cache, last_only=False):
        m = self.model
        x = m.transformer.ln_f(h) if self.pre_norm else h
        for j, blk in enumerate(m.transformer.coda):
            x = blk(x, ctx.extra["freqs"], torch.tensor(-1 - j, dtype=torch.long), None, cache)
        if last_only:
            x = x[:, -1:]
        return m.lm_head(m.transformer.ln_f(x)).float()

    def native_logits(self, ids_t, h0, T):
        return self.model(ids_t, input_states=h0, num_steps=T, use_cache=False).logits[:, -1].float()


class OuroLike:
    """Ouro: the whole layer stack is the recurrent block; the normalized output is the next loop's input."""

    answer_complete = rx.DepthAdapter.answer_complete

    def __init__(self, name):
        self.name, self.chat = name, False

    def load(self, args):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = args.model_path or snapshot_download(REPOS[self.name], revision=args.revision)
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32,
                                                          attn_implementation="sdpa").to(self.device).eval()
        M, cfg = self.model.model, self.model.config
        self.L, self.d, self.T = cfg.num_hidden_layers, cfg.hidden_size, int(cfg.total_ut_steps)
        self.teacher = OuroBlock(nn.ModuleList(list(M.layers[: self.L])), M.norm)
        eos = self.tok.eos_token_id
        self.stop_ids = {eos} if eos is not None else set()
        self.pad_id = eos if eos is not None else 0

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)

    def tkey(self, t):
        return t

    def skey(self, k):
        return 1000 + k

    def new_cache(self, max_len):
        return CatCache()

    def encode(self, ids_t, cache, start):
        M = self.model.model
        x = M.embed_tokens(ids_t)
        S = x.shape[1]
        cp = torch.arange(start, start + S, device=self.device)
        return rx.Ctx(emb=x, extra=dict(pe=M.rotary_emb(x, cp[None]), pos=cp[None], cp=cp), S=S, start=start)

    def init_state(self, ctx, seed, start):
        return ctx.emb

    def run_block(self, blk, x, ctx, key, cache):
        e = ctx.extra
        for layer in blk.layers:  # no mask: causal for a chunk, and a single new token attends to the whole cache
            out = layer(x, attention_mask=None, position_ids=e["pos"], past_key_value=cache,
                        use_cache=cache is not None, cache_position=e["cp"], position_embeddings=e["pe"], current_ut=key)
            x = out[0] if isinstance(out, tuple) else out
        return blk.norm(x)

    def copy_block(self):
        return copy.deepcopy(self.teacher).float()

    def readout(self, h, ctx, cache, last_only=False):
        return self.model.lm_head(h[:, -1:] if last_only else h).float()

    def native_logits(self, ids_t, h0, T):
        M = self.model.model
        old = M.total_ut_steps
        try:
            M.total_ut_steps = T
            states = M(input_ids=ids_t, use_cache=False)[1]
        finally:
            M.total_ut_steps = old
        return self.model.lm_head(states[-1][:, -1]).float()


def get_adapter(args):
    ad = (OuroLike if args.model.startswith("ouro") else HugLike)(args.model)
    t0 = time.time()
    ad.load(args)
    for p in ad.model.parameters():
        p.requires_grad_(False)
    log(f"loaded {args.model} in {time.time() - t0:.0f}s on {ad.device}: T={ad.T} d={ad.d}",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    return ad


# ======================================================================================================================
# Prompts
# ======================================================================================================================

def prompt_ids(ad, ex, proto):
    if ad.chat:
        return fa.prompt_ids2(ad, ex, proto)
    kind = ex.get("kind", "num")
    q = ex["question"].strip()
    if kind == "mc":
        q += "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", ex["choices"]))
    if proto == "cot":
        text = (COT_SHOTS if kind == "num" else "") + f"Question: {q}\nAnswer: Let's think step by step."
    elif kind == "num":
        text = f"Question: {q}\nAnswer with only the final number.\nAnswer: The answer is"
    else:
        text = f"Question: {q}\nAnswer:"
    return ad.tok(text, add_special_tokens=True)["input_ids"]


def train_ids(ad, ex, rng, max_len):
    """A training sequence: a prompt under a random protocol, half of the time followed by a teacher-forced response."""
    if ad.chat:
        return fa.train_ids(ad, ex, rng, max_len)
    proto = rng.choice(fa.protocols_of(ex))
    ids = prompt_ids(ad, ex, proto)
    if rng.random() < 0.5:
        resp = (" " + (ex.get("rationale") or f"The answer is {ex['answer']}.")) if proto == "cot" else f" {ex['answer']}"
        ids = ids + ad.tok.encode(resp, add_special_tokens=False)
    return ids[:max_len]


def stop_cot_base(text):
    return "Question:" in text or re.search(r"answer is[^\n]*?\d(\.\d+)?\s*[.\n]", text, flags=re.I) is not None


def pad_batch(ad, ids_list):
    B, L = len(ids_list), max(len(x) for x in ids_list)
    ids = torch.full((B, L), ad.pad_id, dtype=torch.long, device=ad.device)
    mask = torch.zeros(B, L, dtype=torch.bool, device=ad.device)
    for i, x in enumerate(ids_list):
        ids[i, :len(x)] = torch.tensor(x, device=ad.device)
        mask[i, :len(x)] = True
    return ids, mask  # right padding and causal attention: real positions never see the padding


# ======================================================================================================================
# Student and sampler
# ======================================================================================================================

class Student(nn.Module):
    """A trainable copy of the recurrent block. forward returns the predicted endpoint of the trajectory."""

    def __init__(self, ad, n_freq=64):
        super().__init__()
        self.block = ad.copy_block()
        self.n_freq = n_freq
        self.t_in, self.t_out = nn.Linear(2 * n_freq, 512), nn.Linear(512, ad.d)
        nn.init.zeros_(self.t_out.weight)
        nn.init.zeros_(self.t_out.bias)
        for p in self.parameters():
            p.requires_grad_(True)
        object.__setattr__(self, "ad", ad)

    def forward(self, x, s, ctx, key, cache):
        fr = torch.exp(torch.linspace(0, math.log(1000.0), self.n_freq, device=x.device))
        a = s.float()[:, None] * fr[None]
        te = self.t_out(torch.nn.functional.silu(self.t_in(torch.cat([a.sin(), a.cos()], -1))))
        return self.ad.run_block(self.block, x + fa._rms(x).detach() * te[:, None, :], ctx, key, cache)


def sample(ad, S, h0, ctx, K, cache=None, mode="fm", upto=None):
    """K student steps from the start state. With upto=k < K: the point reached before step k (time k / K)."""
    x = h0
    for k in range(K if upto is None else upto):
        s = torch.full((x.shape[0],), k / K, device=x.device)
        f = S(x, s, ctx, ad.skey(k), cache)
        x = f if (mode == "rec" or k == K - 1) else x + (f - x) / (K - k)
    return x


def teacher_states(ad, ctx, h0, T, keep=(), cache=None):
    h, kept = h0, {}
    for t in range(T):
        h = ad.run_block(ad.teacher, h, ctx, ad.tkey(t), cache)
        if t + 1 in keep:
            kept[t + 1] = h
    return h, kept


def default_ks(T):
    return [k for k in (1, 2, 4, 8, 16) if k < T] if T > 8 else list(range(1, T))


def monitor(ad, S, val, T, ks, mode):
    """Prompt pass of the validation prompts (closed loop for the first generated token): for K student steps and for
    truncation at K loops, the KL to the next-token distribution of the full loop and whether the top token agrees."""
    S.eval()
    acc = {}
    with torch.no_grad():
        for ex in val:
            ids = prompt_ids(ad, ex, fa.protocols_of(ex)[0])
            ctx = ad.encode(torch.tensor([ids], device=ad.device), None, 0)
            h0 = ad.init_state(ctx, rx.example_seed(ex["id"]), 0)
            hT, tr = teacher_states(ad, ctx, h0, T, ks)
            lpT = torch.log_softmax(ad.readout(hT, ctx, None, True)[0, -1], -1)
            for K in ks:
                f = sample(ad, S, h0, ctx, K, None, mode)
                r = [float((f - hT).norm() / (tr[K] - hT).norm())]
                for st in (f, tr[K]):
                    lp = torch.log_softmax(ad.readout(st, ctx, None, True)[0, -1], -1)
                    r += [float((lpT.exp() * (lpT - lp)).sum()), int(lp.argmax() == lpT.argmax())]
                acc.setdefault(K, []).append(r)
    S.train()
    out = {}
    for K, v in acc.items():
        a = np.array(v)
        out[f"k{K}"] = dict(rho=float(a[:, 0].mean()), kl=float(a[:, 1].mean()), top1=float(a[:, 2].mean()),
                            kl_trunc=float(a[:, 3].mean()), top1_trunc=float(a[:, 4].mean()))
    sk = [K for K in ks if max(1, T // 8) <= K <= max(2, T // 4)] or list(ks)
    out["score"] = float(np.mean([out[f"k{K}"]["kl"] for K in sk]))
    return out


# ======================================================================================================================
# Fidelity checks
# ======================================================================================================================

def check(ad, T, S=None, n_new=3):
    """The adapter against the model's own forward pass, and cached decoding against a pass without the cache."""
    ex = dict(id="check-0", question="A farmer has 12 cows and buys 7 more. How many cows does the farmer have?",
              answer="19", answer_num=19.0, kind="num")
    ids = prompt_ids(ad, ex, "direct")
    seed = 123
    res = {}
    with torch.no_grad():
        ids_t = torch.tensor([ids], device=ad.device)
        ctx = ad.encode(ids_t, None, 0)
        h0 = ad.init_state(ctx, seed, 0)
        hT, _ = teacher_states(ad, ctx, h0, T)
        mine = ad.readout(hT, ctx, None, True)[0, -1]
        ref = ad.native_logits(ids_t, h0, T)[0]
        res["native_max_abs"] = float((mine - ref).abs().max())
        res["native_top1"] = int(mine.argmax() == ref.argmax())
        for name, kind, n in [("teacher", "t", min(T, 3))] + ([("student", "k", 2)] if S is not None else []):
            g = gen(ad, S, kind, n, ids, seed, n_new, None, "fm", keep_last=True)
            full = ids + g["tokens"]
            ctx = ad.encode(torch.tensor([full], device=ad.device), None, 0)
            h0 = ad.init_state(ctx, seed, 0)
            h = teacher_states(ad, ctx, h0, n)[0] if kind == "t" else sample(ad, S, h0, ctx, n, None, "fm")
            nc = ad.readout(h, ctx, None, True)[0, -1]
            res[f"cache_{name}_max_abs"] = float((nc - g["last_logits"]).abs().max())
    log("check: " + " ".join(f"{k}={v:.3g}" for k, v in res.items()))
    return res


def exp_check(args):
    ad = get_adapter(args)
    torch.manual_seed(0)
    S = Student(ad).to(ad.device).eval()
    nn.init.normal_(S.t_out.weight, std=0.02)  # so that the time embedding is exercised
    check(ad, args.T or ad.T, S)


# ======================================================================================================================
# Training
# ======================================================================================================================

def exp_flow(args):
    ad = get_adapter(args)
    T = args.T or ad.T
    out_dir = Path(args.out) / f"flow_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "DONE").exists() and not args.force:
        log(f"flow[{args.tag}] already done")
        return
    sources, val = fa.pools(args)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    S = Student(ad).to(ad.device)
    new = list(S.t_in.parameters()) + list(S.t_out.parameters())
    old = list(S.block.parameters())
    params = old + new
    n_par = sum(p.numel() for p in params)
    lr, B = args.lr_apx or 4e-5, args.batch
    opt = torch.optim.AdamW([dict(params=old, mult=1.0), dict(params=new, mult=10.0)], lr=lr, weight_decay=0.0)
    ks = [args.k_rec] if args.mode == "rec" else (args.ks or default_ks(T))
    hist, elapsed0, step, best = [], 0.0, 0, float("inf")
    loc = Path(args.ckpt_dir or os.environ.get("TMPDIR", "/tmp")) / f"flow_ckpt_{args.tag}"  # weights stay on the node
    loc.mkdir(parents=True, exist_ok=True)
    last = loc / "model_last.pt"
    if last.exists() and (loc / "history.json").exists() and (loc / "model.pt").exists() and not args.force:
        S.load_state_dict(torch.load(last, map_location=ad.device))
        hist = rx.jload(loc / "history.json")["history"]
        elapsed0, step = hist[-1]["minutes"] * 60, hist[-1]["step"]
        best = min(h["score"] for h in hist)
        log(f"flow[{args.tag}] resumed at {elapsed0 / 60:.1f} min, step {step}")
    else:
        check(ad, T, S)
    rx.jdump(dict(model=args.model, mode=args.mode, loss=args.loss, k_rec=args.k_rec, lam_out=args.lam_out,
                  unroll=args.unroll, T=T, tag=args.tag, params=n_par, seed=args.seed, lr=lr, batch=B, ks=ks,
                  grad_steps=args.grad_steps, max_len=args.max_len), out_dir / "config.json")
    log(f"flow[{args.tag}] mode={args.mode} loss={args.loss} lam_out={args.lam_out} unroll={args.unroll}: "
        f"{n_par / 1e6:.0f}M trainable, lr {lr:g}, batch {B}, ks {ks}")
    t_start, budget = time.time() - elapsed0, args.minutes * 60
    next_eval = len(hist) / args.n_evals
    while True:
        frac = (time.time() - t_start) / budget
        if frac >= next_eval or frac >= 1:
            mon = monitor(ad, S, val, T, ks, args.mode)
            hist.append(dict(step=step, minutes=(time.time() - t_start) / 60, **mon))
            log(f"flow[{args.tag}] step {step} ({frac:.0%}) score {mon['score']:.4f} | " + " | ".join(
                f"K={K}: rho {mon[f'k{K}']['rho']:.3f} kl {mon[f'k{K}']['kl']:.4f} vs {mon[f'k{K}']['kl_trunc']:.4f} "
                f"top1 {mon[f'k{K}']['top1']:.2f} vs {mon[f'k{K}']['top1_trunc']:.2f}" for K in ks))
            sd = {k_: v.detach().cpu() for k_, v in S.state_dict().items()}
            if mon["score"] < best or not (loc / "model.pt").exists():
                best = min(best, mon["score"])
                torch.save(sd, loc / "model.pt")
            torch.save(sd, last)
            del sd
            rx.jdump(dict(history=hist, params=n_par), loc / "history.json")
            rx.jdump(dict(history=hist, params=n_par), out_dir / "history.json")
            next_eval += 1.0 / args.n_evals
            if frac >= 1:
                break
        batch = [train_ids(ad, rng.choice(rng.choice(sources)), rng, args.max_len) for _ in range(B)]
        with torch.no_grad():
            ids_t, mask = pad_batch(ad, batch)
            ctx = ad.encode(ids_t, None, 0)
            h0 = ad.init_state(ctx, None, 0)
            h1, _ = teacher_states(ad, ctx, h0, T)
            w = mask[..., None].float()
            den = (((h1 - h0) ** 2) * w).sum((1, 2)) + 1e-12
        for _ in range(args.grad_steps):
            for g in opt.param_groups:
                g["lr"] = ft.cosine_lr(min(frac, 1.0), lr) * g["mult"]
            wt = torch.ones(B, device=ad.device)
            if args.mode == "rec":
                f = sample(ad, S, h0, ctx, args.k_rec, None, "rec")
            else:
                if args.unroll > 0 and rng.random() < args.unroll:  # a point that the student's own sampler visits
                    K = rng.choice([k for k in ks if k > 1])
                    k = rng.randint(1, K - 1)
                    with torch.no_grad():
                        x = sample(ad, S, h0, ctx, K, None, "fm", upto=k)
                    s = torch.full((B,), k / K, device=ad.device)
                else:  # a point on the straight line
                    s = torch.rand(B, device=ad.device) * args.s_max
                    s[torch.rand(B, device=ad.device) < args.p_zero] = 0.0
                    x = (1 - s)[:, None, None] * h0 + s[:, None, None] * h1
                f = S(x, s, ctx, ad.skey(0), None)
                if args.loss == "v":
                    wt = 1.0 / (1.0 - s) ** 2
            err = (((f - h1) ** 2) * w).sum((1, 2)) / den
            loss = (wt * err).mean()
            stats = dict(state=float(err.mean().detach()))
            if args.lam_out > 0:
                n_o = min(args.n_out, B)
                sub = rx.Ctx(emb=ctx.emb[:n_o], extra=ctx.extra, S=ctx.S, start=0)
                with torch.no_grad():
                    lt = torch.log_softmax(ad.readout(h1[:n_o], sub, None), -1)
                lp = torch.log_softmax(ad.readout(f[:n_o], sub, None), -1)
                kl = ((lt.exp() * (lt - lp)).sum(-1) * mask[:n_o]).sum() / mask[:n_o].sum()
                stats["kl"] = float(kl.detach())
                loss = loss + args.lam_out * kl
                del lt, lp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"flow[{args.tag}] step {step} " + " ".join(f"{k_}={v:.4f}" for k_, v in stats.items())
                    + f" lr={opt.param_groups[0]['lr']:.2e} {(time.time() - t_start - elapsed0) / max(1, step):.2f}s/step")
        del h0, h1, ctx
    last.unlink(missing_ok=True)
    if args.publish and not fa._publish(loc / "model.pt", out_dir / "model.pt"):
        raise RuntimeError("could not publish the best checkpoint")
    rx.jdump(dict(host=os.uname().nodename, path=str(loc / "model.pt")), out_dir / "local.json")
    log(f"flow[{args.tag}] best score {best:.4f} after {step} steps")
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ======================================================================================================================
# Generation and evaluation
# ======================================================================================================================

def gen(ad, S, kind, n, ids, seed, max_new, stop_fn=None, mode="fm", keep_last=False):
    """Greedy cached decoding. kind 't': n loops of the frozen model. kind 'k': n steps of the student S."""
    ids = list(ids)
    out = dict(tokens=[], first_lp=None)
    if ad.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = ad.new_cache(len(ids) + max_new + 2)
    with torch.inference_mode():
        for i in range(max_new + 1):
            chunk, start = (ids, 0) if i == 0 else ([ids[-1]], len(ids) - 1)
            ctx = ad.encode(torch.tensor([chunk], device=ad.device), cache, start)
            h = ad.init_state(ctx, seed, start)
            h = teacher_states(ad, ctx, h, n, (), cache)[0] if kind == "t" else sample(ad, S, h, ctx, n, cache, mode)
            logits = ad.readout(h, ctx, cache, True)[0, -1]
            cache.advance()
            if i == 0:
                out["first_lp"] = torch.log_softmax(logits, -1)
            if keep_last:
                out["last_logits"] = logits
            if i == max_new:
                break
            nxt = int(torch.argmax(logits).item())
            out["tokens"].append(nxt)
            ids.append(nxt)
            if nxt in ad.stop_ids or (stop_fn is not None and stop_fn(ad.decode(out["tokens"]))):
                break
    if ad.device.type == "cuda":
        torch.cuda.synchronize()
    out["time_s"] = time.perf_counter() - t0
    out["text"] = ad.decode([t_ for t_ in out["tokens"] if t_ not in ad.stop_ids])
    return out


def load_student(ad, spec):
    p = Path(spec)
    cfg = rx.jload(p / "config.json")
    S = Student(ad)
    wpath = p / "model.pt" if (p / "model.pt").exists() else Path(rx.jload(p / "local.json")["path"])
    S.load_state_dict(torch.load(wpath, map_location="cpu"))
    return cfg, S.to(ad.device).eval()


def exp_floweval(args):
    while args.wait and not all((Path(s) / "DONE").exists() for s in args.ckpts):
        time.sleep(30)  # queued behind the training runs: start when all of them have finished
    ad = get_adapter(args)
    T = args.T or ad.T
    students = {}
    for spec in args.ckpts:
        cfg, S = load_student(ad, spec)
        students[cfg["tag"]] = (cfg, S)
    proto, bench = args.protocol, args.bench
    st = fh.stage_dir(args, f"floweval_{bench}_{proto}")
    exs = fh.shard(fa.test_set(args, bench, args.n), args)
    configs = [("base", "t", T)] + [("base", "t", n) for n in args.budgets if n < T]
    for tag, (cfg, _) in students.items():
        for K in ([cfg["k_rec"]] if cfg["mode"] == "rec" else (args.ks or default_ks(T))):
            configs.append((tag, "k", K))
    log(f"floweval[{bench}/{proto}] {len(exs)} prompts, {len(configs)} configs: " + " ".join(f"{m}:{k}{n}" for m, k, n in configs))
    opts = fa.option_ids(ad) if proto == "mcq" else None
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        kind = ex.get("kind", "num")
        ids = prompt_ids(ad, ex, proto)
        seed = rx.example_seed(ex["id"])
        if proto == "mcq":
            max_new, stop = 0, None
        elif proto == "direct":
            max_new, stop = (12, ad.answer_complete) if kind == "num" else (args.max_new_direct, fa.stop_short)
        else:
            max_new, stop = args.max_new, (None if ad.chat else stop_cot_base)
        rows, ref = [], None
        for name, ck, n in configs:
            cfg, S = students.get(name, (dict(mode="fm"), None))
            g = gen(ad, S, ck, n, ids, seed, max_new, stop, cfg["mode"])
            text = g["text"] if ad.chat else g["text"].split("Question:")[0]
            key, ok = fa.score2(ex, text, proto, g["first_lp"], opts)
            if ref is None:
                ref = dict(g, key=key)
            lcp = 0
            for a, b in zip(g["tokens"], ref["tokens"]):
                if a != b:
                    break
                lcp += 1
            lr, lp = ref["first_lp"], g["first_lp"]
            rows.append(dict(example_id=ex["id"], bench=bench, task=ex.get("task", bench), protocol=proto, model=name,
                             sched=f"{ck}{n}", real_loops=n, pred=key, correct=ok, agree_ref=int(key == ref["key"]),
                             same_text=int(g["text"] == ref["text"]), lcp=lcp, n_tokens=len(g["tokens"]),
                             ref_tokens=len(ref["tokens"]), time_s=g["time_s"],
                             kl_first=float((lr.exp() * (lr - lp)).sum()), top1_first=int(lp.argmax() == lr.argmax()),
                             text=g["text"]))
        st.add("runs", rows)
        st.example_done(ex["id"], flush_every=2)
        if n_done % 5 == 0:
            log(f"floweval[{bench}/{proto}] {n_done + 1}/{len(exs)}")
    st.finish({})


def exp_seeds(args):
    """The frozen model under several start states: how far apart the final states and the answers are, and whether a
    majority vote over start states is more accurate than one run. (For Ouro the start state is fixed: nothing to do.)"""
    ad = get_adapter(args)
    T = args.T or ad.T
    proto, bench = args.protocol, args.bench
    st = fh.stage_dir(args, f"seeds_{bench}_{proto}")
    exs = fh.shard(fa.test_set(args, bench, args.n), args)
    opts = fa.option_ids(ad) if proto == "mcq" else None
    for n_done, ex in enumerate(exs):
        if ex["id"] in st.done_ids:
            continue
        kind = ex.get("kind", "num")
        ids = prompt_ids(ad, ex, proto)
        if proto == "mcq":
            max_new, stop = 0, None
        elif proto == "direct":
            max_new, stop = (12, ad.answer_complete) if kind == "num" else (args.max_new_direct, fa.stop_short)
        else:
            max_new, stop = args.max_new, (None if ad.chat else stop_cot_base)
        rows, h_ref, lp_ref = [], None, None
        for j in range(args.n_seeds):
            seed = rx.example_seed(ex["id"]) + 7919 * j
            with torch.no_grad():
                ctx = ad.encode(torch.tensor([ids], device=ad.device), None, 0)
                h0 = ad.init_state(ctx, seed, 0)
                hT, _ = teacher_states(ad, ctx, h0, T)
            g = gen(ad, None, "t", T, ids, seed, max_new, stop)
            text = g["text"] if ad.chat else g["text"].split("Question:")[0]
            key, ok = fa.score2(ex, text, proto, g["first_lp"], opts)
            if j == 0:
                h_ref, lp_ref = hT, g["first_lp"]
            lp = g["first_lp"]
            rows.append(dict(example_id=ex["id"], bench=bench, protocol=proto, seed_idx=j, pred=key, correct=ok,
                             n_tokens=len(g["tokens"]), text=g["text"],
                             start_rel=float(h0.norm() / hT.norm()),
                             end_rel_diff=float((hT - h_ref).norm() / h_ref.norm()),
                             end_rel_diff_last=float((hT[:, -1] - h_ref[:, -1]).norm() / h_ref[:, -1].norm()),
                             kl_first=float((lp_ref.exp() * (lp_ref - lp)).sum()),
                             top1_first=int(lp.argmax() == lp_ref.argmax())))
        st.add("runs", rows)
        st.example_done(ex["id"], flush_every=2)
        if n_done % 5 == 0:
            log(f"seeds[{bench}/{proto}] {n_done + 1}/{len(exs)}")
    st.finish({})


def build_parser():
    ap = fa.build_parser()
    for a in ap._actions:
        if a.dest == "model":
            a.choices = list(REPOS)
        if a.dest == "mode":
            a.choices, a.default = ["fm", "rec"], "fm"
    ap.add_argument("--model-path", default=None, help="local directory of the model (default: the hub cache)")
    ap.add_argument("--loss", default="x", choices=["x", "v"])
    ap.add_argument("--k-rec", type=int, default=4, help="mode rec: number of loops of the distilled recurrence")
    ap.add_argument("--unroll", type=float, default=0.0, help="share of steps trained on the student's own sampler")
    ap.add_argument("--s-max", type=float, default=0.97)
    ap.add_argument("--p-zero", type=float, default=0.2, help="share of line samples taken at the start state")
    ap.add_argument("--ks", type=int, nargs="*", default=[], help="numbers of student steps (default: 1 2 4 8 16)")
    ap.add_argument("--n-seeds", type=int, default=5)
    return ap


if __name__ == "__main__":
    fh.main(extra_exps=dict(check=exp_check, flow=exp_flow, floweval=exp_floweval, seeds=exp_seeds), parser=build_parser())
