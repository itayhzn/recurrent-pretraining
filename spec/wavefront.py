"""Wavefront decoding of looped language models: first measurements.

exp settle   greedy decoding with T loops; after every loop the next token is read out, so that for each generated token
             we know at which loop the top token stops changing (its settling loop)
exp closed   what a user could do instead: decoding with fewer loops, and leaving the loop once the readout stops moving
exp wf       a wavefront decoder: the tokens in flight sit at different loops and advance in one batched block call
exp batch    the accuracy part of `closed` with plain decoding of many prompts at once (for the models with long reasoning)

The model adapters, prompts and scoring come from the harness on branch reasoning-traj-curv. Run this file with that
branch's colab/ directory as the working directory. Everything runs in float32 (in bfloat16, rounding alone changes answers).
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.environ.get("HARNESS_DIR", os.getcwd()))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import followup_approx as fa  # noqa: E402
import followup_flow as ff  # noqa: E402
import followup_huginn as fh  # noqa: E402
import run_experiments as rx  # noqa: E402
import bench as bm  # noqa: E402
import dory2 as d2  # noqa: E402
from followup_huginn import log  # noqa: E402

ff.REPOS.update(ouro26="ByteDance/Ouro-2.6B", ouro26t="ByteDance/Ouro-2.6B-Thinking",
                dory2="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")


# ======================================================================================================================
# Decoding one token at a time, with a readout after every loop
# ======================================================================================================================

def new_cache(ad, max_len):
    c = ad.new_cache(max_len)
    if isinstance(c, rx.SlotCache):  # its defaults are Huginn's layer counts
        c.L, c.first_core = ad.C, ad.P
    return c


def sync(ad):
    if ad.device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def pick(logits, temp, seed, positions):
    """Next token per row [rows, vocab]. temp 0: greedy. Otherwise a sample at this temperature (Gumbel-max) whose noise depends
    only on (seed, position), so that every decoder that gets the logits right draws the same token."""
    if temp <= 0:
        return logits.argmax(-1)
    return (logits / temp + gumbel(logits, seed, positions)).argmax(-1)


def gumbel(logits, seed, positions):
    g = torch.Generator(device=logits.device)
    noise = []
    for p in positions:
        g.manual_seed((int(seed) * 1_000_003 + int(p)) % (2 ** 62))
        noise.append(-torch.log(torch.empty_like(logits[0]).exponential_(generator=g)))
    return torch.stack(noise)


def is_stop(ad, tokens, stop_fn):
    return tokens[-1] in ad.stop_ids or (stop_fn is not None and stop_fn(ad.decode(tokens)))


def gen(ad, ids, seed, T, max_new, stop_fn, probe=False, eps=None, temp=0.0):
    """Greedy cached decoding with T loops. probe: also read out after every loop. eps: leave the loop as soon as the KL
    between the readouts of two consecutive loops is below eps (skipped loops reuse the keys and values of the last one)."""
    ids, toks, rec, loops = list(ids), [], [], []
    set_loops(ad, T)
    t0 = sync(ad)
    cache = new_cache(ad, len(ids) + max_new + 2)
    with torch.inference_mode():
        for i in range(max_new):
            chunk, start = (ids, 0) if i == 0 else ([ids[-1]], len(ids) - 1)
            ctx = ad.encode(torch.tensor([chunk], device=ad.device), cache, start)
            h, lps, n = ad.init_state(ctx, seed, start), [], T
            for t in range(T):
                h = ad.run_block(ad.teacher, h, ctx, ad.tkey(t), cache)
                if probe or (eps is not None and i > 0):
                    lps.append(torch.log_softmax(ad.readout(h, ctx, readout_cache(ad, cache), True)[0, -1], -1))
                if eps is not None and i > 0 and t > 0:  # the prompt always gets all loops
                    if float((lps[-1].exp() * (lps[-1] - lps[-2])).sum()) < eps:
                        n = t + 1
                        break
            if n < T:
                fill_loops(ad, cache, range(n, T), n - 1)
            lp = lps[-1] if lps else torch.log_softmax(ad.readout(h, ctx, readout_cache(ad, cache), True)[0, -1], -1)
            cache.advance()
            nxt = int(pick(lp[None], temp, seed, [len(ids) - 1]))
            if i == 0:
                t_prompt = sync(ad)
            if probe:
                L = torch.stack(lps)
                P = L.exp()
                kl_final = (P[-1] * (L[-1] - L)).sum(-1)
                kl_step = torch.cat([torch.full((1,), float("nan"), device=L.device), (P[1:] * (L[1:] - L[:-1])).sum(-1)])
                rec.append(torch.stack([pick(L, temp, seed, [len(ids) - 1] * T).double(), P.max(-1).values.double(), P[:, nxt].double(),
                                        kl_final.double(), kl_step.double()]).cpu().numpy())
            toks.append(nxt)
            ids.append(nxt)
            loops.append(n)
            if is_stop(ad, toks, stop_fn):
                break
    t1 = sync(ad)
    out = dict(tokens=toks, time_s=t1 - t0, decode_s=t1 - t_prompt, loops=loops, text=ad.decode([t for t in toks if t not in ad.stop_ids]))
    if probe:
        out["rec"] = np.stack(rec)  # [token, (top1, max prob, prob of the final token, KL to final, KL step), loop]
    return out


def set_loops(ad, T):
    if hasattr(ad, "set_loops"):  # Dory2.0 is told its number of loops
        ad.set_loops(T)


def fill_loops(ad, cache, loops, src):
    """After an early exit the skipped loops get the newest keys and values of the last loop that ran."""
    if hasattr(cache, "fill_loops"):
        return cache.fill_loops(loops, src)
    for t in loops:
        for j in range(ad.L):
            for store in (cache.k, cache.v):
                store[t * ad.L + j] = torch.cat([store[t * ad.L + j], store[src * ad.L + j][:, :, -1:]], 2)


def readout_cache(ad, cache):
    return None if isinstance(cache, ff.CatCache) else cache  # Ouro's readout is a linear head without attention


# ======================================================================================================================
# The wavefront
# ======================================================================================================================

_MASK = None
_sdpa = F.scaled_dot_product_attention


def _masked_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if _MASK is not None:
        return _sdpa(q, k, v, attn_mask=_MASK, dropout_p=0.0, is_causal=False, **kw)
    return _sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


class WaveCache:
    """Keys and values per slot (prelude layer, loop x core layer, coda layer) and position. A call covers several
    columns: row r is one token of prompt b[r] at position pos[r] and loop depth[r]. Ouro has core layers only."""

    def __init__(self, ad, T, max_len, B=1):
        self.P, self.C, self.T, self.max_len, self.B = getattr(ad, "P", 0), ad.C if hasattr(ad, "C") else ad.L, T, max_len, B
        self.k, self.v = {}, {}
        self.pos = self.depth = None

    def load(self, slot_cache, n, b=0):
        """Start from an ordinary prompt pass of n tokens."""
        for s, kk in slot_cache.k.items():
            vv = slot_cache.v[s]
            name, row = self._slot(s)
            for store, src in ((self.k, kk), (self.v, vv)):
                rows = self.T if name[0] == "core" else 1
                if name not in store:
                    store[name] = torch.zeros(rows * self.B, src.shape[1], self.max_len, src.shape[3], dtype=src.dtype, device=src.device)
                store[name][b * rows + row, :, :n] = src[0, :, :n]

    def _slot(self, s):
        if s < 0:
            return ("coda", -1 - s), 0
        if s < self.P:
            return ("pre", s), 0
        return ("core", (s - self.P) % self.C), (s - self.P) // self.C

    def update(self, k, v, idx, *a, **kw):
        name, _ = self._slot(int(idx))
        K, V, L = self.k[name], self.v[name], self.lmax
        row = self.b * self.T + self.depth if name[0] == "core" else self.b
        K[row, :, self.pos] = k[:, :, 0]
        V[row, :, self.pos] = v[:, :, 0]
        return K[row, :, :L], V[row, :, :L]

    def rows(self, pos, depth, b=None):
        global _MASK
        self.pos, self.depth, self.b = pos, depth, torch.zeros_like(pos) if b is None else b
        self.lmax = int(pos.max()) + 1
        _MASK = (torch.arange(self.lmax, device=pos.device)[None] <= pos[:, None])[:, None, None, :]

    def fill(self, sel, loops, src):
        """Early exit of the rows `sel` of the last call: the skipped loops take the keys and values of loop `src`."""
        b, pos = self.b[sel], self.pos[sel]
        for name in self.k:
            for X in (self.k[name], self.v[name]) if name[0] == "core" else ():
                for t in loops:
                    X[b * self.T + t, :, pos] = X[b * self.T + src, :, pos]

    def done(self):
        global _MASK
        _MASK = None


def wave_ctx(ad, emb, pos):
    """Block context of several columns, one token each, at the given positions."""
    m = ad.model
    if isinstance(ad, d2.Dory2Like):  # no positions; start None: the caller has set the rows of the cache
        return rx.Ctx(emb=emb, extra={}, S=1, start=None)
    if isinstance(ad, ff.OuroLike):
        p = pos[:, None]
        return rx.Ctx(emb=emb, extra=dict(pe=m.model.rotary_emb(emb, p), pos=p, cp=pos), S=1, start=0)
    fr = m.freqs_cis[:, pos].transpose(0, 1) if hasattr(m, "freqs_cis") else m.rotary_emb(emb, pos[:, None])
    return rx.Ctx(emb=emb, extra=dict(freqs=fr), S=1, start=0)


def new_column(ad, cache, tok, p, seed):
    """Embedding (and prelude layers, if the model has them) of one new token."""
    ids = torch.tensor([[tok]], device=ad.device)
    if isinstance(ad, ff.OuroLike):
        x = ad.model.model.embed_tokens(ids)
        return dict(pos=p, tok=tok, depth=0, emb=x, h=x, guess=None)
    pos = torch.tensor([p], device=ad.device)
    cache.rows(pos, pos * 0)
    if isinstance(ad, d2.Dory2Like):
        x = ad.embed(ids, cache)
        return dict(pos=p, tok=tok, depth=0, emb=x, h=x, guess=None)
    x = ad.model.transformer.wte(ids)
    if ad.emb_scale != 1:
        x = x * ad.emb_scale
    fr = wave_ctx(ad, x, pos).extra["freqs"]
    for i, blk in enumerate(ad.model.transformer.prelude):
        x = blk(x, fr, torch.tensor(i), None, cache)
    return dict(pos=p, tok=tok, depth=0, emb=x, h=ad.init_state(rx.Ctx(emb=x, extra={}, S=1, start=p), seed, p), guess=None)


def wave_gen(ad, ids, seed, T, max_new, stop_fn, policy="restart", every=1, max_cols=None, temp=0.0):
    """policy restart: a column starts as soon as its left neighbour has a guess, and restarts whenever that guess changes.
    policy fixed-D: the guess is the top token after D loops and is only checked when the left neighbour has done T loops.
    policy draft: see wave_draft. policy spec-D: see block_spec."""
    if policy == "draft":
        return wave_draft(ad, ids, seed, T, max_new, stop_fn, temp)
    if policy.startswith("spec"):
        return block_spec(ad, ids, seed, T, max_new, stop_fn, int(policy.split("-")[1]), temp)
    D = int(policy.split("-")[1]) if policy.startswith("fixed") else None
    ids, toks = list(ids), []
    n0, dev = len(ids), ad.device
    max_len = n0 + max_new + T + 4
    stats, at = dict(ticks=0, col_loops=0, restarts=0, width=0), [0]
    own = getattr(ad, "own_cache", False)  # one cache class for the prompt and the wavefront
    set_loops(ad, T)
    t0 = sync(ad)
    with torch.inference_mode():
        sc = new_cache(ad, max_len if own else n0 + 2)  # prompt pass
        ctx = ad.encode(torch.tensor([ids], device=dev), sc, 0)
        h = ff.teacher_states(ad, ctx, ad.init_state(ctx, seed, 0), T, (), sc)[0]
        toks.append(int(pick(ad.readout(h, ctx, sc, True)[:, -1], temp, seed, [n0 - 1])))
        if own:
            cache = sc
        else:
            cache = WaveCache(ad, T, max_len)
            cache.load(sc, n0)
        del sc
        t_prompt = sync(ad)
        F.scaled_dot_product_attention = _masked_sdpa
        try:
            cols, spawn = [], (n0, toks[0])
            stop = is_stop(ad, toks, stop_fn)
            while not stop and len(toks) < max_new:
                if spawn is not None and (max_cols is None or len(cols) < max_cols):
                    cols.append(new_column(ad, cache, spawn[1], spawn[0], seed))
                    spawn = None
                # one loop for every column
                pos = torch.tensor([c["pos"] for c in cols], device=dev)
                cache.rows(pos, torch.tensor([c["depth"] for c in cols], device=dev))
                emb = torch.cat([c["emb"] for c in cols])
                h = ad.run_block(ad.teacher, torch.cat([c["h"] for c in cols]), wave_ctx(ad, emb, pos), cache.P, cache)
                stats["ticks"] += 1
                stats["col_loops"] += len(cols)
                stats["width"] = max(stats["width"], len(cols))
                for r, c in enumerate(cols):
                    c["h"], c["depth"] = h[r:r + 1], c["depth"] + 1
                # readouts
                if D is None:
                    rd = [r for r, c in enumerate(cols) if c["depth"] % every == 0 or c["depth"] == T]
                else:
                    rd = [r for r, c in enumerate(cols) if c["depth"] in (D, T)]
                if rd:
                    rows = torch.tensor(rd, device=dev)
                    cache.rows(pos[rows], rows * 0)
                    lg = ad.readout(h[rows], wave_ctx(ad, emb[rows], pos[rows]), cache)[:, -1]
                    top = pick(lg, temp, seed, [cols[r]["pos"] for r in rd]).tolist()
                    for r, g in zip(rd, top):
                        if r >= len(cols):
                            break  # this column was dropped by a changed guess to its left
                        cols[r]["guess"] = g
                        if r + 1 < len(cols) and cols[r + 1]["tok"] != g:
                            del cols[r + 1:]
                            stats["restarts"] += 1
                    last = cols[-1]
                    spawn = (last["pos"] + 1, last["guess"]) if last["guess"] is not None else None
                if cols[0]["depth"] == T:
                    toks.append(cols.pop(0)["guess"])
                    at.append(stats["ticks"])
                    stop = is_stop(ad, toks, stop_fn)
        finally:
            cache.done()
            F.scaled_dot_product_attention = _sdpa
    t1 = sync(ad)
    return dict(tokens=toks, at=at, time_s=t1 - t0, decode_s=t1 - t_prompt, text=ad.decode([t for t in toks if t not in ad.stop_ids]), **stats)


def wave_draft(ad, ids, seed, T, max_new, stop_fn, temp=0.0):
    """Wavefront for a model whose loops only aim at a readable state in the last one (Dory2.0). The first guess of a column
    comes from the same model run with a budget of one loop, which has caches of its own and is one more row of the same
    batched block call. The guess is checked when the column has done its T loops."""
    ids, toks, n0, dev = list(ids), [], len(ids), ad.device
    stats = dict(ticks=0, col_loops=0, restarts=0, width=0)
    set_loops(ad, T)
    t0 = sync(ad)
    with torch.inference_mode():
        cache = ad.new_cache(n0 + max_new + T + 4, draft=True)
        ctx = ad.encode(torch.tensor([ids], device=dev), cache, 0)
        h = ff.teacher_states(ad, ctx, ctx.emb, T, (), cache)[0]
        toks.append(int(pick(ad.readout(h, ctx, cache, True)[:, -1], temp, seed, [n0 - 1])))
        ad.readout(ad.run_block(ad.teacher, ctx.emb, ctx, T, cache), ctx, cache, True, depth=T)  # the prompt in the draft's caches
        t_prompt = sync(ad)
        cols, spawn, stop, at = [], (n0, toks[0]), is_stop(ad, toks, stop_fn), [0]
        while not stop and len(toks) < max_new:
            fresh = spawn is not None
            if fresh:
                cols.append(new_column(ad, cache, spawn[1], spawn[0], seed))
            rows = cols + cols[-1:] * fresh  # the newest column a second time, as the draft
            pos = torch.tensor([c["pos"] for c in rows], device=dev)
            depth = torch.tensor([c["depth"] for c in cols] + [T] * fresh, device=dev)
            cache.rows(pos, depth)
            h = ad.run_block(ad.teacher, torch.cat([c["h"] for c in rows]), wave_ctx(ad, torch.cat([c["emb"] for c in rows]), pos), 0, cache)
            stats["ticks"] += 1
            stats["col_loops"] += len(rows)
            stats["width"] = max(stats["width"], len(rows))
            for r, c in enumerate(cols):
                c["h"], c["depth"] = h[r:r + 1], c["depth"] + 1
            commit = cols[0]["depth"] == T
            rd = [0] * commit + [len(cols)] * fresh
            if rd:
                sel = torch.tensor(rd, device=dev)
                cache.rows(pos[sel], torch.tensor([0] * commit + [T] * fresh, device=dev))
                top = pick(ad.readout(h[sel], wave_ctx(ad, None, None), cache)[:, -1], temp, seed, [rows[r]["pos"] for r in rd]).tolist()
                if fresh:
                    cols[-1]["guess"] = top[-1]
                if commit:
                    cols[0]["guess"] = top[0]
                    if len(cols) > 1 and cols[1]["tok"] != top[0]:
                        del cols[1:]
                        stats["restarts"] += 1
                spawn = (cols[-1]["pos"] + 1, cols[-1]["guess"])
            else:
                spawn = None
            if commit:
                toks.append(cols.pop(0)["guess"])
                at.append(stats["ticks"])
                stop = is_stop(ad, toks, stop_fn)
    t1 = sync(ad)
    return dict(tokens=toks, at=at, time_s=t1 - t0, decode_s=t1 - t_prompt, text=ad.decode([t for t in toks if t not in ad.stop_ids]), **stats)


def block_spec(ad, ids, seed, T, max_new, stop_fn, D, temp=0.0):
    """Baseline: Dory2.0's own speculative decoding (`loop_draft` in NVIDIA's vLLM branch). A round drafts D tokens one by one with
    a budget of one loop, then runs all T loops on the last token and the D drafts together and keeps the drafts up to the first
    wrong one. As there, a round has D draft passes, the first of which also takes in what the draft has not seen yet. Unlike
    there, draft and check share the input block, which does not depend on the number of loops (a little less work)."""
    ids, toks, n0, dev = list(ids), [], len(ids), ad.device
    stats = dict(ticks=0, col_loops=0, restarts=0, width=D + 1)
    set_loops(ad, T)
    t0 = sync(ad)

    def one(tokens, start):  # input block
        return ad.encode(torch.tensor([tokens], device=dev), cache, start)

    def top(h, ctx, start, depth, last):
        lg = ad.readout(h, ctx, cache, last, depth=depth)[0]
        return pick(lg, temp, seed, range(start + ctx.S - len(lg), start + ctx.S)).tolist()

    with torch.inference_mode():
        cache = ad.new_cache(n0 + max_new + D + 4, ring=D + 4, draft=True)
        ctx = one(ids, 0)
        h = ff.teacher_states(ad, ctx, ctx.emb, T, (), cache)[0]
        toks.append(top(h, ctx, 0, 0, True)[0])
        ad.readout(ad.run_block(ad.teacher, ctx.emb, ctx, T, cache), ctx, cache, True, depth=T)
        t_prompt = sync(ad)
        n, seen, stop = n0, n0, is_stop(ad, toks, stop_fn)  # n: position of the last token; the draft has seen all before `seen`
        at = [0]
        behind = None  # input block output of the token before it, if the draft has not seen that one
        while not stop and len(toks) < max_new:
            cand, embs = [toks[-1]], []
            for i in range(D):
                ctx = one([cand[-1]], n + i)
                embs.append(ctx.emb)
                if i == 0 and seen < n:
                    ctx = rx.Ctx(emb=torch.cat([behind, ctx.emb], 1), extra={}, S=2, start=n - 1)
                h = ad.run_block(ad.teacher, ctx.emb, ctx, T, cache)
                cand += top(h, ctx, ctx.start, T, True)
            embs.append(one([cand[-1]], n + D).emb)
            ctx = rx.Ctx(emb=torch.cat(embs, 1), extra={}, S=D + 1, start=n)
            h = ff.teacher_states(ad, ctx, ctx.emb, T, (), cache)[0]
            true = top(h, ctx, n, 0, False)
            ok = next((i for i in range(D) if true[i] != cand[i + 1]), D)  # drafts that hold
            stats["ticks"] += D + T
            stats["col_loops"] += D + (seen < n) + T * (D + 1)
            stats["restarts"] += ok < D
            for t in true[: ok + 1]:
                toks.append(t)
                at.append(stats["ticks"])
                stop = is_stop(ad, toks, stop_fn)
                if stop or len(toks) >= max_new:
                    break
            n, seen, behind = n + ok + 1, min(n + ok + 1, n + D), embs[-1]  # the draft has run on the last token and D - 1 drafts
    t1 = sync(ad)
    return dict(tokens=toks, at=at, time_s=t1 - t0, decode_s=t1 - t_prompt, text=ad.decode([t for t in toks if t not in ad.stop_ids]), **stats)


# ======================================================================================================================
# Plain decoding of many prompts at once (accuracy only)
# ======================================================================================================================

def batch_size(ad, T, max_len, gb):
    """Prompts whose caches fit into gb."""
    c = ad.model.cfg if isinstance(ad, d2.Dory2Like) else ad.model.config
    if isinstance(ad, d2.Dory2Like):
        n = [sum(k == kind for k in ad.model.kinds[a:b]) for kind in ("full_attention", "linear_attention")
             for a, b in ((0, ad.model.nI), (ad.model.nI, ad.model.nI + ad.model.nR), (ad.model.nI + ad.model.nR, None))]
        kv = (n[0] + n[1] * T + n[2]) * 2 * c["num_key_value_heads"] * c["head_dim"] * 4 * max_len
        one = kv + (n[3] + n[4] * T + n[5]) * 2 * ad.model.HV * ad.model.V * ad.model.Kd * 4
    else:  # layers in the loop, and those before and after it
        n = ad.L * T if hasattr(ad, "L") else ad.C * T + ad.P + len(ad.model.transformer.coda)
        one = n * 2 * c.num_key_value_heads * (ad.d // c.num_attention_heads) * 4 * max_len
    return max(1, min(48, int(gb * 1e9 / one)))


def columns(ad, cache, tok, pos, seeds):
    """Embeddings and first states of one new token per prompt. The rows of the cache are set."""
    if getattr(ad, "own_cache", False):
        x = ad.embed(tok, cache)
        return x, x
    if isinstance(ad, ff.OuroLike):
        x = ad.model.model.embed_tokens(tok)
        return x, x
    x = ad.model.transformer.wte(tok)
    if ad.emb_scale != 1:
        x = x * ad.emb_scale
    fr = wave_ctx(ad, x, pos).extra["freqs"]
    for i, blk in enumerate(ad.model.transformer.prelude):
        x = blk(x, fr, torch.tensor(i), None, cache)
    return x, torch.cat([ad.init_state(rx.Ctx(emb=x[r:r + 1], extra={}, S=1, start=p), s, p) for r, (s, p) in enumerate(zip(seeds, pos.tolist()))])


def batch_gen(ad, prompts, T, max_new, gb, eps=None, seeds=None, stop_fn=None):
    """Greedy decoding with T loops (or the adaptive exit of `gen`); a finished prompt gives its place to the next one.
    seeds: of the prompts, for the models whose states start from noise."""
    set_loops(ad, T)
    torch.cuda.empty_cache()  # the caches of the previous loop count have other shapes
    dev, max_len = ad.device, max(map(len, prompts)) + max_new + 2
    B, own = min(len(prompts), batch_size(ad, T, max_len, gb)), getattr(ad, "own_cache", False)
    out, todo, live, steps, t0 = [None] * len(prompts), list(range(len(prompts)))[::-1], {}, 0, time.time()
    with torch.inference_mode():
        cache = ad.new_cache(max_len, B, 2) if own else WaveCache(ad, T, max_len, B)

        def push(b, tok):
            g = live[b]
            g["tokens"].append(tok)
            if is_stop(ad, g["tokens"], stop_fn) or len(g["tokens"]) >= max_new:
                out[g["i"]] = live.pop(b)

        def start(b):
            i = todo.pop()
            ids = torch.tensor([prompts[i]], device=dev)
            n = ids.shape[1]
            sc = cache if own else new_cache(ad, n + 2)
            ctx = ad.encode(ids, sc, 0, b) if own else ad.encode(ids, sc, 0)
            h = ff.teacher_states(ad, ctx, ad.init_state(ctx, seeds[i] if seeds else 0, 0), T, (), sc)[0]
            tok = int(ad.readout(h, ctx, sc, True)[0, -1].argmax())
            if not own:
                cache.load(sc, n, b)
            live[b] = dict(i=i, tokens=[], loops=[T], n=n)
            push(b, tok)

        F.scaled_dot_product_attention = _masked_sdpa
        try:
            while todo or live:
                for b in range(B):
                    while b not in live and todo:
                        cache.done()
                        start(b)
                if not live:
                    break
                bs = sorted(live)
                b = torch.tensor(bs, device=dev)
                pos = torch.tensor([live[x]["n"] + len(live[x]["tokens"]) - 1 for x in bs], device=dev)
                tok = torch.tensor([[live[x]["tokens"][-1]] for x in bs], device=dev)
                zero = torch.zeros_like(pos)
                cache.rows(pos, zero, b)
                emb, h0 = columns(ad, cache, tok, pos, [seeds[live[x]["i"]] if seeds else 0 for x in bs])
                if eps is None:
                    h, ctx = h0, wave_ctx(ad, emb, pos)
                    for t in range(T):
                        cache.rows(pos, zero + t, b)
                        h = ad.run_block(ad.teacher, h, ctx, getattr(cache, "P", 0), cache)
                    cache.rows(pos, zero, b)
                    nxt, n = ad.readout(h, ctx, cache)[:, -1].argmax(-1), [T] * len(bs)
                else:
                    act, h, prev, nxt, n = torch.arange(len(bs), device=dev), h0, None, zero.clone(), zero + T
                    for t in range(T):
                        ctx = wave_ctx(ad, emb[act], pos[act])
                        cache.rows(pos[act], zero[act] + t, b[act])
                        h = ad.run_block(ad.teacher, h, ctx, getattr(cache, "P", 0), cache)
                        cache.rows(pos[act], zero[act], b[act])
                        lp = torch.log_softmax(ad.readout(h, ctx, cache)[:, -1], -1)
                        nxt[act] = lp.argmax(-1)
                        if t == 0 or t == T - 1:
                            prev = lp
                            continue
                        leave = (lp.exp() * (lp - prev)).sum(-1) < eps
                        if leave.any():
                            cache.fill(leave.nonzero()[:, 0], range(t + 1, T), t)
                            n[act[leave]] = t + 1
                        act, h, prev = act[~leave], h[~leave], lp[~leave]
                        if not len(act):
                            break
                    n = n.tolist()
                for x, k, y in zip(bs, n, nxt.tolist()):
                    live[x]["loops"].append(k)
                    push(x, y)
                steps += 1
                if steps % 500 == 0:
                    log(f"batch T={T} eps={eps} B={B}: step {steps}, {1e3 * (time.time() - t0) / steps:.0f} ms/step, {len(todo)} waiting")
        finally:
            cache.done()
            F.scaled_dot_product_attention = _sdpa
    for g in out:
        g["text"] = ad.decode([t for t in g["tokens"] if t not in ad.stop_ids])
    return out


# ======================================================================================================================
# Experiments
# ======================================================================================================================

def load(args):
    if args.model == "dory2":
        ad = d2.Dory2Like(args.model)
        ad.load(args)
        log(f"loaded dory2: T={ad.T} d={ad.d}", torch.cuda.get_device_name(0))
    else:
        ad = ff.get_adapter(args)
    if args.model == "ouro26t":
        ad.chat = ad.think = True
        ad.stop_ids = {ad.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    if args.dtype == "bf16":  # weights only: rotary tables stay in single precision
        if hasattr(ad, "to_bf16"):
            ad.to_bf16()
        for q in ad.model.parameters():
            q.data = q.data.to(torch.bfloat16)
        ad.dtype = torch.bfloat16
        # PyTorch prefers the cuDNN attention kernel here, which compiles for about 0.4 s at every new sequence length.
        torch.backends.cuda.enable_cudnn_sdp(False)
    return ad


def setup(args, exp):
    ad = load(args)
    proto, bench = args.protocol, args.bench
    if args.block is not None:
        args.shard = (args.block, args.block_size)
    st = fh.stage_dir(args, f"{exp}_{bench}_{proto}")
    exs = bm.test_set(args, bench, args.n)
    exs = exs[args.block * args.block_size:][: args.block_size] if args.block is not None else fh.shard(exs, args)
    stop = bm.stop_rule(ad, exs[0].get("kind", "num"), proto) if exs else None
    log(f"{exp}[{bench}/{proto}] {len(exs)} prompts")

    def items(mark=True):
        for j, ex in enumerate(exs):
            if ex["id"] not in st.done_ids:
                yield ex, bm.prompt_ids(ad, ex, proto, not args.zero_shot), rx.example_seed(ex["id"])
                if not mark:
                    continue
                st.example_done(ex["id"], flush_every=args.flush)
                log(f"{exp}[{bench}/{proto}] {j + 1}/{len(exs)}")
        if mark:
            st.finish({})

    def row(ex, g, **kw):
        text = g["text"] if ad.chat else g["text"].split("Question:")[0]
        if getattr(ad, "think", False):  # only what follows the reasoning counts; "" if the reasoning did not end
            text = g["text"] = bm.final_answer(ad, g["tokens"])
            kw["finished"] = int(g["tokens"][-1] in ad.stop_ids)
        key, ok = fa.score2(ex, bm.plain(text) if getattr(ad, "think", False) else text, proto)
        return dict(example_id=ex["id"], bench=bench, protocol=proto, pred=key, correct=ok, n_tokens=len(g["tokens"]),
                    time_s=g["time_s"], tokens=" ".join(map(str, g["tokens"])), text=g["text"], **kw)

    return ad, st, items, row, stop


def exp_settle(args):
    ad, st, items, row, stop = setup(args, "settle")
    for ex, ids, seed in items():
        for T in args.loops or [ad.T]:
            g = gen(ad, ids, seed, T, args.max_new, stop, probe=True)
            np.savez_compressed(st.dir / f"{ex['id'].replace('/', '_')}_T{T}.npz", rec=g["rec"].astype(np.float32),
                                tokens=np.array(g["tokens"]))
            st.add("runs", row(ex, g, T=T))


def exp_closed(args):
    ad, st, items, row, stop = setup(args, "closed")
    for ex, ids, seed in items():
        for T in args.loops:  # the wavefront gives the same text as plain decoding, in less time
            wave = args.wave_min <= T
            g = wave_gen(ad, ids, seed, T, args.max_new, stop, "restart", args.wave_every) if wave else gen(ad, ids, seed, T, args.max_new, stop)
            st.add("runs", row(ex, g, kind="fixed", T=T, eps=0.0, mean_loops=float(T), wave=int(wave), ticks=g.get("ticks", 0),
                               col_loops=g.get("col_loops", 0), restarts=g.get("restarts", 0)))
        for eps in args.eps:
            g = gen(ad, ids, seed, ad.T, args.max_new, stop, eps=eps)
            st.add("runs", row(ex, g, kind="exit", T=ad.T, eps=eps, mean_loops=float(np.mean(g["loops"][1:] or [ad.T]))))


def exp_batch(args):
    ad, st, items, row, stop = setup(args, "closed")
    batch = list(items(mark=False))
    if not batch:
        return
    runs = [("fixed", T, 0.0) for T in args.loops] + [("exit", ad.T, e) for e in args.eps]
    for kind, T, eps in runs:
        for (ex, ids, _), g in zip(batch, batch_gen(ad, [b[1] for b in batch], T, args.max_new, args.cache_gb, eps or None,
                                                       [b[2] for b in batch], stop)):
            g["time_s"] = 0.0
            st.add("runs", row(ex, g, kind=kind, T=T, eps=eps, mean_loops=float(np.mean(g["loops"][1:] or [T])), wave=0, ticks=0,
                               col_loops=0, restarts=0, n_prompt=len(ids)))
    for ex, _, _ in batch:
        st.example_done(ex["id"], flush_every=10**6)
    st.finish({})


def exp_extend(args):
    """Continues the unfinished answers of an earlier `batch` run (tag --extend-from) up to --max-new tokens; the others are copied.
    Greedy decoding goes on from the saved tokens as if it had never stopped."""
    import pandas as pd

    ad, st, items, row, _ = setup(args, "closed")
    batch = {ex["id"]: (ex, ids) for ex, ids, _ in items(mark=False)}
    if not batch:
        return
    src = st.dir.parent.parent / st.dir.parent.name.replace(f"_{args.tag}", f"_{args.extend_from}") / st.dir.name
    while not (src / "DONE").exists():
        log(f"waiting for {src}")
        time.sleep(300)
    old = pd.concat([pd.read_parquet(f) for f in sorted(src.glob("runs-part*.parquet"))]).drop_duplicates(["example_id", "kind", "T", "eps"], keep="last")
    for T, d in old[(old.kind == "fixed") & old.example_id.isin(list(batch))].groupby("T"):
        toks = {i: list(map(int, t.split())) for i, t in zip(d.example_id, d.tokens)}
        go = [i for i, t in toks.items() if t[-1] not in ad.stop_ids and len(t) < args.max_new]
        log(f"T={T}: {len(go)} of {len(toks)} answers go on")
        if go:
            more = args.max_new - min(len(toks[i]) for i in go)
            for i, g in zip(go, batch_gen(ad, [batch[i][1] + toks[i] for i in go], int(T), more, args.cache_gb)):
                toks[i] = toks[i] + g["tokens"]
        for i, t in toks.items():
            st.add("runs", row(batch[i][0], dict(tokens=t, text="", time_s=0.0), kind="fixed", T=int(T), eps=0.0, mean_loops=float(T), wave=0,
                               ticks=0, col_loops=0, restarts=0, n_prompt=len(batch[i][1])))
    for i in batch:
        st.example_done(i, flush_every=10**6)
    st.finish({})


def exp_wf(args):
    ad, st, items, row, stop = setup(args, "wf")
    warm = False
    for ex, ids, seed in items():
        if not warm:  # the first calls of a process are slow: run every decoder once without recording
            for _ in range(2):
                gen(ad, ids, seed, ad.T, 60, None)
                for pol in args.policies:
                    wave_gen(ad, ids, seed, ad.T, 60, None, pol.partition("@")[0], int(pol.partition("@")[2] or 1))
            warm = True
        for T in args.loops or [ad.T]:
            for temp in args.temps:
                kw = dict(temp=temp)
                ref = gen(ad, ids, seed, T, args.max_new, stop, probe=True, **kw)  # settling loops of exactly this text
                np.savez_compressed(st.dir / f"{ex['id'].replace('/', '_')}_T{T}_t{temp}.npz", rec=ref["rec"].astype(np.float32))
                top = ref["rec"][:, 0]
                settle = [T - int(np.argmax((r != r[-1])[::-1])) + 1 if (r != r[-1]).any() else 1 for r in top]
                plain = gen(ad, ids, seed, T, args.max_new, stop, **kw)
                meta = dict(T=T, temp=temp, n_prompt=len(ids), dtype=args.dtype, gpu=torch.cuda.get_device_name(0))
                st.add("runs", row(ex, plain, policy="plain", every=1, same=int(plain["tokens"] == ref["tokens"]), **meta))
                for pol in args.policies:
                    name, _, ev = pol.partition("@")
                    g = wave_gen(ad, ids, seed, T, args.max_new, stop, name, int(ev or 1), **kw)
                    lcp = next((i for i, (a, b) in enumerate(zip(g["tokens"], ref["tokens"])) if a != b),
                               min(len(g["tokens"]), len(ref["tokens"])))
                    st.add("runs", row(ex, g, policy=name, every=int(ev or 1), same=int(g["tokens"] == ref["tokens"]), lcp=lcp,
                                       ticks=g["ticks"], col_loops=g["col_loops"], restarts=g["restarts"], width=g["width"],
                                       decode_s=g["decode_s"], settle_sum=int(np.sum(settle[1:-1])) + T, **meta))


def exp_width(args):
    """Time of one block call, one readout and one new column against the number of columns advanced together."""
    ad = load(args)
    st, L, dev, own = fh.stage_dir(args, "width"), 600, ad.device, getattr(ad, "own_cache", False)
    cfg = None if own else ad.model.config
    nh, hd = (0, 0) if own else (cfg.num_key_value_heads, getattr(cfg, "head_dim", None) or ad.d // cfg.num_attention_heads)

    def med(f, n=40):
        ts = []
        for _ in range(n):
            t = sync(ad)
            f()
            ts.append(sync(ad) - t)
        return float(np.median(ts))

    with torch.inference_mode():
        c = ad.new_cache(L, ring=40) if own else WaveCache(ad, ad.T, L)
        for nm in [] if own else [("core", i) for i in range(c.C)] + [("pre", i) for i in range(c.P)] + [("coda", i) for i in range(8)]:
            size = (ad.T if nm[0] == "core" else 1, nh, L, hd)
            c.k[nm], c.v[nm] = (torch.randn(size, device=dev, dtype=ad.dtype) for _ in range(2))
        F.scaled_dot_product_attention = _masked_sdpa
        for i, n in enumerate((8, 8, 8, 1, 2, 4, 8, 16, 32, 64, 128, 256)):  # the first three only warm up
            pos, dep = L - 1 - torch.arange(n, device=dev) % 32, torch.arange(n, device=dev) % ad.T
            x = torch.randn(n, 1, ad.d, device=dev, dtype=ad.dtype)

            def block():
                c.rows(pos, dep)
                ad.run_block(ad.teacher, x, wave_ctx(ad, x, pos), c.P, c)

            def read():
                c.rows(pos, dep * 0)
                ad.readout(x, wave_ctx(ad, x, pos), c)[:, -1].argmax(-1).tolist()

            try:
                r = dict(rows=n, block_s=med(block), readout_s=med(read), column_s=med(lambda: new_column(ad, c, 5, L - 1, 1)),
                         T=ad.T, dtype=args.dtype, gpu=torch.cuda.get_device_name(0))
                if i >= 3:
                    st.add("runs", r)
            except torch.OutOfMemoryError:
                log(f"width: out of memory at {n} rows")
                break
        c.done()
        F.scaled_dot_product_attention = _sdpa
    st.finish({})


def parser():
    ap = ff.build_parser()
    ap.add_argument("--loops", type=int, nargs="*", default=[], help="total loop counts (default: the model's own)")
    ap.add_argument("--eps", type=float, nargs="*", default=[], help="closed: thresholds of the adaptive exit")
    ap.add_argument("--wave-min", type=int, default=10**6, help="closed: use the wavefront decoder from this many loops on")
    ap.add_argument("--wave-every", type=int, default=2, help="closed: loops between two readouts of the wavefront")
    ap.add_argument("--block", type=int, default=None, help="only prompts [block, block + 1) * block size, instead of a shard")
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--flush", type=int, default=1, help="prompts per result file")
    ap.add_argument("--cache-gb", type=float, default=24, help="batch: memory for the caches")
    ap.add_argument("--extend-from", default=None, help="extend: tag of the run whose unfinished answers are continued")
    ap.add_argument("--temps", type=float, nargs="*", default=[0.0], help="wf: sampling temperatures (0: greedy)")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--zero-shot", action="store_true", help="no worked examples in the prompts")
    ap.add_argument("--policies", nargs="*", default=["restart", "fixed-4", "fixed-8"], help="wf: policy or policy@every")
    return ap


if __name__ == "__main__":
    fh.main(extra_exps=dict(settle=exp_settle, closed=exp_closed, batch=exp_batch, extend=exp_extend, wf=exp_wf, width=exp_width), parser=parser())
