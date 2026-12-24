"""Recordings for the design of copying rules, on prompts that no result uses: plain decoding with the best tokens after every loop.

One file per prompt: ids (prompt), tokens (answer), top and lp [answer token, loop, 16]: the 16 best next tokens after each loop and their
log-probabilities. For Dory2.0, whose loops are only readable at the end, loop 0 holds the readout of the one-loop draft instead.
Run with --n 64 --skip 48."""
from __future__ import annotations

import numpy as np
import torch

import wavefront as wf  # first: it makes the harness importable
from wavefront import d2, fh


def trace(ad, ids, seed, T, max_new, stop_fn, best=16):
    """Plain greedy decoding, then the same text once more in a single pass per loop."""
    toks = wf.gen(ad, ids, seed, T, max_new, stop_fn)["tokens"]
    full, n0, dory = list(ids) + toks[:-1], len(ids), isinstance(ad, d2.Dory2Like)
    out = []
    with torch.inference_mode():
        cache = ad.new_cache(len(full) + 2, draft=True) if dory else wf.new_cache(ad, len(full) + 2)
        ctx = ad.encode(torch.tensor([full], device=ad.device), cache, 0)

        def note(h, **kw):
            lg = torch.log_softmax(ad.readout(h, ctx, wf.readout_cache(ad, cache), **kw)[0, n0 - 1:], -1)
            v, i = lg.topk(best)
            out.append((i.cpu().numpy(), v.float().cpu().numpy()))

        if dory:
            note(ad.run_block(ad.teacher, ctx.emb, ctx, T, cache), depth=T)
        h = ad.init_state(ctx, seed, 0)
        for t in range(T):
            h = ad.run_block(ad.teacher, h, ctx, ad.tkey(t), cache)
            if not dory or t == T - 1:
                note(h)
    top, lp = (np.stack(x, 1) for x in zip(*out))
    return dict(ids=np.array(ids), tokens=np.array(toks), top=top.astype(np.int32), lp=lp.astype(np.float32))


def exp_trace(args):
    ad, st, items, row, stop = wf.setup(args, "trace")
    T = args.loops[0] if args.loops else ad.T
    for ex, ids, seed in items():
        if ex["id"] in args.skipped:
            continue
        g = trace(ad, ids, seed, T, args.max_new, stop)
        np.savez_compressed(st.dir / f"{ex['id'].replace('/', '_')}_T{T}.npz", **g)
        final = g["top"][:, -1, 0]
        fh.log(f"{ex['id']} n={len(g['tokens'])} last loop agrees with the text {np.mean(final == g['tokens']):.3f}, "
               f"per loop {np.round(np.mean(g['top'][:, :, 0] == g['tokens'][:, None], 0), 2).tolist()}")


if __name__ == "__main__":
    ap = wf.parser()
    ap.add_argument("--skip", type=int, default=48, help="the first prompts belong to the results")

    def run(args):
        exs = wf.bm.test_set(args, args.bench, args.n)
        args.skipped = {ex["id"] for ex in exs[: args.skip]}
        exp_trace(args)

    fh.main(extra_exps=dict(trace=run), parser=ap)
