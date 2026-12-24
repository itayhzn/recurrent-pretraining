"""Training-free decoders for looped language models from prior and concurrent work, on the models and caches of wavefront.py.

policy (all greedy or with the noise of `pick`, all with the output of plain decoding)
  pipe-E             our restart on change (checks after every E-th loop) on the engine below, to compare engines
  loopspec-A-B       LoopSpec (2609.17184): proposals after loops A and B, both alive until the last loop
  loopcache-A-R      LoopCache (2611.24301): draft after loop A, replaced after any later loop under rule R: `always`, a number (the
                     new token leads the old one by this many logits) or `pN` (the same new token N times in a row). This is what the
                     released code runs for prompts below 8,192 tokens. Its sharing of caches between loops is for longer ones.
  copyloop-A-K       CopyLoop (2610.38822): up to K tokens copied from the context (suffixes of 4 to 1 tokens), screened after loop A
  loopskim-A-G       LoopSkim (2611.19896) without its trained head: up to G copied tokens (suffixes of 4 to 2 tokens), checks after
                     loops A, 2A, 4A, ... and the last one
  loopfill-A-B[-N]   LoopFill (2611.19649): a tree of at most N = 16 drafts from suffix lookups (this text and earlier answers) and the
                     two best tokens after loops A and B
  das-U-J            DAS-Wave (2609.34538): J rounds of U loops on a growing window that reads the last loop's cache, then a full check

One engine runs all of them. A token in flight is a slot of the cache. A call has a single batch row with all tokens, whatever their
loops, and copies the keys and values of each loop once, however many tokens there are.
"""
from __future__ import annotations

import heapq
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import wavefront as wf
from wavefront import fh, ff, rx

NAMES = ("pipe", "loopspec", "loopcache", "copyloop", "loopskim", "loopfill", "das")


class PackCache(wf.WaveCache):
    """WaveCache for calls with a single batch row: every token writes to its own slot of its own loop, and the keys are those of all
    loops in the call, one after the other. The mask says who sees what, so no token is padded or computed twice."""

    def update(self, k, v, idx, *a, **kw):
        name, _ = self._slot(int(idx))
        core = name[0] == "core"
        out = []
        for M, m in ((self.k[name], k), (self.v[name], v)):
            M[self.depth if core else self.depth * 0, :, self.at] = m[0].transpose(0, 1)
            R = M[self.rows_used if core else slice(0, 1), :, : self.lmax]
            out.append(R.transpose(0, 1).flatten(1, 2)[None])
        return out

    def pack(self, at, depth, rows, mask, lmax):
        self.at, self.depth, self.rows_used, self.lmax = at, depth, rows, lmax
        wf._MASK = mask[None, None]


class Engine:
    """The tokens in flight and everything the model computes for them. A token is named by its slot in the cache."""

    def __init__(self, ad, ids, seed, T, max_new, stop_fn, temp, extra):
        self.ad, self.seed, self.T, self.temp, self.max_new, self.stop_fn = ad, seed, T, temp, max_new, stop_fn
        self.ids, self.toks, dev = list(ids), [], ad.device
        n0, self.S = len(ids), len(ids) + max_new + extra + 1
        self.hug = not isinstance(ad, ff.OuroLike)
        # random initial states are a function of (seed, position); drawing them is not part of any of the decoders
        self.init = ad.init_state(rx.Ctx(emb=None, extra={}, S=self.S, start=0), seed, 0)[0] if self.hug else None
        self.t0 = wf.sync(ad)
        sc = wf.new_cache(ad, n0 + 2)
        ctx = ad.encode(torch.tensor([self.ids], device=dev), sc, 0)
        h = ff.teacher_states(ad, ctx, ad.init_state(ctx, seed, 0), T, (), sc)[0]
        self.toks.append(int(wf.pick(ad.readout(h, ctx, sc, True)[:, -1], temp, seed, [n0 - 1])))
        self.cache = PackCache(ad, T, self.S)
        self.cache.load(sc, n0)
        del sc
        self.H = torch.zeros(self.S, ad.d, device=dev, dtype=h.dtype)
        self.E = torch.zeros_like(self.H)
        self.tok, self.pos, self.depth, self.parent = (np.zeros(self.S, np.int64) for _ in range(4))
        self.sees = np.zeros((self.S, self.S), bool)
        self.sees[n0 - 1, :n0] = True
        self.pos[n0 - 1] = n0 - 1
        self.free = list(range(n0, self.S))  # a heap
        self.last = n0 - 1  # slot of the newest token that is final and has been processed
        self.top = n0  # slots beyond this one have never been used
        self.stats = dict(ticks=0, col_loops=0, restarts=0, width=0, host_s=0.0)
        self.t_prompt = wf.sync(ad)
        self.stop = wf.is_stop(ad, self.toks, stop_fn)

    def up(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.ad.device)

    def running(self):
        return not self.stop and len(self.toks) < self.max_new

    def emit(self, t):
        self.toks.append(int(t))
        self.stop = wf.is_stop(self.ad, self.toks, self.stop_fn)
        return self.running()

    def ctx(self, emb, pos):
        m = self.ad.model
        if not self.hug:
            return rx.Ctx(emb=emb, extra=dict(pe=m.model.rotary_emb(emb, pos), pos=pos, cp=pos[0]), S=pos.shape[1], start=0)
        fr = m.freqs_cis[0][pos] if hasattr(m, "freqs_cis") else m.rotary_emb(emb, pos)
        return rx.Ctx(emb=emb, extra=dict(freqs=fr), S=pos.shape[1], start=0)

    def new(self, parent, tokens):
        """A chain of new tokens after `parent`."""
        out = []
        for t in tokens:
            s = heapq.heappop(self.free)
            self.top = max(self.top, s + 1)
            self.tok[s], self.pos[s], self.depth[s], self.parent[s] = t, self.pos[parent] + 1, 0, parent
            self.sees[s] = self.sees[parent]
            self.sees[s, s] = True
            out.append(s)
            parent = s
        return out

    def drop(self, slots):
        for s in slots:
            heapq.heappush(self.free, int(s))

    def enter(self, slots, fresh=True):
        """Embeddings (and the layers before the block) of tokens; fresh: also their initial states."""
        s = np.asarray(slots)
        at, tok, pos = self.up(np.stack([s, self.tok[s], self.pos[s]]))
        ad = self.ad
        if not self.hug:
            x = ad.model.model.embed_tokens(tok)
            self.E[at] = self.H[at] = x
            return
        x = ad.model.transformer.wte(tok[None])
        if ad.emb_scale != 1:
            x = x * ad.emb_scale
        self.cache.pack(at, at * 0, None, self.up(self.sees[s, : self.top]), self.top)
        fr = self.ctx(x, pos[None]).extra["freqs"]
        for i, blk in enumerate(ad.model.transformer.prelude):
            x = blk(x, fr, torch.tensor(i), None, self.cache)
        self.E[at] = x[0]
        if fresh:
            self.H[at] = self.init[pos]

    def advance(self, slots, row=None):
        """One loop for every token in one call. row: all of them read and write the cache of this loop, whatever they have done."""
        s = np.asarray(slots)
        d = self.depth[s] if row is None else np.full(len(s), row)
        rows, r = np.unique(d, return_inverse=True)
        mask = np.zeros((len(s), len(rows), self.top), bool)
        mask[np.arange(len(s)), r] = self.sees[s, : self.top]
        at, pos, dd = self.up(np.stack([s, self.pos[s], d]))
        self.cache.pack(at, dd, self.up(rows), self.up(mask.reshape(len(s), -1)), self.top)
        emb = self.E[at][None]
        self.H[at] = self.ad.run_block(self.ad.teacher, self.H[at][None], self.ctx(emb, pos[None]), self.cache.P, self.cache)[0]
        self.depth[s] += 1
        self.stats["ticks"] += 1
        self.stats["col_loops"] += len(s)
        self.stats["width"] = max(self.stats["width"], len(s))

    def logits(self, slots):
        s = np.asarray(slots)
        at, pos = self.up(np.stack([s, self.pos[s]]))
        if self.hug:
            self.cache.pack(at, at * 0, None, self.up(self.sees[s, : self.top]), self.top)
        return self.ad.readout(self.H[at][None], self.ctx(self.E[at][None], pos[None]), self.cache)[0]

    def read(self, slots, held=None):
        """Next token of every slot; held: also by how many logits it leads these tokens."""
        lg = self.logits(slots)
        t = wf.pick(lg, self.temp, self.seed, self.pos[np.asarray(slots)].tolist())
        if held is None:
            return t.tolist()
        gap = lg.gather(1, t[:, None]) - lg.gather(1, torch.tensor(held, device=lg.device)[:, None])
        t, gap = torch.stack([t.double(), gap[:, 0].double()]).tolist()
        return list(map(int, t)), gap

    def result(self):
        t1 = wf.sync(self.ad)
        ad = self.ad
        return dict(tokens=self.toks, time_s=t1 - self.t0, decode_s=t1 - self.t_prompt,
                    text=ad.decode([t for t in self.toks if t not in ad.stop_ids]), **self.stats)


def copy_tail(context, limit, shortest, longest=4):
    """What followed the latest earlier occurrence of the longest suffix of the context (a string with one character per token)."""
    for n in range(min(longest, len(context) - 1), shortest - 1, -1):
        i = context.rfind(context[-n:], 0, len(context) - 1)
        if i >= 0:
            return [ord(c) for c in context[i + n:i + n + limit]]
    return []


# ======================================================================================================================
# One guess per position: restart on change, LoopCache, CopyLoop, LoopSkim
# ======================================================================================================================

def pipeline(e, checks, copies=0, shortest=1, rule="always"):
    """The tokens in flight form a chain, oldest first. After the loops in `checks`, each token's readout is compared with the token
    after it: a different one replaces it and everything behind it is dropped. The last token's readout starts the next one, together
    with up to `copies` tokens copied from the context, which are then checked like all others."""
    T, chain, head = e.T, [], e.toks[0]
    margin, patience = (0.0 if rule[0] in "ap" else float(rule)), int(rule[1:]) if rule[0] == "p" else 1
    context, seen = "".join(map(chr, e.ids + e.toks)), {}
    while e.running():
        if head is not None:
            t = time.perf_counter()
            tail = copy_tail(context[: len(e.ids) + len(e.toks) - 1] + "".join(chr(e.tok[s]) for s in chain) + chr(head), copies, shortest) if copies else []
            e.stats["host_s"] += time.perf_counter() - t
            fresh = e.new(chain[-1] if chain else e.last, [head] + tail)
            e.enter(fresh)
            chain, head = chain + fresh, None
        e.advance(chain)
        due = [i for i, s in enumerate(chain) if int(e.depth[s]) in checks]
        if not due:
            continue
        if rule == "always":
            top, gap = e.read([chain[i] for i in due]), None
        else:
            held = [int(e.tok[chain[i + 1]]) if i + 1 < len(chain) else 0 for i in due]
            top, gap = e.read([chain[i] for i in due], held)
        final = {}
        for j, (i, t) in enumerate(zip(due, top)):
            s, done = chain[i], e.depth[chain[i]] == T
            if done:
                final[i] = t
            if i + 1 == len(chain):
                head = t
                break
            if patience > 1:
                seen[s] = (t, seen[s][1] + 1) if s in seen and seen[s][0] == t else (t, 1)
            if e.tok[chain[i + 1]] == t:
                continue
            if not done and gap is not None and (gap[j] < margin or (patience > 1 and seen[s][1] < patience)):
                continue
            e.drop(chain[i + 1:])
            for x in chain[i + 1:]:
                seen.pop(x, None)
            del chain[i + 1:]
            head = t
            e.stats["restarts"] += 1
            break
        for i in sorted(final):
            e.last = chain[i]
            seen.pop(chain[i], None)
            if copies:
                context = context[: len(e.ids) + len(e.toks)] + chr(final[i])
            if not e.emit(final[i]):
                break
        del chain[: len(final)]


# ======================================================================================================================
# LoopSpec
# ======================================================================================================================

def loopspec(e, a, b):
    """Every branch proposes its top token after loop a, and after loop b another one if the top token has changed. A branch that has
    done all loops outputs its token and keeps only what descends from the proposal that equals it."""
    T, root = e.T, e.new(e.last, [e.toks[0]])[0]
    live, kids, first = [root], {root: []}, {}
    e.enter([root])

    def tree(s):
        out = [s]
        for x in out:
            out += kids[x]
        return out

    while e.running():
        e.advance(live)
        due = [s for s in live if int(e.depth[s]) in (a, b, T)]
        if not due:
            continue
        top, born = dict(zip(due, e.read(due))), []
        if e.depth[root] == T:
            t = top[root]
            if not e.emit(t):
                break
            e.last = root
            nxt = next((s for s in kids[root] if e.tok[s] == t), None)
            keep = set(tree(nxt)) if nxt is not None else set()
            gone = [s for s in live if s not in keep and s != root]
            e.drop(gone)
            for s in gone + [root]:
                kids.pop(s), first.pop(s, None)
            live = [s for s in live if s in keep]
            if nxt is None:
                nxt = e.new(root, [t])[0]
                kids[nxt] = []
                born.append(nxt)
                e.stats["restarts"] += 1
            root = nxt
        for s in due:
            if s in kids and e.depth[s] < T and s not in born:
                if e.depth[s] == a:
                    first[s] = top[s]
                elif top[s] == first[s]:
                    continue
                x = e.new(s, [top[s]])[0]
                kids[s].append(x)
                kids[x] = []
                born.append(x)
        if born:
            e.enter(born)
            live += born


# ======================================================================================================================
# LoopFill
# ======================================================================================================================

class Suffixes:
    """Texts that can be searched for all occurrences of a suffix (the suffix trees of the paper, as sorted positions per token)."""

    def __init__(self):
        self.a, self.n, self.at = np.full(4096, -1, np.int64), 0, {}

    def add(self, tokens):
        for t in tokens:
            if self.n == len(self.a):
                self.a = np.concatenate([self.a, np.full_like(self.a, -1)])
            self.a[self.n] = t
            self.at.setdefault(t, []).append(self.n)
            self.n += 1

    def tree(self, where, size):
        """The `size` most frequent continuations of these positions: [(index of the parent or -1, token, frequency, path score)]."""
        out, heap, k = [], [], 0

        def grow(where, parent, score):
            nonlocal k
            nx = where[where + 1 < self.n] + 1
            t = self.a[nx]
            nx, t = nx[t >= 0], t[t >= 0]
            if len(t):
                u, c = np.unique(t, return_counts=True)
                for i in np.argsort(-c, kind="stable")[:size]:
                    q = c[i] / len(where)
                    heapq.heappush(heap, (-score * q, k, parent, int(u[i]), q, nx[t == u[i]]))
                    k += 1

        grow(where, -1, 1.0)
        while heap and len(out) < size:
            s, _, parent, t, q, at = heapq.heappop(heap)
            out.append((parent, t, q, -s))
            if len(out) < size:
                grow(at, len(out) - 1, -s)
        return out

    def best(self, context, size, longest=64):
        """Of the trees of all matching suffixes, with at most min(size, length of the suffix) tokens, the one of the highest score."""
        where, best = np.array(self.at.get(context[-1], ()), np.int64), (0.0, [])
        where = where[where < self.n - 1]
        p = 1
        while len(where):
            more = where[where >= p]
            more = more[self.a[more - p] == context[-1 - p]] if p < min(longest, len(context)) else more[:0]
            if len(more) < len(where):  # otherwise a longer suffix with the same matches gives the same tree or a larger one
                t = self.tree(where, min(size, p))
                best = max(best, (sum(x[3] for x in t), t), key=lambda x: x[0])
            where, p = more, p + 1
        return best


def loopfill(e, a, b, earlier, N=16, Q=4, k=2):
    T, mine = e.T, Suffixes()
    mine.add(e.ids + e.toks)
    root = e.new(e.last, [e.toks[0]])[0]
    kids, weight, final, live = {root: {}}, {root: 1.0}, {}, [root]
    fresh = [root]

    def child(s, t, w):
        if t not in kids[s]:
            x = e.new(s, [t])[0]
            kids[s][t], kids[x], weight[x] = x, {}, w
            live.append(x)
            fresh.append(x)
        return kids[s][t]

    def path(s):
        out = []
        while s != root:
            out.append(int(e.tok[s]))
            s = int(e.parent[s])
        return e.ids + e.toks + out[::-1]

    def retrieve(s):
        ctx = path(s)
        got = []
        for parent, t, q, _ in max((x.best(ctx, Q) for x in (mine, earlier)), key=lambda x: x[0])[1]:
            got.append(child(s if parent < 0 else got[parent], t, min(1.0, q)))

    def remove(gone):
        gone = set(gone)
        for s in gone:
            q = int(e.parent[s])
            if q not in gone and q in kids:
                kids[q].pop(int(e.tok[s]), None)
        for s in gone:
            kids.pop(s), weight.pop(s), final.pop(s, None)
        e.drop(gone)
        live[:] = [s for s in live if s not in gone]
        fresh[:] = [s for s in fresh if s not in gone]

    def trim():
        score, order = {root: 1.0}, [root]
        for s in order:
            for x in kids[s].values():
                score[x] = score[s] * weight[x]
                order.append(x)
        rank = {s: i for i, s in enumerate(order)}  # parents come first among equals
        remove(sorted(order[1:], key=lambda s: (-score[s], rank[s]))[N:])

    def timed(f, *x):
        t = time.perf_counter()
        f(*x)
        e.stats["host_s"] += time.perf_counter() - t

    timed(retrieve, root)
    trim()
    while e.running():
        if fresh:
            e.enter(fresh)
            fresh.clear()
        e.advance([s for s in live if e.depth[s] < T])
        due = [s for s in live if int(e.depth[s]) in (a, b, T) and s not in final]
        if not due:
            continue
        lg, news = e.logits(due), []
        tops = wf.pick(lg, e.temp, e.seed, e.pos[np.asarray(due)].tolist())
        p, c = torch.softmax(lg, -1).topk(k)
        out = torch.cat([tops[:, None].double(), p.double(), c.double()], 1).tolist()
        for s, r in zip(due, out):
            if e.depth[s] == T:
                final[s] = int(r[0])
                continue
            for x in kids[s].values():
                weight[x] = 0.0
            for w, t in zip(r[1:1 + k], map(int, r[1 + k:])):
                old = kids[s].get(t)
                x = child(s, t, w)
                weight[x] = w
                if old is None:
                    news.append(x)
        moved = False
        while root in final:
            t = final[root]
            if not e.emit(t):
                return
            mine.add([t])
            e.last, moved = root, True
            nxt, keep = kids[root].pop(t, None), []
            if nxt is not None:
                keep = [nxt]
                for s in keep:
                    keep += kids[s].values()
            old = root
            ks = set(keep)
            remove([s for s in live if s not in ks and s != old])
            kids.pop(old), weight.pop(old), final.pop(old)
            live.remove(old)
            if nxt is None:
                nxt = e.new(old, [t])[0]
                kids[nxt] = {}
                live.append(nxt)
                fresh.append(nxt)
                e.stats["restarts"] += 1
            root = nxt
            weight[root] = 1.0
        trim()
        for s in dict.fromkeys([root] * moved + news):
            if s in kids:
                timed(retrieve, s)
        trim()


# ======================================================================================================================
# DAS-Wave
# ======================================================================================================================

def das(e, updates, rounds, width=32, start=2):
    """Drafts by refining a growing window in parallel, whose tokens read the last loop's cache of the text before them; then all loops
    on the window. Models with layers around the block only."""
    T = e.T
    while e.running():
        z = [e.toks[-1]] * start  # the anchor and provisional copies of it
        win = e.new(e.last, z)
        e.H[e.up(np.asarray(win))] = e.init[e.up(e.pos[np.asarray(win)])]
        for j in range(rounds):
            w = min(width, start + j)
            if len(win) < w:
                win += e.new(win[-1], [z[len(win)]])
                e.H[win[-1]] = e.init[int(e.pos[win[-1]])]
            e.tok[win] = z[: len(win)]
            e.enter(win, fresh=False)
            for _ in range(updates):
                e.advance(win, row=T - 1)
            z = [z[0]] + e.read(win)
        e.tok[win] = z[: len(win)]
        e.depth[win] = 0
        e.enter(win)
        for _ in range(T):
            e.advance(win)
        true, n = e.read(win), 0
        for i, t in enumerate(true):
            n = i + 1
            if not e.emit(t) or t != z[i + 1]:
                break
        e.stats["restarts"] += true[n - 1] != z[n]
        e.last = win[n - 1]
        e.drop(win[n:])


def decode(ad, ids, seed, T, max_new, stop_fn, policy, temp=0.0, earlier=None):
    name, *arg = policy.split("-")
    extra = dict(loopspec=300, loopfill=80, das=80).get(name, 12 * (T + 2))
    with torch.inference_mode():
        e = Engine(ad, ids, seed, T, max_new, stop_fn, temp, extra)
        F.scaled_dot_product_attention = wf._masked_sdpa
        try:
            if name == "pipe":
                pipeline(e, {k for k in range(1, T + 1) if k % int(arg[0]) == 0} | {T})
            elif name == "loopcache":
                pipeline(e, set(range(int(arg[0]), T + 1)), rule=arg[1])
            elif name == "copyloop":
                pipeline(e, {int(arg[0]), T}, copies=int(arg[1]), shortest=1)
            elif name == "loopskim":
                pipeline(e, checks_of_loopskim(int(arg[0]), T), copies=int(arg[1]), shortest=2)
            elif name == "loopspec":
                loopspec(e, int(arg[0]), int(arg[1]))
            elif name == "loopfill":
                loopfill(e, int(arg[0]), int(arg[1]), earlier or Suffixes(), *map(int, arg[2:]))
            elif name == "das":
                das(e, int(arg[0]), int(arg[1]))
            else:
                raise ValueError(policy)
        finally:
            e.cache.done()
            F.scaled_dot_product_attention = wf._sdpa
        return e.result()


def checks_of_loopskim(first, T):
    """Every loop on Ouro (at most four loops), every doubling of the loop count on the models with many loops."""
    return set(range(first, T + 1)) if T <= 4 else {first * 2 ** i for i in range(8) if first * 2 ** i < T} | {T}


def exp_prior(args):
    """Every decoder on the same prompts as plain decoding, all in one process on one GPU. LoopFill also searches the earlier answers of
    this benchmark, so the prompts of a benchmark belong into one run and stay in order."""
    ad, st, items, row, stop = wf.setup(args, "prior")
    T, earlier, warm = args.loops[0] if args.loops else ad.T, Suffixes(), False
    for f in sorted(st.dir.glob("runs-part*.parquet"), key=lambda f: f.stat().st_mtime):  # an interrupted run goes on
        d = pd.read_parquet(f)
        for t in d[d.policy == "plain"].tokens:
            earlier.add([int(x) for x in t.split()] + [-1])
    for ex, ids, seed in items():
        for _ in range(0 if warm else 2):  # the first calls of a process are slow
            wf.gen(ad, ids, seed, T, 60, None)
            for p in args.policies:
                decode(ad, ids, seed, T, 60, None, p)
        warm = True
        meta = dict(T=T, temp=0.0, n_prompt=len(ids), dtype=args.dtype, gpu=torch.cuda.get_device_name(0))
        ref = wf.gen(ad, ids, seed, T, args.max_new, stop)
        st.add("runs", row(ex, ref, policy="plain", same=1, **meta))
        for p in args.policies:
            g = decode(ad, ids, seed, T, args.max_new, stop, p, earlier=earlier)
            st.add("runs", row(ex, g, policy=p, same=int(g["tokens"] == ref["tokens"]), decode_s=g["decode_s"], host_s=g["host_s"],
                               **{k: g[k] for k in ("ticks", "col_loops", "restarts", "width")}, **meta))
        earlier.add(ref["tokens"] + [-1])


if __name__ == "__main__":
    fh.main(extra_exps=dict(prior=exp_prior), parser=wf.parser())
