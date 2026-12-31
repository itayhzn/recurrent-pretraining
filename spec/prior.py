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
                     further parts after N, for controls: r (looks up copies again after every early readout, also behind tokens that
                     were already in the tree), cX (weight of a copy: X percent of its frequency, the paper starts at 70)
  wavecopy-E-P-N-S-G  our wavefront with copied tokens: checks after every E-th loop, drafts that are right with at least P percent, at
                     most N tokens per call, copies from S earlier places, G guesses per readout
                     (on Dory2.0 the draft row gives the guesses, and E has no meaning)
                     further parts, for ablations and controls: e (early readouts after loop E only), f (a guess keeps its first
                     confidence until the last loop), h (no lower limit of one half for the best guess), cX (copies are right with X
                     percent, whatever the length of the match), aX (or with m / (m + X) after a match of m tokens)
  loopfillx-...      LoopFill without the earlier answers
  lookup-K           prompt lookup decoding: up to K tokens copied from the context (suffixes of 3 to 1 tokens), all loops on all of them
  early-D-M          drafts M tokens one by one from the readout after loop D, then runs their other loops together
  das-U-J            DAS-Wave (2609.34538): J rounds of U loops on a growing window that reads the last loop's cache, then a full check

One engine runs all of them. A token in flight is a slot of the cache. A call has a single batch row with all tokens, whatever their
loops, and copies the keys and values of each loop once, however many tokens there are.
"""
from __future__ import annotations

import ctypes
import heapq
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import wavefront as wf
from wavefront import fh, ff, rx

NAMES = ("pipe", "loopspec", "loopcache", "copyloop", "loopskim", "loopfill", "das", "wavecopy", "lookup", "early")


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

    dory = False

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
        self.stats = dict(ticks=0, col_loops=0, restarts=0, width=0, host_s=0.0, reads=0, read_rows=0, new_tokens=0)
        self.at = [0]  # block calls before each output token (after the prompt)
        self.t_prompt = wf.sync(ad)
        self.stop = wf.is_stop(ad, self.toks, stop_fn)

    def up(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.ad.device)

    def running(self):
        return not self.stop and len(self.toks) < self.max_new

    def emit(self, t):
        self.toks.append(int(t))
        self.at.append(self.stats["ticks"])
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
        self.stats["new_tokens"] += len(tokens)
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
        self.stats["reads"] += 1
        self.stats["read_rows"] += len(s)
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
        return dict(tokens=self.toks, at=self.at, time_s=t1 - self.t0, decode_s=t1 - self.t_prompt,
                    text=ad.decode([t for t in self.toks if t not in ad.stop_ids]), **self.stats)


class DoryEngine(Engine):
    """The same for Dory2.0. Its loops are only readable after the last one, so a new token also runs as a draft: the same model with a
    budget of one loop, in caches of its own. The readout after loop 1 is that of the draft. Only for `wavecopy`, and without the draft
    for `lookup`."""

    dory = True

    def __init__(self, ad, ids, seed, T, max_new, stop_fn, temp, extra, draft=True):
        self.draft = draft
        self.ad, self.seed, self.T, self.temp, self.max_new, self.stop_fn = ad, seed, T, temp, max_new, stop_fn
        self.ids, self.toks, dev = list(ids), [], ad.device
        n0, self.S, places = len(ids), len(ids) + max_new + extra + 1, extra
        wf.set_loops(ad, T)
        self.t0 = wf.sync(ad)
        c = self.cache = wf.d2.DoryTree(ad.model, T, self.S, ring=places, draft=True)
        ctx = ad.encode(torch.tensor([self.ids], device=dev), c, 0)
        h = ff.teacher_states(ad, ctx, ctx.emb, T, (), c)[0]
        self.toks.append(int(wf.pick(ad.readout(h, ctx, c, True)[:, -1], temp, seed, [n0 - 1])))
        if draft:
            ad.readout(ad.run_block(ad.teacher, ctx.emb, ctx, T, c), ctx, c, True, depth=T)  # the prompt in the draft's caches
        self.H = torch.zeros(self.S, 1, ad.d, device=dev, dtype=h.dtype)
        self.E, self.D = torch.zeros_like(self.H), torch.zeros_like(self.H)  # D: states of the draft
        self.tok, self.pos, self.depth, self.parent, self.place = (np.zeros(self.S, np.int64) for _ in range(5))
        self.before = np.zeros((self.S, 3), np.int64)
        self.sees = np.zeros((self.S, self.S), bool)
        self.sees[n0 - 1, :n0] = True
        self.pos[n0 - 1], self.before[n0 - 1] = n0 - 1, (1, 2, 2)
        self.free, self.places, self.done = list(range(n0, self.S)), list(range(3, places)), [2, 1, 0]
        self._last, self.top = n0 - 1, n0
        self.stats = dict(ticks=0, col_loops=0, restarts=0, width=0, host_s=0.0, reads=0, read_rows=0, new_tokens=0)
        self.at = [0]  # block calls before each output token (after the prompt)
        self.call = rx.Ctx(emb=None, extra={}, S=1, start=None)
        self.t_prompt = wf.sync(ad)
        self.stop = wf.is_stop(ad, self.toks, stop_fn)

    @property
    def last(self):
        return self._last

    @last.setter
    def last(self, s):  # a token is final: of these, only the newest three are still read by the convolutions
        self._last = s
        self.done.append(int(self.place[s]))
        self.places.append(self.done.pop(0))

    def new(self, parent, tokens):
        out = super().new(parent, tokens)
        for s in out:
            p = self.parent[s]
            self.place[s], self.before[s] = self.places.pop(), (self.place[p], *self.before[p, :2])
        return out

    def drop(self, slots):
        super().drop(slots)
        self.places += [int(self.place[s]) for s in slots]

    def rows(self, slots, depth):
        """Tells the cache the rows of the next call."""
        row = {(s, d): r for r, (s, d) in enumerate(zip(slots, depth))}
        s = np.asarray(slots)
        self.cache.calls(slots, self.place[s].tolist(), depth, [row.get((int(p), d), -1) for p, d in zip(self.parent[s], depth)],
                         self.before[s].tolist(), self.sees[s, : self.top])

    def enter(self, slots, fresh=True):
        slots = list(map(int, slots))
        self.rows(slots, [0] * len(slots))
        at, tok = self.up(np.stack([slots, self.tok[slots]]))
        self.E[at] = self.H[at] = self.ad.embed(tok[:, None], self.cache)

    def advance(self, slots, row=None):
        slots = list(map(int, slots))
        fresh, n = [s for s in slots if self.depth[s] == 0 and self.draft], len(slots)
        self.rows(slots + fresh, self.depth[slots].tolist() + [self.T] * len(fresh))
        at = self.cache.at
        self.call.emb = self.E[at]
        h = self.ad.run_block(self.ad.teacher, self.H[at], self.call, 0, self.cache)
        self.H[at[:n]] = h[:n]
        if fresh:
            self.D[at[n:]] = h[n:]
        self.depth[slots] += 1
        self.stats["ticks"] += 1
        self.stats["col_loops"] += len(at)
        self.stats["width"] = max(self.stats["width"], len(at))

    def logits(self, slots):
        slots = list(map(int, slots))
        self.stats["reads"] += 1
        self.stats["read_rows"] += len(slots)
        end = [bool(self.depth[s] == self.T) for s in slots]
        self.rows(slots, [0 if x else self.T for x in end])
        at = self.cache.at
        h = torch.where(torch.tensor(end, device=at.device)[:, None, None], self.H[at], self.D[at])
        return self.ad.readout(h, self.call, self.cache)[:, -1]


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

def pipeline(e, checks, copies=0, shortest=1, rule="always", longest=4):
    """The tokens in flight form a chain, oldest first. After the loops in `checks`, each token's readout is compared with the token
    after it: a different one replaces it and everything behind it is dropped. The last token's readout starts the next one, together
    with up to `copies` tokens copied from the context, which are then checked like all others."""
    T, chain, head = e.T, [], e.toks[0]
    margin, patience = (0.0 if rule[0] in "ap" else float(rule)), int(rule[1:]) if rule[0] == "p" else 1
    context, seen = "".join(map(chr, e.ids + e.toks)), {}
    while e.running():
        if head is not None:
            t = time.perf_counter()
            tail = copy_tail(context[: len(e.ids) + len(e.toks) - 1] + "".join(chr(e.tok[s]) for s in chain) + chr(head), copies, shortest, longest) if copies else []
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


def early(e, d, m):
    """Self-speculation from an early loop: drafts m tokens one after the other with d loops each, then runs the other loops on all of them
    and on the last draft, and keeps the drafts up to the first wrong one."""
    T, head = e.T, e.toks[0]
    while e.running():
        chain = []
        for i in range(m + 1):
            s = e.new(chain[-1] if chain else e.last, [head])
            e.enter(s)
            chain += s
            for _ in range(d):
                e.advance(s)
            if i < m:
                head = e.read(s)[0]
        for _ in range(T - d):
            e.advance(chain)
        true, n = e.read(chain), 0
        for i, t in enumerate(true):
            n = i + 1
            if not e.emit(t) or (i < m and t != int(e.tok[chain[i + 1]])):
                break
        e.stats["restarts"] += n <= m
        e.last, head = chain[n - 1], true[n - 1]
        e.drop(chain[n:])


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


def loopfill(e, a, b, earlier, N=16, Q=4, k=2, again=False, c=1.0):
    """again: a lookup behind every token that an early readout proposes, not only behind those that are new in the tree. c: factor on the
    frequency of a copy."""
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
            if not e.free:  # only close to the token limit; the tree is cut to N tokens right after this
                break
            got.append(child(s if parent < 0 else got[parent], t, min(1.0, c * q)))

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
        p, best = torch.softmax(lg, -1).topk(k)
        out = torch.cat([tops[:, None].double(), p.double(), best.double()], 1).tolist()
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
                if old is None or again:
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


# ======================================================================================================================
# Our wavefront with copied tokens
# ======================================================================================================================

class Draft:
    """A token in flight: w is the current estimate that it is right, given that its parent is."""
    __slots__ = ("tok", "parent", "kids", "w", "slot", "depth")

    def __init__(self, tok, parent, w):
        self.tok, self.parent, self.kids, self.w, self.slot, self.depth = tok, parent, {}, w, None, 0


def copies_of(context, length, sources, shortest=1, longest=8):
    """Up to `sources` continuations of the context that start with different tokens, those of the longest matching suffixes first and
    the latest ones first among equals: [(tokens, length of the match)]."""
    out, seen, n = [], set(), len(context)
    for m in range(min(longest, n - 1) if sources else 0, shortest - 1, -1):
        i = context.rfind(context[-m:], 0, n - 1)
        while i >= 0:
            c = context[i + m]
            if c not in seen:
                seen.add(c)
                k = m
                while k < 32 and k < n - 1 and i + m - k > 0 and context[i + m - k - 1] == context[-k - 1]:
                    k += 1
                out.append(([ord(x) for x in context[i + m:i + m + length]], k))
                if len(out) == sources:
                    return out
            i = context.rfind(context[-m:], 0, i + m - 1)
    return out


def wavecopy(e, checks, least, most, sources, guesses, length=8, freeze=False, floor=0.5, trust=lambda m: m / (m + 2)):
    """The wavefront as a tree of drafts. A draft comes from an early readout of its parent, with the probability it has there, or is
    copied from what followed the same m tokens earlier in the text, with probability m / (m + 2). Every later readout of the parent
    replaces the estimate. A draft stays in flight as long as it is right with probability `least` (the product along its path); at most
    `most` tokens run in one call. The output is that of the last loop, as always. A sample is the best token of the logits plus noise that is
    known in advance, so with a temperature the readouts are those noisy logits.
    freeze: the first estimate stays until the last loop. floor: least estimate of the best guess. trust: estimate of a copy."""
    T, root, clock = e.T, Draft(e.toks[0], None, 1.0), time.perf_counter
    context = "".join(map(chr, e.ids))  # the text before the root

    def score(d):
        s = 1.0
        while d is not root:
            s, d = s * d.w, d.parent
        return s

    def child(d, t, w):
        x = d.kids.get(t)
        if x is None:
            x = d.kids[t] = Draft(t, d, w)
            return x, True
        x.w = max(x.w, w)
        return x, False

    def search(d):
        s, path, x = score(d), [], d
        if s < least:
            return
        while x is not None:
            path.append(chr(x.tok))
            x = x.parent
        for tokens, m in copies_of(context + "".join(path[::-1]), length, sources):
            x, p = d, s
            for t in tokens:
                p *= trust(m)
                if p < least:
                    break
                x, _ = child(x, t, trust(m))
                m += 1

    t0 = clock()
    search(root)
    while e.running():
        # the drafts worth their place, parents first
        order, todo = [], [(1.0, root)]
        for s, d in todo:
            order.append((s, d))
            todo += [(s * x.w, x) for x in d.kids.values()]
        order.sort(key=lambda x: -x[0])
        keep, live, new = set(), [], []
        for s, d in order:
            if d is root or (s >= least and d.parent in keep and (d.depth == T or len(live) < most)):
                keep.add(d)
                if d.depth < T:
                    live.append(d)
                if d.slot is None:
                    d.slot = e.new(e.last if d is root else d.parent.slot, [d.tok])[0]
                    new.append(d.slot)
            else:
                d.parent.kids.pop(d.tok, None)
                if d.slot is not None:
                    e.drop([d.slot])
        e.stats["host_s"] += clock() - t0
        if new:
            e.enter(new)
        e.advance([d.slot for d in live])
        for d in live:
            d.depth += 1
        due = [d for d in live if d.depth in checks]
        if not due:
            t0 = clock()
            continue
        # every readout: the next token, the best guesses with their probabilities, and the probabilities of the drafts that follow
        lg, slots = e.logits([d.slot for d in due]), [d.slot for d in due]
        held = max(1, max(len(d.kids) for d in due))
        kids = torch.tensor([list(d.kids) + [0] * (held - len(d.kids)) for d in due], device=lg.device)
        if e.temp:
            lg = lg + e.temp * wf.gumbel(lg, e.seed, e.pos[np.asarray(slots)].tolist())
        top, prob = lg.argmax(-1), torch.softmax(lg, -1)
        p, c = prob.topk(guesses)
        out = torch.cat([top[:, None].double(), p.double(), c.double(), prob.gather(1, kids).double()], 1).tolist()
        t0, fresh = clock(), []
        for d, r in zip(due, out):
            if d.depth == T:
                t = int(r[0])
                for x in d.kids.values():
                    x.w = 0.0
                x, made = child(d, t, 1.0)
                if made:
                    fresh.append(x)
                continue
            if not freeze:
                for x, w in zip(d.kids.values(), r[1 + 2 * guesses:]):
                    x.w = w
            s = score(d)
            for i in range(guesses):
                w = max(r[1], floor) if i == 0 else r[1 + i]  # the best guess is right at least half of the time
                if s * w >= least and not (freeze and int(r[1 + guesses + i]) in d.kids):
                    x, made = child(d, int(r[1 + guesses + i]), w)
                    if made:
                        fresh.append(x)
        while root.depth == T:
            nxt = next(x for x in root.kids.values() if x.w == 1.0)
            if not e.emit(nxt.tok):
                return
            e.stats["restarts"] += nxt.slot is None  # nobody had guessed it
            gone = [x for x in root.kids.values() if x is not nxt]
            for x in gone:
                gone += x.kids.values()
            e.drop([x.slot for x in gone if x.slot is not None])
            dead = set(gone)
            fresh = [x for x in fresh if x not in dead]
            context, e.last = context + chr(root.tok), root.slot
            root, nxt.parent, nxt.w = nxt, None, 1.0
        for d in fresh:
            search(d)


def decode(ad, ids, seed, T, max_new, stop_fn, policy, temp=0.0, earlier=None):
    name, *arg = policy.split("-")
    if name == "wavecopy":
        most, more = int(arg[2]), arg[5:]
        P = int(arg[1]) / 100 or 1e-12  # 0: no threshold, only the impossible ones leave
        flag = {x[0]: x[1:] for x in more}
        kw = dict(freeze="f" in flag, floor=0.0 if "h" in flag else 0.5)
        if "c" in flag:
            kw["trust"] = lambda m: int(flag["c"]) / 100
        if "a" in flag:
            kw["trust"] = lambda m: m / (m + int(flag["a"]))
    if name in ("draft", "spec", "restart", "fixed"):  # decoders of wavefront.py
        return dict(wf.wave_gen(ad, ids, seed, T, max_new, stop_fn, policy, temp=temp), host_s=0.0)
    extra = dict(loopspec=300, loopfill=80, loopfillx=80, das=80, wavecopy=160).get(name, 12 * (T + 2))
    if name.startswith("loopfill") and len(arg) > 2:
        extra += 2 * int(arg[2]) + 400 * ("r" in arg[3:])
    if name == "wavecopy" and (P < 0.05 or most > 32):
        extra = 600
    with torch.inference_mode():
        e = (DoryEngine if isinstance(ad, wf.d2.Dory2Like) else Engine)(ad, ids, seed, T, max_new, stop_fn, temp, extra,
                                                                               **(dict(draft=False) if name == "lookup" and isinstance(ad, wf.d2.Dory2Like) else {}))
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
            elif name in ("loopfill", "loopfillx"):
                loopfill(e, int(arg[0]), int(arg[1]), (name == "loopfill" and earlier) or Suffixes(), *map(int, arg[2:3]), again="r" in arg[3:],
                         c=next((int(x[1:]) / 100 for x in arg[3:] if x[0] == "c"), 1.0))
            elif name == "lookup":
                pipeline(e, {T}, copies=int(arg[0]), longest=3)
            elif name == "early":
                early(e, int(arg[0]), int(arg[1]))
            elif name == "wavecopy":
                checks = {1, T} if e.dory else {int(arg[0]), T} if "e" in flag else {k for k in range(1, T + 1) if k % int(arg[0]) == 0} | {T}
                wavecopy(e, checks, P, *map(int, arg[2:5]), **kw)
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
    ad, st, items, row, stop = wf.setup(args, args.exp)
    skipped = {ex["id"] for ex in wf.bm.test_set(args, args.bench, args.n)[: args.skip]}
    T, earlier, warm = args.loops[0] if args.loops else ad.T, Suffixes(), False
    for f in sorted(st.dir.glob("runs-part*.parquet"), key=lambda f: f.stat().st_mtime):  # an interrupted run goes on
        d = pd.read_parquet(f)
        for t in d[d.policy == "plain"].tokens:
            earlier.add([int(x) for x in t.split()] + [-1])
    for ex, ids, seed in items():
        if ex["id"] in skipped:
            continue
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


def full_set(args, bench):
    """Every question of the published test set: first the prompts of `test_set` in their order (balanced over tasks and subjects), then
    those that its own split leaves out, in hashed order. MMLU's development and validation questions stay out."""
    first = wf.bm.test_set(args, bench, 10**6)
    have = {e["id"] for e in first}
    rest = [e for e in wf.fa.load2(args.data, bench) if e["id"] not in have and (bench != "mmlu" or e["id"].startswith("mmlu-test-"))]
    out = first + wf.rx.ordered_sample(rest, len(rest))
    size = dict(gsm8k=1319, svamp=1000, bbh=6511, mmlu=14042, ifeval=541)[bench]
    if len(out) != size or len({e["id"] for e in out}) != size:
        raise ValueError(f"{bench}: {len(out)} questions instead of {size}")
    if args.tasks:  # all questions of these tasks or subjects only
        if missing := set(args.tasks) - {e["task"] for e in out}:
            raise ValueError(f"{bench} has no {missing}")
        out = [e for e in out if e["task"] in args.tasks]
    return out


def compact(st):
    """One result file instead of many small ones (the shared disk limits the number of files)."""
    fs = sorted(st.dir.glob("runs-part*.parquet"))
    if len(fs) > 1:
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d.to_parquet(st.dir / "all.tmp", index=False)
        if len(pd.read_parquet(st.dir / "all.tmp", columns=["policy"])) != len(d):
            raise OSError("incomplete result file")
        os.replace(st.dir / "all.tmp", fs[0])
        for f in fs[1:]:
            f.unlink()


class Meter:
    """Energy (the counter of the GPU, in joules) and peak memory of one decoding run."""

    def __init__(self):
        self.h = None
        try:
            self.lib, h = ctypes.CDLL("libnvidia-ml.so.1"), ctypes.c_void_p()
            uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
            if self.lib.nvmlInit_v2() == 0 and self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(h)) == 0:
                self.h = h
        except (OSError, AttributeError) as x:
            wf.log(f"no energy counter: {x}")

    def joules(self):
        v = ctypes.c_ulonglong()
        ok = self.h is not None and self.lib.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(v)) == 0
        return v.value / 1000 if ok else float("nan")

    def run(self, f):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        m, e = torch.cuda.memory_allocated(), self.joules()
        g = f()
        torch.cuda.synchronize()
        g.update(energy_j=self.joules() - e, peak_gb=torch.cuda.max_memory_allocated() / 1e9, base_gb=m / 1e9)
        return g


def cpu_share(root="/sys/devices/system/cpu"):
    """The lowest share of its maximum clock that a processor core of this node may use (1 without a limit, nan if unknown). Decoding waits
    for the processor, so timings under a limit are not comparable with others."""
    top = {f.parent: int(f.read_text()) for f in Path(root).glob("cpu[0-9]*/cpufreq/cpuinfo_max_freq")}
    return min((int((d / "scaling_max_freq").read_text()) / m for d, m in top.items()), default=float("nan"))


def wait_for_cpu(least, pause=60):
    """Returns once the processors may use at least this share of their maximum clock (0: at once)."""
    told = False
    while least and not (x := cpu_share()) >= least:
        if not told:
            wf.log(f"processor limited to {x:.2f} of its maximum clock, waiting for {least}")
        told = True
        time.sleep(pause)
    if told:
        wf.log(f"processor at {cpu_share():.2f} of its maximum clock, going on")


def exp_full(args):
    """All decoders on one block of a whole benchmark. Every question is answered by all of them in the same process, in an order drawn
    per question, so that all comparisons are paired. One row per question and decoder:
      correct, pred, same      answer (IFEval is scored later from the text), and whether the tokens equal those of plain decoding
      time_s, decode_s         seconds with and without the prompt pass, and host_s of it for lookups in earlier text
      ticks, col_loops         block calls one after the other after the prompt pass, and loops summed over all tokens in them
      reads, read_rows         readouts, likewise; new_tokens: tokens that entered; restarts; width: most tokens in one call
      calls_at                 block calls between consecutive output tokens
      energy_j, peak_gb        energy of the GPU, peak memory (base_gb: before the run)
      ended                    whether the answer ended before the token limit
      cpu_share                share of its maximum clock that the processor may use (lowest value before and after the question)
    Texts equal to those of plain decoding are not stored again."""
    wf.bm.test_set = _chosen(args)
    wait_for_cpu(args.cpu_share)  # before the model takes memory on the GPU
    ad, st, items, row, stop = wf.setup(args, args.exp)
    if args.go_on:
        ad.stop_ids, stop = set(), None
    T, earlier, warm, meter, temp = args.loops[0] if args.loops else ad.T, Suffixes(), False, Meter(), args.temps[0]
    for f in sorted(st.dir.glob("runs-part*.parquet"), key=lambda f: f.stat().st_mtime):  # an interrupted run goes on
        d = pd.read_parquet(f)
        for t in d[d.policy == "plain"].tokens:
            earlier.add([int(x) for x in t.split()] + [-1])
    for ex, ids, seed in items():
        def one(p, n, stop):
            if p == "plain":
                return dict(wf.gen(ad, ids, seed, T, n, stop, temp=temp), host_s=0.0)
            return decode(ad, ids, seed, T, n, stop, p, temp=temp, earlier=earlier)

        for _ in range(0 if warm else 2):  # the first calls of a process are slow
            for p in ["plain", *args.policies]:
                one(p, 60, None)
        warm, got, start = True, {}, {}
        order = [["plain", *args.policies][i] for i in np.random.default_rng(seed).permutation(1 + len(args.policies))]
        while True:
            wait_for_cpu(args.cpu_share)
            share = cpu_share()
            for p in order:
                start[p] = time.time()
                got[p] = meter.run(lambda: one(p, args.max_new, stop))
            share = min(share, cpu_share())
            if not args.cpu_share or share >= args.cpu_share:
                break
            wf.log(f"{ex['id']}: the processor was limited meanwhile, once more")
        ref = got["plain"]
        n = len(ref["tokens"])
        ref.update(ticks=T * (n - 1), col_loops=T * (n - 1), reads=n - 1, read_rows=n - 1, new_tokens=n - 1, restarts=0, width=1, at=range(0, T * n, T))
        for p, g in got.items():
            same = int(g["tokens"] == ref["tokens"])
            assert len(g["at"]) >= len(g["tokens"]), p
            r = row(ex, g, policy=p, same=same, T=T, temp=temp, n_prompt=len(ids), task=ex.get("task", args.bench), order=order.index(p), started=start[p],
                    ended=int(wf.is_stop(ad, g["tokens"], stop)), calls_at=" ".join(map(str, np.diff(np.array(g["at"][: len(g["tokens"])])))),
                    decode_s=g.get("decode_s", float("nan")), max_new=args.max_new, dtype=args.dtype, gpu=torch.cuda.get_device_name(0),
                    node=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID", ""), cpu_share=share,
                    **{k: g.get(k, float("nan")) for k in ("host_s", "ticks", "col_loops", "reads", "read_rows", "new_tokens", "restarts", "width",
                                                            "energy_j", "peak_gb", "base_gb")})
            st.add("runs", dict(r, tokens="", text="") if same and p != "plain" else r)
        earlier.add(ref["tokens"] + [-1])
    compact(st)


def exp_fullacc(args):
    """Accuracy of plain decoding on one block of a whole benchmark, many prompts at once."""
    wf.bm.test_set = _chosen(args)
    wf.exp_batch(args)


def exp_cut(args):
    """Accuracy of plain decoding under a larger token limit: answers that ended in earlier runs are copied, those that hit the limit go on
    from their saved tokens, and questions without an earlier answer are decoded from the start. --sources: tags of the earlier runs,
    without the task (`full` runs count with their plain answers). Greedy only. The new tokens come from the first of --policies, whose output
    is that of plain decoding."""
    wf.bm.test_set = _chosen(args)
    ad, st, items, row, _ = wf.setup(args, "closed")
    batch = {ex["id"]: (ex, ids) for ex, ids, _ in items(mark=False)}
    if not batch:
        return
    sx = "-" + "-".join(args.tag.split("-")[1:]) if "-" in args.tag else ""
    old = {}
    for f in sorted(f for t in args.sources for x in dict.fromkeys((t, t + sx)) for k in ("closed", "full")
                    for f in Path(args.out).glob(f"{k}_{args.bench}_{args.protocol}_{x}/*/runs-part*.parquet")):
        d = pd.read_parquet(f)
        d = d[(d.policy == "plain") if "policy" in d else (d.kind == "fixed")]
        old.update({(i, int(T)): list(map(int, t.split())) for i, T, t in zip(d.example_id, d["T"], d.tokens) if i in batch and t})
    for T in args.loops:
        toks = {i: old.get((i, T), []) for i in batch}
        go = sorted((i for i, t in toks.items() if not t or (t[-1] not in ad.stop_ids and len(t) < args.max_new)), key=lambda i: len(toks[i]))
        wf.log(f"T={T}: {len(go)} of {len(toks)} answers go on, {sum(not t for t in toks.values())} of them from the start")
        for n, i in enumerate(go):
            g = decode(ad, batch[i][1] + toks[i], 0, T, args.max_new - len(toks[i]), None, args.policies[0])
            toks[i] = (toks[i] + g["tokens"])[: args.max_new]
            wf.log(f"T={T}: {n + 1}/{len(go)}, {len(g['tokens'])} more tokens in {g['time_s']:.0f} s")
        for i, t in toks.items():
            st.add("runs", row(batch[i][0], dict(tokens=t, text="", time_s=0.0), kind="fixed", T=T, eps=0.0, mean_loops=float(T), wave=0, ticks=0,
                               col_loops=0, restarts=0, n_prompt=len(batch[i][1]), before=len(old.get((i, T), []))))
    for i in batch:
        st.example_done(i, flush_every=10**6)
    st.finish({})


def _chosen(args):
    exs, bench = full_set(args, args.bench), args.bench

    def test_set(_, b, n):
        assert b == bench
        return exs[:n]
    return test_set


if __name__ == "__main__":
    ap = wf.parser()
    ap.add_argument("--skip", type=int, default=0, help="leave out the first prompts, which belong to the results (to choose settings)")
    ap.add_argument("--tasks", nargs="*", default=[], help="full, fullacc: only these tasks of BBH or subjects of MMLU")
    ap.add_argument("--go-on", action="store_true", help="full: decode up to the token limit, past the end of the answer")
    ap.add_argument("--cpu-share", type=float, default=0.0, help="full: wait while the processor may use less than this share of its maximum clock")
    ap.add_argument("--sources", nargs="*", default=[], help="cut: tags of the earlier runs")
    fh.main(extra_exps=dict(prior=exp_prior, copy=exp_prior, full=exp_full, fullacc=exp_fullacc, cut=exp_cut), parser=ap)
