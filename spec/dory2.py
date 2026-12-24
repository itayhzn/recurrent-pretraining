"""Dory2.0-4B (NVIDIA) in plain PyTorch, with caches addressed by (prompt, loop, position).

Written from NVIDIA's vLLM implementation (github.com/fladhak/vllm, branch dory2-rebase-20261103) and the weight names of the
checkpoint. Layers: an input block, a recurrent block that runs K times, an output block; each layer is one residual sublayer
(gated delta product, attention without positions, or MLP). Every loop has its own keys, values and recurrent state, so a
column of the wavefront only needs what the column to its left has already written at the same loop.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import run_experiments as rx

_sdpa = F.scaled_dot_product_attention


def rms(x, w, eps):
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


class Dory2(nn.Module):
    """The weights, as a flat dictionary of parameters, and the sublayers."""

    def __init__(self, path, device, dtype=torch.float32):
        super().__init__()
        from safetensors import safe_open

        c = self.cfg = json.load(open(os.path.join(path, "config.json")))
        self.nI, self.nR, self.nO, self.eps = c["n_input_layers"], c["n_recurrent_layers"], c["n_output_layers"], c["rms_norm_eps"]
        self.kinds, self.d, self.K = c["layer_types"], c["hidden_size"], c["n_recurrent_loops"]
        self.M, self.HV, self.V = c["linear_num_householder"], c["linear_num_value_heads"], c["linear_value_head_dim"]
        self.H, self.Kd = c["linear_num_key_heads"], c["linear_key_head_dim"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        raw = {}
        for f in sorted(set(json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"].values())):
            with safe_open(os.path.join(path, f), "pt", device=str(device)) as h:
                for k in h.keys():
                    raw[k.removeprefix("model.")] = h.get_tensor(k).to(dtype)
        for i, kind in enumerate(self.kinds):  # one matrix for all input projections of a sublayer
            m = f"layers.{i}.mixer."
            if kind == "linear_attention":
                raw[m + "in"] = torch.cat([raw.pop(m + f"{r}_proj.weight") for r in "zvkqba"])
                raw[m + "conv"] = raw.pop(m + "conv1d.weight")[:, 0].t().contiguous()  # [kernel, channels], newest token last
            elif kind == "full_attention":
                raw[m + "in"] = torch.cat([raw.pop(m + f"{r}_proj.weight") for r in "qkv"])
        self.w = nn.ParameterDict({k.replace(".", "/"): nn.Parameter(v, requires_grad=False) for k, v in raw.items()})
        self.P = {k.replace("/", "."): p for k, p in self.w.items()}  # the same parameters under their own names
        one = self.table(1)  # every table ends with the rows of the one-loop budget: K + 1 its loop, K + 2 its output block
        self.tables = {K: {k: [torch.cat(x) for x in zip(v, one[k])] for k, v in self.table(K).items()} for K in range(1, self.K + 1)}

    def lin(self, name, x, bias=False):
        return F.linear(x, self.P[name + ".weight"], self.P[name + ".bias"] if bias else None)

    # -------------------------------------------------------------------------------------------------- loop conditioning
    def table(self, K):
        """Conditioning vectors for a budget of K loops: rows 0..K-1 are the loops, row K is the output block."""
        dim, kmax = self.cfg["loop_conditioning_hidden_size"], self.cfg["loop_conditioning_max_loops"]
        dev = self.P["norm_f.weight"].device
        fr = torch.exp(-math.log(100.0) * torch.arange(dim // 2, device=dev, dtype=torch.float32) / (dim // 2)) * 100.0
        emb = lambda v: torch.cat([torch.cos(v * fr), torch.sin(v * fr)])  # noqa: E731
        P = {k: p.float() for k, p in self.P.items() if "loop_conditioning" in k or "loop_conditioner" in k or "loop_seam" in k}
        lin = lambda n, x: F.linear(x, P[n + ".weight"], P[n + ".bias"])  # noqa: E731
        c = torch.stack([torch.cat([emb((t + 1) / K if t < K else 1.0), emb(min(K, kmax) / kmax)]) for t in range(K + 1)])
        c = lin("loop_conditioner.mlp.2", F.silu(lin("loop_conditioner.mlp.0", c)))
        dt = self.P["norm_f.weight"].dtype
        out = {}
        for i in range(self.nI, len(self.kinds)):
            n = f"layers.{i}.loop_conditioning."
            out[i] = [x.to(dt) for x in (1 + lin(n + "gamma_head", c), lin(n + "beta_head", c), 1 + lin(n + "gate_head", c),
                                         lin(n + "adapter_gate", c))]
        first = torch.zeros(K + 1, 1, device=dev)
        first[0] = 1.0  # the exit of the first loop starts open, those of later loops closed
        s = "loop_seam."
        out["seam"] = [x.to(dt) for x in (1 + lin(s + "entry_gamma", c), lin(s + "entry_beta", c), lin(s + "input_mix", c),
                                          first + lin(s + "exit_gate", c))]
        return out

    # ---------------------------------------------------------------------------------------------------------- sublayers
    def layer(self, i, x, cache, cond):
        """x [rows, tokens, d]; cond: the conditioning vectors of each row, [rows, 1, d] each, or None in the input block."""
        n = f"layers.{i}."
        h = rms(x, self.P[n + "norm.weight"], self.eps)
        if cond is not None:
            scale, shift, gate, ag = cond
            h = scale * h + shift
            h = h + F.linear(ag * F.linear(h, self.P[n + "loop_conditioning.down_proj.weight"]), self.P[n + "loop_conditioning.up_proj.weight"])
        kind = self.kinds[i]
        if kind == "mlp":
            h = F.linear(F.relu(F.linear(h, self.P[n + "mixer.up_proj.weight"])).square(), self.P[n + "mixer.down_proj.weight"])
        elif kind == "full_attention":
            h = self.attention(i, h, cache)
        else:
            h = self.gdp(i, h, cache)
        return x + (h if cond is None else h * gate)

    def attention(self, i, h, cache):
        N, S, _ = h.shape
        q, k, v = F.linear(h, self.P[f"layers.{i}.mixer.in"]).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
        q = q.view(N, S, self.nh, self.hd).transpose(1, 2)
        k, v = (t.view(N, S, self.nkv, self.hd).transpose(1, 2) for t in (k, v))
        k, v, mask = cache.kv(i, k, v)
        if cache.packed:  # the tokens of all rows as one batch row, see DoryTree.kv
            q = q.transpose(0, 2)
        r = self.nh // self.nkv
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        o = _sdpa(q, k, v, attn_mask=mask, is_causal=mask is None and S > 1)
        if cache.packed:
            o = o.transpose(0, 2)
        return self.lin(f"layers.{i}.mixer.o_proj", o.transpose(1, 2).reshape(N, S, -1))

    def gdp(self, i, h, cache):
        """Gated delta product: per token one decay and M delta-rule updates of the state, then one read by the query."""
        N, S, _ = h.shape
        M, HV, V, H, Kd = self.M, self.HV, self.V, self.H, self.Kd
        n, D = f"layers.{i}.mixer.", HV * V
        C = M * D + (M + 1) * H * Kd
        z, c, b, a = F.linear(h, self.P[n + "in"]).split([D, C, M * HV, HV], -1)
        c = F.silu(cache.conv(i, c, self.P[n + "conv"])).float()
        v = c[..., : M * D].view(N, S, M, HV, V)
        kq = c[..., M * D:].reshape(N, S, M + 1, H, Kd)
        kq = kq / torch.sqrt(kq.pow(2).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b.float()).view(N, S, M, HV)
        g = -torch.exp(self.P[n + "A_log"].float()) * F.softplus(a.float() + self.P[n + "dt_bias"].float())
        o = cache.state(i, v, kq[:, :, :M], beta, g, kq[:, :, M]) * Kd ** -0.5  # [N, S, HV, V]
        y = (o.reshape(N, S, H, -1) * F.silu(z.float()).view(N, S, H, -1))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(N, S, D) * self.P[n + "norm.weight"].float()).to(h.dtype)
        return self.lin(n + "out_proj", y)


def delta_step(st, v, k, beta, g, r):
    """One token. st [N, HV, V, Kd] (changed in place), v [N, M, HV, V], k [N, M, H, Kd], beta [N, M, HV], g [N, HV]."""
    st *= torch.exp(g)[..., None, None]
    for s in range(v.shape[1]):
        ks = k[:, s].repeat_interleave(r, 1)[..., None]
        u = (v[:, s][..., None] - st @ ks) * beta[:, s][..., None, None]
        st += u @ ks.transpose(-1, -2)
    return st


def delta_chunk(H0, v, k, beta, g, q, r, size=128):
    """The same updates for all tokens of a prompt, `size` tokens at a time: the residuals of the updates in a chunk solve a
    triangular system. H0 [HV, V, Kd]; v [S, M, HV, V], k [S, M, H, Kd], beta [S, M, HV], g [S, HV], q [S, H, Kd]."""
    outs, M = [], v.shape[1]
    for a in range(0, v.shape[0], size):
        vv, kk, bb, gg, qq = (t[a:a + size] for t in (v, k, beta, g, q))
        n = vv.shape[0]
        kk, qq = kk.flatten(0, 1).transpose(0, 1), qq.transpose(0, 1)  # [H, nM, Kd], [H, n, Kd]
        c = gg.cumsum(0).t()  # [HV, n]
        cs = c.repeat_interleave(M, 1)  # decay up to and including each update
        KK = (kk @ kk.transpose(1, 2)).repeat_interleave(r, 0)  # [HV, nM, nM]
        dec = torch.exp((cs[:, :, None] - cs[:, None, :]).clamp(max=0))
        B = bb.flatten(0, 1).t()[..., None]  # [HV, nM, 1]
        A = torch.tril(B * dec * KK, -1)
        kr, qr = kk.repeat_interleave(r, 0), qq.repeat_interleave(r, 0)
        rhs = B * (vv.flatten(0, 1).transpose(0, 1) - torch.exp(cs)[..., None] * (kr @ H0.transpose(1, 2)))
        A.diagonal(dim1=1, dim2=2).fill_(1.0)
        U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)  # [HV, nM, V]
        # read of token t: after its last update
        qk = (qq @ kk.transpose(1, 2)).repeat_interleave(r, 0)  # [HV, n, nM]
        past = torch.arange(n * M, device=v.device)[None] < (torch.arange(n, device=v.device)[:, None] + 1) * M
        w = qk * torch.exp((c[:, :, None] - cs[:, None, :]).clamp(max=0)) * past
        outs.append((w @ U + torch.exp(c)[..., None] * (qr @ H0.transpose(1, 2))).transpose(0, 1))  # [n, HV, V]
        end = torch.exp(c[:, -1:] - cs)[..., None]
        H0 = torch.exp(c[:, -1])[:, None, None] * H0 + (end * U).transpose(1, 2) @ kr
    return torch.cat(outs), H0


def delta_few(H0, v, k, beta, g, r):
    """The updates of a few consecutive tokens from the state H0, solved together as in delta_chunk, with the state after every
    token: [S, HV, V, Kd]."""
    n, M = v.shape[:2]
    kr = k.flatten(0, 1).transpose(0, 1)  # [H, nM, Kd]
    KK, kr = (kr @ kr.transpose(1, 2)).repeat_interleave(r, 0), kr.repeat_interleave(r, 0)
    c = g.cumsum(0).t()
    cs = c.repeat_interleave(M, 1)
    B = beta.flatten(0, 1).t()[..., None]
    A = torch.tril(B * torch.exp((cs[:, :, None] - cs[:, None, :]).clamp(max=0)) * KK, -1)
    rhs = B * (v.flatten(0, 1).transpose(0, 1) - torch.exp(cs)[..., None] * (kr @ H0.transpose(1, 2)))
    U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)  # [HV, nM, V]
    past = torch.arange(n * M, device=v.device)[None] < (torch.arange(n, device=v.device)[:, None] + 1) * M
    w = torch.exp((c[:, :, None] - cs[:, None, :]).clamp(max=0)) * past  # [HV, n, nM]
    new = (w[:, :, None] * U.transpose(1, 2)[:, None]) @ kr[:, None]  # [HV, n, V, Kd]
    return (torch.exp(c)[..., None, None] * H0[:, None] + new).transpose(0, 1)


def delta_runs(H0, v, k, beta, g, past, r):
    """The updates of several runs of consecutive tokens, solved together, with the state after every token. H0 [runs, HV, V, Kd]; v
    [runs, S, M, HV, V] and so on; tokens that pad a shorter run have beta 0; past [S, S M]: which updates a token has seen.
    Only decays between two tokens appear (one token can decay by exp(-50)), so nothing overflows. Returns [runs, S, HV, V, Kd]."""
    M = v.shape[2]
    c = g.cumsum(1).transpose(1, 2)  # [runs, HV, S]
    cs = c.repeat_interleave(M, 2)
    dec = torch.exp((cs[..., :, None] - cs[..., None, :]).clamp(max=0))  # [runs, HV, S M, S M]
    kk = k.flatten(1, 2).transpose(1, 2)  # [runs, H, S M, Kd]
    A = (kk @ kk.transpose(2, 3)).repeat_interleave(r, 1)
    kr = kk.repeat_interleave(r, 1)
    B = beta.flatten(1, 2).transpose(1, 2)[..., None]  # [runs, HV, S M, 1]
    rhs = B * (v.flatten(1, 2).transpose(1, 2) - torch.exp(cs)[..., None] * (kr @ H0.transpose(2, 3)))
    u = torch.linalg.solve_triangular(B * dec * A, rhs, upper=False, unitriangular=True)  # reads the lower triangle only
    w = dec[:, :, M - 1::M] * past
    new = (w[..., None, :] * u.transpose(2, 3)[:, :, None]) @ kr[:, :, None]  # [runs, HV, S, V, Kd]
    return (torch.exp(c)[..., None, None] * H0[:, :, None] + new).transpose(1, 2)


class DoryCache:
    """Keys and values for all positions; recurrent states and convolution inputs only for the newest `ring` positions.
    Rows of a call: prompt b[r], loop depth[r], position pos[r]. A prompt pass is one row with all its tokens.
    draft: also keep the caches of the same model run with a budget of one loop; its rows have depth T."""

    def __init__(self, m, T, max_len, B=1, ring=None, draft=False):
        self.m, self.T, self.B, self.max_len, self.ring = m, T, B, max_len, ring or T + 4
        self.R, self.O = T + int(draft), 1 + int(draft)
        self.kvs, self.sts, self.cvs, self.last = {}, {}, {}, {}
        self.P = 0
        p = m.P["norm_f.weight"]
        self.dev, self.dt = p.device, p.dtype
        self.chunk = self.few = None
        self.packed = False

    def new(self, i, shape, dtype):
        R = 1 if i < self.m.nI else self.R if i < self.m.nI + self.m.nR else self.O
        return torch.zeros((R * self.B, *shape), dtype=dtype, device=self.dev)

    def rows(self, pos, depth, b=None):
        self.chunk, self.few, self.pos, self.depth = None, None, pos, depth
        self.b = torch.zeros_like(pos) if b is None else b
        self.lmax = int(pos.max()) + 1
        self.mask = (torch.arange(self.lmax, device=pos.device)[None] <= pos[:, None])[:, None, None, :]

    def prompt(self, n, depth, b=0):
        self.chunk, self.few, self.depth, self.b = n, None, depth, b

    def tokens(self, start, n, depth, b=0):
        """One row with n consecutive tokens that continue the cache at position start (n small: the states of all of them stay
        in the ring, so that decoding can go on from any of them)."""
        self.chunk, self.few, self.depth, self.b = None, (start, n), depth, b
        self.pos = torch.arange(start, start + n, device=self.dev)
        self.mask = torch.arange(start + n, device=self.dev)[None] <= self.pos[:, None]

    def begin(self, S):
        pass

    def advance(self):
        pass

    def done(self):
        pass

    def slot(self, i):
        """Row of the stores: one per prompt in the input block, one per loop in the recurrent block, and one (or two, with the
        draft's) in the output block."""
        if i < self.m.nI:
            return self.b
        return self.b * self.R + self.depth if i < self.m.nI + self.m.nR else self.b * self.O + (self.depth == self.T)

    def kv(self, i, k, v):
        if i not in self.kvs:
            self.kvs[i] = [self.new(i, (k.shape[1], self.max_len, k.shape[3]), k.dtype) for _ in range(2)]
        (K, V), s = self.kvs[i], self.slot(i)
        if self.chunk:
            K[s, :, : self.chunk], V[s, :, : self.chunk] = k[0], v[0]
            return k, v, None
        if self.few:
            a, n = self.few
            K[s, :, a: a + n], V[s, :, a: a + n] = k[0], v[0]
            return K[s: s + 1, :, : a + n], V[s: s + 1, :, : a + n], self.mask
        K[s, :, self.pos], V[s, :, self.pos] = k[:, :, 0], v[:, :, 0]
        return K[s, :, : self.lmax], V[s, :, : self.lmax], self.mask

    def conv(self, i, c, w):
        n = w.shape[0]
        if i not in self.cvs:
            self.cvs[i] = self.new(i, (self.ring + n - 1, c.shape[-1]), c.dtype)
        st, s = self.cvs[i], self.slot(i)
        W = st.shape[1]
        if self.chunk:
            for p in range(max(0, self.chunk - n + 1), self.chunk):
                st[s, p % W] = c[0, p]
            x = F.pad(c, (0, 0, n - 1, 0))
            return sum(x[:, j: j + self.chunk] * w[j] for j in range(n))
        if self.few:
            x = torch.cat([st[s, (self.pos[0] - torch.arange(n - 1, 0, -1, device=self.dev)) % W][None], c], 1)
            st[s, self.pos % W] = c[0]
            return sum(x[:, j: j + self.few[1]] * w[j] for j in range(n))
        out = c[:, 0] * w[-1]
        for j in range(1, n):
            out = out + st[s, (self.pos - j) % W] * w[-1 - j]
        st[s, self.pos % W] = c[:, 0]
        return out[:, None]

    def state(self, i, v, k, beta, g, q):
        if i not in self.sts:
            self.sts[i] = self.new(i, (self.ring, v.shape[3], v.shape[4], k.shape[-1]), torch.float32)
        st, s, r = self.sts[i], self.slot(i), v.shape[3] // k.shape[3]
        if self.chunk:
            out, H = delta_chunk(torch.zeros_like(st[0, 0]), v[0], k[0], beta[0], g[0], q[0], r)
            st[s, (self.chunk - 1) % self.ring] = H
            return out[None]
        if self.few:
            H = delta_few(st[s, (self.few[0] - 1) % self.ring], v[0], k[0], beta[0], g[0], r)
            st[s, self.pos % self.ring] = H
            return (H @ q[0].repeat_interleave(r, 1)[..., None])[..., 0][None]
        self.last[i] = (v[:, 0], k[:, 0], beta[:, 0], g[:, 0])
        H = delta_step(st[s, (self.pos - 1) % self.ring], *self.last[i], r)
        st[s, self.pos % self.ring] = H
        return (H @ q[:, 0].repeat_interleave(r, 1)[..., None])[..., 0][:, None]

    def fill(self, sel, loops, src):
        """After an early exit of the rows `sel` of the last call: skipped loops take over the keys, values and state updates
        that these rows produced in loop `src`."""
        b, pos = self.b[sel], self.pos[sel]
        for i in range(self.m.nI, self.m.nI + self.m.nR):
            for t in loops:
                d, s = b * self.R + t, b * self.R + src
                for X in self.kvs.get(i, ()):
                    X[d, :, pos] = X[s, :, pos]
                if i in self.sts:
                    X = self.cvs[i]
                    X[d, pos % X.shape[1]] = X[s, pos % X.shape[1]]
                    v, k, beta, g = (x[sel] for x in self.last[i])
                    X = self.sts[i]
                    X[d, pos % self.ring] = delta_step(X[d, (pos - 1) % self.ring], v, k, beta, g, v.shape[2] // k.shape[2])

    def fill_loops(self, loops, src):
        self.fill(torch.zeros(1, dtype=torch.long, device=self.dev), loops, src)


class DoryTree(DoryCache):
    """Cache for a tree of tokens of one prompt. Keys and values live in one slot per token, as in prior.PackCache, recurrent states and
    convolution inputs in a small pool of places. In one call, tokens may do the same loop as their parents: each such chain is a run,
    whose updates are solved together. A token that several chains share is computed in each of them and stored once."""

    def prompt(self, n, depth, b=0):  # its last tokens take the places 0 (the last one), 1, 2
        super().prompt(n, depth, b)
        self.packed = False

    def calls(self, slot, place, depth, parent, before, sees):
        """The rows of the next call. parent: the row of the parent if it does the same loop in this call, else -1. before [N, 3]: the
        places of the three tokens before each. sees [N, slots]: the slots that a token attends to."""
        N, chains, more = len(slot), [], set(parent)
        for r in range(N):
            if r not in more:
                c = [r]
                while parent[c[-1]] >= 0:
                    c.append(parent[c[-1]])
                chains.append(c[::-1])
        L, G = max(map(len, chains)), len(chains)
        self.solve = L > 1
        used = sorted(set(depth))
        ints = [slot, place, depth, [used.index(d) for d in depth], *zip(*before)]
        if self.solve:
            home = {r: (i, j) for i, c in enumerate(chains) for j, r in enumerate(c)}
            ints += [[home[r][0] for r in range(N)], [home[r][1] for r in range(N)]]
        x = torch.tensor(ints, device=self.dev)
        self.chunk, self.few, self.packed, self.b = None, None, True, x[0] * 0
        self.at, self.place, self.depth, which, self.before = x[0], x[1], x[2], x[3], x[4:7]
        if self.solve:
            self.home, M = (x[7], x[8]), self.m.M
            self.chain = torch.tensor([c + [0] * (L - len(c)) for c in chains], device=self.dev)
            self.real = torch.tensor([[1.0] * len(c) + [0.0] * (L - len(c)) for c in chains], device=self.dev)[..., None, None]
            self.past = torch.tensor([[float(j < (i + 1) * M) for j in range(L * M)] for i in range(L)], device=self.dev)
        see = torch.from_numpy(sees).to(self.dev)
        self.lmax = see.shape[1]
        full = lambda R, at: (see[:, None] & (at[:, None] == torch.arange(R, device=self.dev))[..., None]).reshape(1, 1, N, -1)  # noqa: E731
        o = slice(int(used[0] == self.T), 1 + int(used[-1] == self.T))  # in the output block: the model's caches, the draft's or both
        self.keys = dict(I=(slice(0, 1), see[None, None]), R=(x.new_tensor(used), full(len(used), which)),
                         O=(o, full(o.stop - o.start, (x[2] == self.T).long() - o.start)))

    def kv(self, i, k, v):
        if not self.packed:
            return super().kv(i, k, v)
        (K, V), s = self.kvs[i], self.slot(i)
        K[s, :, self.at], V[s, :, self.at] = k[:, :, 0], v[:, :, 0]
        at, mask = self.keys["I" if i < self.m.nI else "R" if i < self.m.nI + self.m.nR else "O"]
        return *(X[at, :, : self.lmax].transpose(0, 1).flatten(1, 2)[None] for X in (K, V)), mask

    def conv(self, i, c, w):
        s, n = self.slot(i), w.shape[0]
        if not self.packed:
            out = super().conv(i, c, w)
            for j in range(n - 1):
                self.cvs[i][s, j] = c[0, self.chunk - 1 - j]
            return out
        st = self.cvs[i]
        st[s, self.place] = c[:, 0]  # first, since a token may follow another one of the same call
        out = c[:, 0] * w[-1]
        for j in range(1, n):
            out = out + st[s, self.before[j - 1]] * w[-1 - j]
        return out[:, None]

    def state(self, i, v, k, beta, g, q):
        s, r = self.slot(i), v.shape[3] // k.shape[3]
        if not self.packed:
            out = super().state(i, v, k, beta, g, q)
            self.sts[i][s, 0] = self.sts[i][s, (self.chunk - 1) % self.ring].clone()
            return out
        st = self.sts[i]
        if self.solve:
            c, a = self.chain, self.chain[:, 0]
            H = delta_runs(st[s[a], self.before[0][a]], v[c, 0], k[c, 0], beta[c, 0] * self.real, g[c, 0], self.past, r)[self.home]
        else:
            H = delta_step(st[s, self.before[0]], v[:, 0], k[:, 0], beta[:, 0], g[:, 0], r)
        st[s, self.place] = H
        return (H @ q[:, 0].repeat_interleave(r, 1)[..., None])[..., 0][:, None]


class Dory2Like:
    """Adapter with the interface of the harness (see followup_flow.OuroLike)."""

    chat, think, own_cache = True, True, True

    def __init__(self, name):
        self.name = name

    def load(self, args):
        from transformers import PreTrainedTokenizerFast

        path = args.model_path
        self.tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(path, "tokenizer.json"))
        self.tok.chat_template = open(os.path.join(path, "chat_template.jinja")).read()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.model = Dory2(path, self.device).eval()
        self.teacher = self.model
        self.d, self.T, self.K = self.model.d, self.model.K, self.model.K
        self.stop_ids, self.pad_id = {2, 11}, 11

    def to_bf16(self):
        for p in self.model.parameters():
            p.data = p.data.to(torch.bfloat16)
        self.dtype = torch.bfloat16
        self.model.tables = {K: {k: [x.to(torch.bfloat16) for x in v] for k, v in t.items()} for K, t in self.model.tables.items()}

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)

    def tkey(self, t):
        return t

    def set_loops(self, K):
        self.K = K

    def new_cache(self, max_len, B=1, ring=None, draft=False):
        return DoryCache(self.model, self.K, max_len, B, ring, draft)

    def place(self, ctx, cache, depth):
        """Calls with a start position address the cache themselves; the wavefront sets its rows before each call."""
        if ctx.start is None:
            return
        if ctx.S > 1 and ctx.start > 0:
            cache.tokens(ctx.start, ctx.S, depth)
        elif ctx.S > 1:
            cache.prompt(ctx.S, depth, ctx.extra.get("b", 0))
        else:
            pos = torch.full((1,), ctx.start, device=self.device)
            cache.rows(pos, torch.full_like(pos, depth))

    def embed(self, ids, cache):
        x = self.model.P["embed_tokens.weight"][ids]
        for i in range(self.model.nI):
            x = self.model.layer(i, x, cache, None)
        return x

    def encode(self, ids_t, cache, start, b=0):
        ctx = rx.Ctx(emb=None, extra=dict(b=b), S=ids_t.shape[1], start=start)
        self.place(ctx, cache, 0)
        ctx.emb = self.embed(ids_t, cache)
        return ctx

    def init_state(self, ctx, seed, start):
        return ctx.emb

    def cond(self, key, rows):
        return [x[rows][:, None] for x in self.model.tables[self.K][key]]

    def run_block(self, blk, h, ctx, key, cache):
        m = self.model
        self.place(ctx, cache, key)
        rows = torch.full((1,), key, device=self.device) if cache.chunk or cache.few else cache.depth
        again = (rows > 0) & (rows < self.K)
        rows = torch.where(rows == self.K, self.K + 1, rows)
        scale, shift, mix, leave = self.cond("seam", rows)
        inp = h + ctx.emb
        x = scale * rms(inp, m.P["loop_seam.entry_norm.weight"], m.eps) + shift + mix * ctx.emb
        x = torch.where(again[:, None, None], x, inp)
        for i in range(m.nI, m.nI + m.nR):
            x = m.layer(i, x, cache, self.cond(i, rows))
        beta = torch.sigmoid(m.lin("state_update.proj", inp, True)) * F.softplus(m.P["state_update.base_alpha_raw"])
        return h + leave * beta * (x - h)

    def readout(self, h, ctx, cache, last_only=False, depth=0):
        m = self.model
        self.place(ctx, cache, depth)
        rows = self.K + 2 * torch.as_tensor(cache.depth == self.K, device=self.device).long().expand(h.shape[0])
        for i in range(m.nI + m.nR, len(m.kinds)):
            h = m.layer(i, h, cache, self.cond(i, rows))
        h = rms(h[:, -1:] if last_only else h, m.P["norm_f.weight"], m.eps)
        return F.linear(h, m.w["lm_head/weight"]).float()
