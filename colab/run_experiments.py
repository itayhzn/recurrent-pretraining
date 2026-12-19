#!/usr/bin/env python3
"""
Curvature-Aware Acceleration in Latent Reasoning -- one-shot experiment runner.

Implements the feasibility study in context/preliminary-hypotheses-and-experiments.md:
  E0  instrumentation sanity checks (G0) + baseline accuracy / depth sweeps
  E1  offline trajectory geometry and persistence / linear / quadratic prediction
  E2  past-only selectivity: calibrated risk policies vs depth / speed controls (G2)
  E3  problem-level difficulty associations + perturbation-based causal importance
  E4  single-jump causal state substitution (functional tolerance, G3)
  E5  closed-loop acceleration with real skipped computation and wall-clock (G4)
for Huginn-0125, CODI-GPT2 (ProsQA, PrOntoQA), Ouro-2.6B and Dory1.0-4B.

Usage (Google Colab, GPU runtime):
    !python run_experiments.py                 # smoke test, then the pilot ("main") run, analysis, zip
    !python run_experiments.py --help          # options (profile, model subset, output dir, ...)

Everything is written under one output directory (default: Google Drive if mounted, else /content/outputs),
which is zipped at the end. Re-running the same command resumes: finished stages / examples are skipped.

Design notes
------------
* One file, two roles. Without --worker it is the *orchestrator* (system Python): installs per-model
  transformers versions into isolated --target dirs, prepares datasets, runs workers as subprocesses, runs the
  analysis, writes REPORT.md and the zip. With --worker MODEL it runs that model's experiments.
* Recurrent-depth models (Huginn, Ouro, Dory, and a CPU 'mock') share one engine (run_recurrence) driven by
  Controllers that decide, causally, whether to run the next target transition or jump k loops ahead.
* CODI (continuous CoT) has its own engine: latent thoughts are feedback embeddings with a KV cache.
* No result is assumed: every gate in REPORT.md is computed from the produced data.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import glob
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT = Path(__file__).resolve()
VERSION = "0.1.0"
LOG = logging.getLogger("latent_accel")

# ======================================================================================================================
# 1. Configuration
# ======================================================================================================================

# Isolated dependency sets ("--target" dirs prepended to PYTHONPATH). Torch, numpy etc. come from the system.
ENVS = {
    # Huginn remote code, Ouro remote code (card: transformers<4.56, recommends 4.54.1) and CODI-GPT2.
    "tf4": ["transformers==4.54.1", "huggingface_hub>=0.34,<1.0", "tokenizers>=0.21,<0.22"],
    # Dory is native in transformers >= 5.26 (v5.24/5.25 had a different last_loop implementation).
    "tf5": ["transformers>=5.26,<6", "huggingface_hub>=1.0,<3", "tokenizers>=0.22,<1"],
    "mock": [],
}

MODELS = {
    "huginn": dict(env="tf4", repo="tomg-group-umd/huginn-0125", kind="depth", license="Apache-2.0"),
    "codi": dict(env="tf4", repo="connordilgren/gpt2-{task}-codi", kind="codi", license="MIT"),
    "ouro": dict(env="tf4", repo="ByteDance/Ouro-2.6B", kind="depth", license="Apache-2.0"),
    "dory": dict(env="tf5", repo="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", kind="depth", license="OpenMDW-1.1"),
    "mock": dict(env="mock", repo=None, kind="depth", license="n/a"),
}
DEFAULT_MODELS = ["codi", "huginn", "ouro", "dory"]  # cheapest first, so early failures surface fast

# Per-profile sizes. "smoke" checks the plumbing end-to-end; "main" is the Stage-1 pilot of the protocol;
# "full" expands towards the final-quality sample sizes.
PROFILES = {
    "smoke": dict(n_acc=6, n_e1=6, n_cot=2, max_new_cot=24, n_e3=2, n_e4=2, n_e5=3, n_e5_cot=1, e5_reps=1,
                  n_e0=2, n_save_states=3, codi_n=12, e4_max_anchor_cfg=3),
    "main": dict(n_acc=256, n_e1=256, n_cot=96, max_new_cot=256, n_e3=64, n_e4=96, n_e5=128, n_e5_cot=16,
                 e5_reps=3, n_e0=8, n_save_states=48, codi_n=10_000, e4_max_anchor_cfg=99),
    "full": dict(n_acc=1319, n_e1=512, n_cot=256, max_new_cot=384, n_e3=128, n_e4=256, n_e5=512, n_e5_cot=48,
                 e5_reps=3, n_e0=16, n_save_states=64, codi_n=10_000, e4_max_anchor_cfg=99),
}

# Model-specific experiment settings (logical recurrence budgets, anchors, horizons, benchmarks).
DEPTH_SETTINGS = {
    "huginn": dict(budgets_acc=[8, 16, 32], budgets_traj=[16, 32], T_main=32, anchor_ts=[4, 8, 16],
                   horizons=[1, 2, 3, 4, 6, 8], e4_horizons=[1, 2, 4, 8], benchmarks=["gsm8k", "synth_arith", "svamp"],
                   primary="gsm8k", cot=True, use_cache=True, k_max=8, jerk_policy=True),
    "ouro": dict(budgets_acc=[1, 2, 3, 4], budgets_traj=[4, 8], T_main=4, anchor_ts=[3], horizons=[1, 2, 3, 4],
                 e4_horizons=[1], benchmarks=["gsm8k", "synth_arith"], primary="gsm8k", cot=False,
                 use_cache=False, k_max=1, jerk_policy=False, ood_budgets=[8]),
    "dory": dict(budgets_acc=[1, 2, 3, 4], budgets_traj=[4, 8], T_main=4, anchor_ts=[3], horizons=[1, 2, 3, 4],
                 e4_horizons=[1], benchmarks=["gsm8k", "synth_arith"], primary="gsm8k", cot=False,
                 use_cache=False, k_max=1, jerk_policy=False, ood_budgets=[8]),
    "mock": dict(budgets_acc=[8, 16], budgets_traj=[16], T_main=16, anchor_ts=[4, 8], horizons=[1, 2, 4],
                 e4_horizons=[1, 2, 4], benchmarks=["synth_arith"], primary="synth_arith", cot=True,
                 use_cache=True, k_max=4, jerk_policy=True),
}

CODI_SETTINGS = dict(tasks=["prosqa", "prontoqa"], native_latents=6, ood_latents=12, horizons=[1, 2, 3, 4],
                     max_answer_tokens=48)

DATA_URLS = {
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "svamp": "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json",
    # Dilgren & Wiegreffe (2026) processed splits, pinned commit
    "prosqa": "https://raw.githubusercontent.com/connordilgren/are-lrms-easily-interpretable/"
              "3c0c004e2cec09bdb26861c4fe5e39d2b0278cfe/data/prosqa_test.json",
    "prontoqa": "https://raw.githubusercontent.com/connordilgren/are-lrms-easily-interpretable/"
                "3c0c004e2cec09bdb26861c4fe5e39d2b0278cfe/data/prontoqa_test.json",
}

GLOBAL_SEED = 20261210

# ======================================================================================================================
# 2. Small utilities
# ======================================================================================================================


def setup_logging(path: Path | None, tag: str = "") -> None:
    LOG.handlers.clear()
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter(f"%(asctime)s {tag}%(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(sh)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path)
        fh.setFormatter(fmt)
        LOG.addHandler(fh)


def jdump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")  # per-process: parallel orchestrators share --out
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def jload(path: Path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    return str(o)


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def split_of(example_id: str) -> str:
    """Deterministic prompt-level split: 25% dev, 25% calib, 50% test. Never split rows of one prompt."""
    u = (stable_hash("split:" + example_id) % 10_000) / 10_000
    return "dev" if u < 0.25 else ("calib" if u < 0.5 else "test")


def example_seed(example_id: str) -> int:
    return (GLOBAL_SEED + stable_hash("seed:" + example_id)) % (2**31 - 1)


def ordered_sample(examples: list[dict], n: int, salt: str = "order") -> list[dict]:
    """Outcome-independent deterministic subsample (by hashed id), so every stage uses nested subsets."""
    ex = sorted(examples, key=lambda e: stable_hash(salt + ":" + e["id"]))
    return ex[:n]


class Stage:
    """Resumable stage: DONE marker + per-example parquet parts with a done-id ledger."""

    def __init__(self, root: Path, name: str, force: bool = False):
        self.dir = root / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        if force and (self.dir / "DONE").exists():
            (self.dir / "DONE").unlink()
        self._buf: dict[str, list] = {}
        self._buf_ids: list[str] = []
        self._ledger = self.dir / "done_ids.txt"
        self.done_ids = set(self._ledger.read_text().split()) if self._ledger.exists() else set()
        self._part = len(glob.glob(str(self.dir / "*-part*.parquet")))

    @property
    def finished(self) -> bool:
        return (self.dir / "DONE").exists()

    def add(self, table: str, rows: list[dict] | dict) -> None:
        if isinstance(rows, dict):
            rows = [rows]
        self._buf.setdefault(table, []).extend(rows)

    def example_done(self, key: str, flush_every: int = 8) -> None:
        self._buf_ids.append(key)
        if len(self._buf_ids) >= flush_every:
            self.flush()

    def flush(self) -> None:
        import pandas as pd

        if not self._buf_ids and not any(self._buf.values()):
            return
        for table, rows in self._buf.items():
            if rows:
                df = pd.DataFrame(rows)
                for c in df.columns:  # keep parquet happy with mixed object columns
                    if df[c].dtype == object:
                        df[c] = df[c].map(lambda x: x if x is None or isinstance(x, str) else json.dumps(x, default=_json_default))
                df.to_parquet(self.dir / f"{table}-part{self._part:05d}.parquet", index=False)
        self._part += 1
        with open(self._ledger, "a") as f:
            for k in self._buf_ids:
                f.write(k + "\n")
        self.done_ids.update(self._buf_ids)
        self._buf, self._buf_ids = {}, []

    def finish(self, summary: dict | None = None) -> None:
        self.flush()
        jdump(summary or {}, self.dir / "summary.json")
        (self.dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def read_table(stage_dir: Path, table: str):
    import pandas as pd

    files = sorted(glob.glob(str(stage_dir / f"{table}-part*.parquet")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def parse_number(text: str):
    """Last number after 'answer is', else first number. Returns float or None."""
    if text is None:
        return None
    t = text.replace(",", "").replace("$", "")
    m = re.search(r"answer is[:\s]*(-?\d+(?:\.\d+)?)", t, flags=re.I)
    if m:
        return float(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return float(nums[0]) if nums else None


def parse_number_cot(text: str):
    if text is None:
        return None
    t = text.replace(",", "").replace("$", "")
    m = re.findall(r"answer is[:\s]*\$?(-?\d+(?:\.\d+)?)", t, flags=re.I)
    if m:
        return float(m[-1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return float(nums[-1]) if nums else None


def num_equal(a, b) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) < 1e-4


# ======================================================================================================================
# 3. Data preparation (orchestrator, system env). Writes <out>/data/<bench>.jsonl with id/question/answer/complexity.
# ======================================================================================================================


def _download(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "latent-accel-runner"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"download failed: {url}: {last}")


def _synth_arith(n_per_level: int = 48, levels=(1, 2, 3, 4, 5, 6), seed: int = 7) -> list[dict]:
    """Controlled multi-step arithmetic. Complexity = number of operations; prompt format/length roughly fixed;
    answers computed by an independent evaluator."""
    rng = random.Random(seed)
    out = []
    for L in levels:
        for i in range(n_per_level):
            for _attempt in range(100):
                x = rng.randint(2, 20)
                ops, val, ok = [], x, True
                for _ in range(L):
                    op = rng.choice(["add", "sub", "mul"])
                    y = rng.randint(2, 9) if op == "mul" else rng.randint(1, 20)
                    nv = val + y if op == "add" else (val - y if op == "sub" else val * y)
                    if not (0 <= nv <= 999):
                        ok = False
                        break
                    ops.append((op, y))
                    val = nv
                if ok:
                    break
            words = {"add": "add {}", "sub": "subtract {}", "mul": "multiply by {}"}
            steps = ". Then ".join(words[o].format(y) for o, y in ops)
            q = f"Start with {x}. Then {steps}. What number do you end with?"
            # independent check
            chk = x
            for o, y in ops:
                chk = chk + y if o == "add" else (chk - y if o == "sub" else chk * y)
            assert chk == val
            out.append(dict(id=f"synth-L{L}-{i:03d}", question=q, answer=str(val), answer_num=float(val),
                            complexity=dict(n_ops=L, n_mul=sum(o == "mul" for o, _ in ops))))
    return out


def prepare_data(out: Path) -> dict:
    data_dir = out / "data"
    raw = data_dir / "raw"
    info = {}
    # GSM8K
    try:
        p = _download(DATA_URLS["gsm8k"], raw / "gsm8k_test.jsonl")
        rows = []
        for i, line in enumerate(open(p)):
            d = json.loads(line)
            ans_text = d["answer"]
            gold = ans_text.split("####")[-1].strip().replace(",", "")
            rationale = ans_text.split("####")[0]
            ops = re.findall(r"<<([^>]*)>>", rationale)
            n_lines = len([ln for ln in rationale.strip().split("\n") if ln.strip()])
            rows.append(dict(id=f"gsm8k-{i:04d}", question=d["question"], answer=gold, answer_num=float(gold),
                             complexity=dict(n_ops=len(ops) if ops else None, n_lines=n_lines,
                                             n_arith_symbols=sum(len(re.findall(r"[-+*/]", o)) for o in ops),
                                             q_len_words=len(d["question"].split()))))
        _write_jsonl(rows, data_dir / "gsm8k.jsonl")
        info["gsm8k"] = len(rows)
    except Exception as e:  # noqa: BLE001
        info["gsm8k"] = f"FAILED: {e}"
    # SVAMP
    try:
        p = _download(DATA_URLS["svamp"], raw / "SVAMP.json")
        d = json.load(open(p))
        rows = []
        for i, x in enumerate(d):
            q = (x["Body"].strip() + " " + x["Question"].strip()).strip()
            ans = float(x["Answer"])
            eq = x.get("Equation", "")
            rows.append(dict(id=f"svamp-{x.get('ID', i)}", question=q, answer=str(ans), answer_num=ans,
                             complexity=dict(n_ops=len(re.findall(r"[-+*/]", eq)), type=x.get("Type"))))
        _write_jsonl(rows, data_dir / "svamp.jsonl")
        info["svamp"] = len(rows)
    except Exception as e:  # noqa: BLE001
        info["svamp"] = f"FAILED: {e}"
    # Synthetic
    rows = _synth_arith()
    _write_jsonl(rows, data_dir / "synth_arith.jsonl")
    info["synth_arith"] = len(rows)
    # ProsQA / PrOntoQA (exact processed splits used by the CODI-GPT2 checkpoints)
    for task in ("prosqa", "prontoqa"):
        try:
            p = _download(DATA_URLS[task], raw / f"{task}_test.json")
            d = json.load(open(p))
            rows = []
            for i, x in enumerate(d):
                steps = x.get("steps", [])
                if isinstance(steps, str):
                    with contextlib.suppress(Exception):
                        steps = ast.literal_eval(steps)
                cx = dict(n_steps=len(steps) if isinstance(steps, list) else None)
                if task == "prosqa":
                    edges = x.get("edges")
                    if isinstance(edges, str):
                        with contextlib.suppress(Exception):
                            edges = ast.literal_eval(edges)
                    syms = x.get("idx_to_symbol")
                    if isinstance(syms, str):
                        with contextlib.suppress(Exception):
                            syms = ast.literal_eval(syms)
                    cx["n_edges"] = len(edges) if isinstance(edges, list) else None
                    cx["n_nodes"] = len(syms) if isinstance(syms, list) else None
                else:
                    cx["n_sentences"] = x["question"].count(".")
                rows.append(dict(id=f"{task}-{i:04d}", question=x["question"], answer=str(x["answer"]),
                                 complexity=cx))
            _write_jsonl(rows, data_dir / f"{task}.jsonl")
            info[task] = len(rows)
        except Exception as e:  # noqa: BLE001
            info[task] = f"FAILED: {e}"
    jdump(info, data_dir / "data_info.json")
    return info


def _write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_bench(out: Path, name: str) -> list[dict]:
    p = out / "data" / f"{name}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"benchmark {name} not prepared ({p})")
    rows = [json.loads(line) for line in open(p)]
    for r in rows:
        r["split"] = split_of(r["id"])
    return rows


# ======================================================================================================================
# 4. Discrete trajectory geometry, predictors, exact error identities (manuscript Sec. 3-5)
# ======================================================================================================================


def extrapolate(hist, k: int, order: int, lam: float = 1.0):
    """hist: list of >= order+1 consecutive states (oldest..newest), any shape. Backward differences.
    order 0: h_t; 1: h_t + k v_t; 2: h_t + k v_t + lam * k(k+1)/2 a_t."""
    h = hist[-1]
    if order == 0:
        return h.clone()
    v = hist[-1] - hist[-2]
    if order == 1:
        return h + k * v
    a = v - (hist[-2] - hist[-3])
    return h + k * v + lam * (k * (k + 1) / 2.0) * a


def lsq_linear(hist, k: int):
    """Least-squares line through the last len(hist) states, evaluated k steps after the newest."""
    m = len(hist)
    xs = [i - (m - 1) / 2.0 for i in range(m)]
    sxx = sum(x * x for x in xs)
    mean = sum(hist) / m
    slope = sum(x * h for x, h in zip(xs, hist)) / sxx
    return mean + slope * ((m - 1) / 2.0 + k)


def past_features(hist, eps: float = 1e-12) -> dict:
    """Causal local geometry at the newest state of hist (oldest..newest, 3 or 4 states). float64 math and a single
    device->host transfer (this runs inside the online controller, so syncs matter for latency)."""
    import torch

    H = [h.reshape(-1).double() for h in hist[-4:]]
    h, hm1, hm2 = H[-1], H[-2], H[-3]
    v, vp = h - hm1, hm1 - hm2
    a = v - vp
    q = [v.norm(), vp.norm(), a.norm(), torch.dot(v, vp), torch.dot(a, v), h.norm(), hm1.norm()]
    has_j = len(H) >= 4
    if has_j:
        vpp = hm2 - H[-4]
        q += [vpp.norm(), (a - (vp - vpp)).norm()]
    s, sp, an, dot, adot, hn, hn1, *rest = torch.stack(q).tolist()
    f = dict(speed=s, speed_prev=sp, accel_norm=an, rel_accel=an / (s + eps), speed_trend=s / (sp + eps))
    f["angle"] = math.acos(max(-1.0, min(1.0, dot / (s * sp)))) if s > 0 and sp > 0 else float("nan")
    if s > 0:
        a_par = adot / s
        f["accel_parallel"] = a_par
        f["accel_perp"] = math.sqrt(max(an * an - a_par * a_par, 0.0))
    else:
        f["accel_parallel"], f["accel_perp"] = float("nan"), float("nan")
    f["curvature"] = f["accel_perp"] / (s * s + eps)
    f["curvature_scaled"] = f["accel_perp"] / (s + eps)
    f["state_norm"] = hn
    f["norm_drift"] = abs(hn - hn1) / (hn1 + eps)
    speeds = [s, sp]
    if has_j:
        spp, jn = rest
        speeds.append(spp)
        f["jerk_norm"] = jn
        f["rel_jerk"] = jn / (an + eps)
    else:
        f["jerk_norm"], f["rel_jerk"] = float("nan"), float("nan")
    f["causal_scale"] = float(sorted(speeds)[len(speeds) // 2])  # median of last 2-3 speeds
    f["jerk_robust"] = f["jerk_norm"] / (f["causal_scale"] + eps) if not math.isnan(f["jerk_norm"]) else float("nan")
    return f


FEATURE_COLS = ["speed", "speed_prev", "accel_norm", "rel_accel", "speed_trend", "angle", "accel_parallel",
                "accel_perp", "curvature", "curvature_scaled", "state_norm", "norm_drift", "jerk_norm", "rel_jerk",
                "causal_scale", "jerk_robust"]
ORACLE_COLS = ["future_accel_max", "future_jerk_max", "future_path_straightness", "future_turn_max",
               "bound1", "bound2", "bound1_tight", "bound2_tight"]


def trajectory_rows(H, horizons, meta: dict, t_min: int = 2, dampings=(0.25, 0.5, 0.75)) -> tuple[list, list]:
    """All valid (anchor t, horizon k) rows for one trajectory H: tensor [T+1, D] (one scope, flattened).
    Returns (anchor_rows, step_rows). Uses only states <= t for predictors/features; future columns are oracle-only."""
    import torch

    H = H.double()
    T = H.shape[0] - 1
    D = H.shape[1]
    sqrtD = math.sqrt(D)
    V = H[1:] - H[:-1]
    A = V[1:] - V[:-1]
    Jt = A[1:] - A[:-1]
    vn = V.norm(dim=1)
    an = A.norm(dim=1)
    jn = Jt.norm(dim=1)
    rows, steps = [], []
    # per-step table (F2 / F12)
    for t in range(1, T + 1):
        st = dict(meta, t=t, T=T, state_norm=H[t].norm().item(), speed=vn[t - 1].item())
        if t >= 2:
            f = past_features([H[t - 2], H[t - 1], H[t]] if t < 3 else [H[t - 3], H[t - 2], H[t - 1], H[t]])
            st.update({k: f[k] for k in ("accel_norm", "rel_accel", "angle", "curvature", "curvature_scaled",
                                         "jerk_norm", "rel_jerk", "norm_drift")})
        steps.append(st)
    for t in range(t_min, T):
        hist = [H[i] for i in range(max(0, t - 3), t + 1)]
        f = past_features(hist)
        uses_h0_accel = (t - 2) <= 0
        uses_h0_jerk = (t - 3) <= 0
        h, v, a = H[t], V[t - 1], A[t - 2]
        for k in horizons:
            if t + k > T:
                continue
            real = H[t + k]
            C1, C2 = k * (k + 1) / 2.0, math.comb(k + 2, 3)
            preds = {"0": h, "1": h + k * v, "2": h + k * v + C1 * a}
            for lam in dampings:
                preds[f"d{int(lam * 100)}"] = h + k * v + lam * C1 * a
            if t >= 3:
                preds["ls"] = lsq_linear([H[i] for i in range(t - 3, t + 1)], k)
            r = dict(meta, t=t, k=k, T=T, hidden_dim=D, uses_h0=uses_h0_accel, uses_h0_jerk=uses_h0_jerk)
            r.update(f)
            rn = real.norm().item()
            disp = (real - h).norm().item()
            r["target_norm"], r["displacement"] = rn, disp
            for name, p in preds.items():
                e = (real - p).norm().item()
                r[f"E{name}"] = e
                if name in ("0", "1", "2"):
                    r[f"E{name}_rms"] = e / sqrtD
                    r[f"E{name}_rel_state"] = e / (rn + 1e-12)
                    r[f"E{name}_rel_motion"] = e / disp if disp > 0 else float("nan")
                    r[f"E{name}_past"] = e / (f["causal_scale"] + 1e-12)
                    pn = p.norm().item()
                    r[f"cos_dist{name}"] = 1 - (torch.dot(real, p).item() / (rn * pn) if rn > 0 and pn > 0 else 1.0)
                    r[f"norm_ratio{name}"] = pn / (rn + 1e-12)
            for name in ("d25", "d50", "d75", "ls"):
                if f"E{name}" in r:
                    r[f"E{name}_past"] = r[f"E{name}"] / (f["causal_scale"] + 1e-12)
            # predictor disagreement and its deterministic identity
            d12 = (preds["2"] - preds["1"]).norm().item()
            r["D12"] = d12
            r["D12_past"] = d12 / (f["causal_scale"] + 1e-12)
            ident = C1 * a.norm().item()
            r["D12_identity_err"] = abs(d12 - ident) / (ident + 1e-12)
            r["triangle_ok"] = bool(abs(r["E1"] - r["E2"]) <= d12 * (1 + 1e-9) + 1e-9 and d12 <= r["E1"] + r["E2"] + 1e-9)
            # path errors (max over all intermediate states; relevant for prefix insertion in continuous CoT)
            for name, order in (("0", 0), ("1", 1), ("2", 2)):
                pm = 0.0
                for j in range(1, k + 1):
                    pj = h if order == 0 else (h + j * v if order == 1 else h + j * v + (j * (j + 1) / 2.0) * a)
                    pm = max(pm, (H[t + j] - pj).norm().item())
                r[f"E{name}_pathmax"] = pm
            # oracle-only future descriptors (NEVER policy features)
            fa = [an[t + i - 2].item() for i in range(1, k + 1)]
            fj = [jn[t + i - 3].item() for i in range(1, k + 1) if t + i - 3 >= 0]
            arc = sum(vn[t + i - 1].item() for i in range(1, k + 1))
            r["future_accel_max"] = max(fa)
            r["future_jerk_max"] = max(fj) if fj else float("nan")
            r["future_path_straightness"] = disp / arc if arc > 0 else float("nan")
            turns = []
            for i in range(1, k + 1):
                v1, v0 = V[t + i - 1], V[t + i - 2]
                n1, n0 = v1.norm().item(), v0.norm().item()
                if n1 > 0 and n0 > 0:
                    turns.append(math.acos(max(-1, min(1, torch.dot(v1, v0).item() / (n1 * n0)))))
            r["future_turn_max"] = max(turns) if turns else float("nan")
            r["bound1"] = r["future_accel_max"] * C1
            r["bound2"] = r["future_jerk_max"] * C2 if fj else float("nan")
            r["bound1_tight"] = r["E1"] / r["bound1"] if r["bound1"] > 0 else float("nan")
            r["bound2_tight"] = r["E2"] / r["bound2"] if fj and r["bound2"] > 0 else float("nan")
            rows.append(r)
    return rows, steps


def run_unit_tests(out: Path) -> dict:
    """Algebra checks for predictors, D12 identity, error identities and bounds (FP64)."""
    import torch

    torch.manual_seed(0)
    res = {}
    D, T = 7, 12
    ts = torch.arange(T + 1, dtype=torch.float64)[:, None]
    c0, c1, c2, c3 = (torch.randn(D, dtype=torch.float64) for _ in range(4))
    cases = {
        "constant": c0.expand(T + 1, D).clone(),
        "linear": c0 + ts * c1,
        "quadratic": c0 + ts * c1 + ts**2 * c2,
        "cubic": c0 + ts * c1 + ts**2 * c2 + ts**3 * c3,
        "turning": torch.stack([torch.cat([torch.tensor([math.cos(0.3 * t), math.sin(0.3 * t)], dtype=torch.float64),
                                           torch.zeros(D - 2, dtype=torch.float64)]) for t in range(T + 1)]),
        "reversal": torch.cat([c0 + ts[:6] * c1, c0 + (10 - ts[6:]) * c1]),
        "oscillatory": c0 + torch.sin(1.7 * ts) * c1,
    }
    for name, H in cases.items():
        rows, _ = trajectory_rows(H, [1, 2, 3, 4], dict(case=name))
        e1 = max(r["E1"] for r in rows)
        e2 = max(r["E2"] for r in rows)
        res[name] = dict(max_E1=e1, max_E2=e2, D12_identity=max(r["D12_identity_err"] for r in rows if r["D12"] > 1e-9)
                         if any(r["D12"] > 1e-9 for r in rows) else 0.0,
                         triangle_all=all(r["triangle_ok"] for r in rows),
                         bound1_ok=all(r["E1"] <= r["bound1"] * (1 + 1e-6) + 1e-9 for r in rows),
                         bound2_ok=all(r["E2"] <= r["bound2"] * (1 + 1e-6) + 1e-9 for r in rows if not math.isnan(r["bound2"])))
    checks = {
        "linear_exact_on_linear": res["linear"]["max_E1"] < 1e-9,
        "quadratic_exact_on_quadratic": res["quadratic"]["max_E2"] < 1e-8,
        "persistence_exact_on_constant": all(r["E0"] < 1e-12 for r in trajectory_rows(cases["constant"], [1, 2], {})[0]),
        "D12_identity": all(v["D12_identity"] < 1e-9 for v in res.values()),
        "triangle_inequality": all(v["triangle_all"] for v in res.values()),
        "bounds_prop1": all(v["bound1_ok"] and v["bound2_ok"] for v in res.values()),
    }
    # cubic: e2(t,k) = sum_r C(k-r+2,2) j_{t+r}  (exact identity)
    H = cases["cubic"]
    V = H[1:] - H[:-1]
    A = V[1:] - V[:-1]
    J = A[1:] - A[:-1]
    worst = 0.0
    for t in range(3, T - 4):
        for k in (1, 2, 3, 4):
            p2 = extrapolate([H[t - 2], H[t - 1], H[t]], k, 2)
            e2 = H[t + k] - p2
            rhs = sum(math.comb(k - r + 2, 2) * J[t + r - 3] for r in range(1, k + 1))
            e1 = H[t + k] - extrapolate([H[t - 1], H[t]], k, 1)
            rhs1 = sum((k - i + 1) * A[t + i - 2] for i in range(1, k + 1))
            worst = max(worst, (e2 - rhs).norm().item(), (e1 - rhs1).norm().item())
    checks["error_identities_e1_e2"] = worst < 1e-8
    # zero-speed flagged (angle NaN)
    f = past_features([c0, c0, c0])
    checks["zero_speed_angle_nan"] = math.isnan(f["angle"])
    # online extrapolate == offline formula
    p = extrapolate([cases["quadratic"][i] for i in (3, 4, 5)], 3, 2)
    checks["online_offline_consistent"] = (p - cases["quadratic"][8]).norm().item() < 1e-8
    out_d = dict(checks=checks, cases=res, all_passed=all(checks.values()))
    jdump(out_d, out / "unit_tests" / "geometry_unit_tests.json")
    return out_d


# ======================================================================================================================
# 5. Recurrence engine, controllers, calibrated policy table
# ======================================================================================================================


@dataclass
class Action:
    kind: str  # "step" | "jump" | "exit"
    k: int = 0
    state: object = None
    order: int = -1
    tag: str = ""


STEP = Action("step")


class Controller:
    """Decides causally at logical time t given the fresh history [(idx, state), ...] since the last jump."""

    name = "none"

    def decide(self, t: int, fresh: list, T: int) -> Action:
        return STEP


class FixedJump(Controller):
    """Single jump at anchor t (E4). make_state(fresh, t, k) -> injected state for logical index t+k."""

    def __init__(self, t_anchor: int, k: int, make_state, tag: str = ""):
        self.t_anchor, self.k, self.make_state, self.tag = t_anchor, k, make_state, tag
        self.name = f"fixed:{tag}"

    def decide(self, t, fresh, T):
        if t == self.t_anchor:
            return Action("jump", self.k, self.make_state(fresh, t, self.k), tag=self.tag)
        return STEP


class InjectAt(Controller):
    """Replace the state at logical time t (after it was computed) by f(state) and continue (E3 perturbations)."""

    def __init__(self, t_at: int, fn):
        self.t_at, self.fn, self.done = t_at, fn, False

    def decide(self, t, fresh, T):
        if t == self.t_at and not self.done:
            self.done = True
            return Action("jump", 0, self.fn(fresh[-1][1]), tag="inject")
        return STEP


class PolicyController(Controller):
    def __init__(self, table: "PolicyTable", tau: float, k_max: int, orders=(1, 2), min_fresh: int = 4,
                 force_order: int | None = None):
        self.table, self.tau, self.k_max, self.orders = table, tau, k_max, orders
        self.min_fresh, self.force_order = min_fresh, force_order
        self.name = f"policy:{table.kind}:tau={tau:.4g}"

    def decide(self, t, fresh, T):
        hist = [s for (i, s) in fresh if i >= 1]  # never use the initial state h0 / boundary state
        if len(hist) < self.min_fresh or T - t < 1:
            return STEP
        feats = past_features(hist[-4:])
        feats["t"] = t
        k, order = self.table.decide(feats, T, self.tau, min(self.k_max, T - t),
                                     orders=(self.force_order,) if self.force_order is not None else self.orders)
        if k <= 0:
            return STEP
        st = extrapolate([x.float() for x in hist[-3:]], k, order)
        return Action("jump", k, st, order=order, tag=self.table.kind)


class RandomJump(Controller):
    def __init__(self, p: float, k: int, rng: random.Random, min_fresh: int = 4, order: int = 1):
        self.p, self.k, self.rng, self.min_fresh, self.order = p, k, rng, min_fresh, order
        self.name = f"random:p={p}:k={k}"

    def decide(self, t, fresh, T):
        hist = [s for (i, s) in fresh if i >= 1]
        if len(hist) < self.min_fresh or self.rng.random() > self.p:
            return STEP
        k = min(self.k, T - t)
        return Action("jump", k, extrapolate([x.float() for x in hist[-3:]], k, self.order), order=self.order,
                      tag="random")


class EarlyExit(Controller):
    """Native-style convergence stop: exit when relative latent change ||h_t - h_{t-1}|| / ||h_t|| < thr."""

    def __init__(self, thr: float, min_steps: int = 4):
        self.thr, self.min_steps = thr, min_steps
        self.name = f"early_exit:{thr:.4g}"

    def decide(self, t, fresh, T):
        if t < self.min_steps or len(fresh) < 2:
            return STEP
        a, b = fresh[-1][1].float(), fresh[-2][1].float()
        if ((a - b).norm() / (a.norm() + 1e-12)).item() < self.thr:
            return Action("exit", tag="exit")
        return STEP


def run_recurrence(adapter, ctx, h, T: int, controller: Controller | None, cache=None, capture: bool = False,
                   t0: int = 0, prefix_states: list | None = None):
    """Run logical loops t0..T-1 on state h (the state at logical time t0).
    Returns (final_state, captured_states or None, work dict, actions)."""
    t = t0
    states = (list(prefix_states) if prefix_states is not None else [h.float().clone()]) if capture else None
    fresh = [(t, h)]
    work = dict(loops=0, jumps=0, skipped=0, exit_at=None)
    actions = []
    while t < T:
        act = controller.decide(t, fresh, T) if controller is not None else STEP
        if act.kind == "step":
            h = adapter.step(h, ctx, t, cache)
            t += 1
            work["loops"] += 1
            fresh.append((t, h))
            if len(fresh) > 6:
                fresh.pop(0)
            if capture:
                states.append(h.float().clone())
        elif act.kind == "jump":
            k = min(act.k, T - t)
            if k > 0 and cache is not None:
                adapter.fill_skipped(cache, list(range(t, t + k)), src_loop=t - 1)
            h = act.state.to(h.dtype)
            if capture:
                if k == 0:
                    states[-1] = h.float().clone()
                else:
                    states.extend([None] * (k - 1))
                    states.append(h.float().clone())
            actions.append(dict(t=t, k=k, order=act.order, tag=act.tag))
            if k == 0:  # in-place injection (perturbation): keep timeline, restart fresh history
                fresh = [(t, h)]
                continue
            t += k
            work["jumps"] += 1
            work["skipped"] += k
            fresh = []  # the predicted state is NOT a fresh observation
        elif act.kind == "exit":
            if cache is not None and t < T:
                adapter.fill_skipped(cache, list(range(t, T)), src_loop=t - 1)
            work["skipped"] += T - t
            work["exit_at"] = t
            break
    return h, states, work, actions


class PolicyTable:
    """Training-free calibrated risk table: upper quantile of past-scale-normalised error E_p / S_t per
    (feature bin, k, order) on the calibration split, with back-off to coarser bins (min prompt support)."""

    T_EDGES = [0, 4, 8, 16, 10**9]

    def __init__(self, d: dict):
        self.d = d
        self.kind = d["kind"]

    @staticmethod
    def _bin(x, edges):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return -1
        for i in range(len(edges) - 1):
            if x < edges[i + 1]:
                return i
        return len(edges) - 2

    def key(self, feats: dict, level: int) -> str:
        d = self.d
        tb = self._bin(feats["t"], self.T_EDGES)
        if level == 2:
            return "global"
        if self.kind == "depth" or level == 1:
            return f"t{tb}"
        if self.kind == "speed":
            return f"t{tb}|s{self._bin(feats['causal_scale'], d['s_edges'])}"
        if self.kind == "disagreement":
            return f"a{self._bin(feats['rel_accel'], d['a_edges'])}"
        if self.kind == "geometry":
            jb = self._bin(feats.get("rel_jerk"), d["j_edges"]) if d.get("use_jerk") else 0
            return f"t{tb}|a{self._bin(feats['rel_accel'], d['a_edges'])}|j{jb}"
        raise ValueError(self.kind)

    def q(self, feats, k, order):
        for level in (0, 1, 2):
            cell = self.d["cells"].get(self.key(feats, level), {}).get(str(k), {}).get(str(order))
            if cell is not None:
                return cell
        return None

    def decide(self, feats, T, tau, k_cap, orders=(1, 2)):
        ks = sorted((int(k) for k in self.d["ks"]), reverse=True)
        for k in ks:
            if k > k_cap:
                continue
            best, best_o = None, None
            for o in orders:
                q = self.q(feats, k, o)
                if q is not None and (best is None or q < best):
                    best, best_o = q, o
            if best is not None and best <= tau:
                return k, best_o
        return 0, None

    @classmethod
    def fit(cls, df, kind: str, quantile: float = 0.9, min_prompts: int = 30, use_jerk: bool = True) -> "PolicyTable":
        import numpy as np

        df = df[~df["uses_h0"]].copy()
        if use_jerk and kind == "geometry":
            df = df[~df["uses_h0_jerk"]]
        d = dict(kind=kind, quantile=quantile, min_prompts=min_prompts, use_jerk=use_jerk and kind == "geometry",
                 ks=sorted(int(k) for k in df["k"].unique()), cells={})

        def terc(col):
            x = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            return [-np.inf, float(x.quantile(1 / 3)), float(x.quantile(2 / 3)), np.inf] if len(x) else [-np.inf, np.inf]

        d["a_edges"], d["j_edges"], d["s_edges"] = terc("rel_accel"), terc("rel_jerk"), terc("causal_scale")
        tbl = cls(d)
        keys = {0: [], 1: [], 2: []}
        recs = df.to_dict("records")
        for r in recs:
            for lvl in (0, 1, 2):
                keys[lvl].append(tbl.key(r, lvl))
        for lvl in (0, 1, 2):
            df[f"_key{lvl}"] = keys[lvl]
        for lvl in (2, 1, 0):  # coarse first; finer cells override where supported
            for (key, k), g in df.groupby([f"_key{lvl}", "k"]):
                for order in (1, 2):
                    col = f"E{order}_past"
                    vals = g[col].replace([np.inf, -np.inf], np.nan).dropna()
                    if g["example_id"].nunique() < (min_prompts if lvl < 2 else 1) or len(vals) == 0:
                        continue
                    d["cells"].setdefault(key, {}).setdefault(str(int(k)), {})[str(order)] = float(vals.quantile(quantile))
        return tbl

    def to_json(self):
        return self.d


# ======================================================================================================================
# 6. Adapters for recurrent-depth models
# ======================================================================================================================

class SlotCache:
    """Preallocated per-block-index KV cache for Huginn (block_idx: prelude 0..1, core 2.., coda negative).
    Writes the current chunk at [pos, pos+S); skipped loops are filled by copying the latest computed loop's
    entries for the same core-layer position (the 'latest-m4' semantics of the paper's adaptive compute)."""

    def __init__(self, n_heads, head_dim, max_len, dtype, device, layers_per_loop=4, first_core=2):
        self.n_heads, self.head_dim, self.max_len = n_heads, head_dim, max_len
        self.dtype, self.device = dtype, device
        self.k, self.v = {}, {}
        self.pos = 0
        self.S = 0
        self.L, self.first_core = layers_per_loop, first_core
        self.copies = 0

    def begin(self, S):
        self.S = S
        if self.pos + S > self.max_len:
            raise RuntimeError("SlotCache overflow")

    def update(self, key_states, value_states, step_idx, *args, **kwargs):
        import torch

        s = int(step_idx)
        if s not in self.k:
            B = key_states.shape[0]
            shape = (B, key_states.shape[1], self.max_len, key_states.shape[-1])
            self.k[s] = torch.zeros(shape, dtype=key_states.dtype, device=key_states.device)
            self.v[s] = torch.zeros(shape, dtype=value_states.dtype, device=value_states.device)
        S = key_states.shape[-2]
        self.k[s][:, :, self.pos:self.pos + S] = key_states
        self.v[s][:, :, self.pos:self.pos + S] = value_states
        end = self.pos + S
        return self.k[s][:, :, :end], self.v[s][:, :, :end]

    def get_seq_length(self, *a, **k):
        return self.pos

    def fill_loops(self, loops, src_loop):
        if src_loop < 0:
            raise RuntimeError("cannot fill skipped loops without any computed loop")
        for lp in loops:
            for j in range(self.L):
                dst, src = self.first_core + self.L * lp + j, self.first_core + self.L * src_loop + j
                if src not in self.k:
                    continue
                if dst not in self.k:
                    import torch

                    self.k[dst] = torch.zeros_like(self.k[src])
                    self.v[dst] = torch.zeros_like(self.v[src])
                self.k[dst][:, :, self.pos:self.pos + self.S] = self.k[src][:, :, self.pos:self.pos + self.S]
                self.v[dst][:, :, self.pos:self.pos + self.S] = self.v[src][:, :, self.pos:self.pos + self.S]
                self.copies += 1

    def advance(self):
        self.pos += self.S
        self.S = 0


@dataclass
class Ctx:
    emb: object = None
    extra: dict = field(default_factory=dict)
    S: int = 0
    start: int = 0


def _trunc_normal_positional(S, d, start, seed, std, device, dtype):
    """Truncated (+-3 std) normal noise generated per absolute position, so cached and no-cache runs (and any
    chunking) see identical initial states. Distributionally identical to Huginn's initialize_state."""
    import torch

    out = torch.empty(1, S, d, device=device, dtype=torch.float32)
    lo, hi = 0.5 * (1 + math.erf(-3 / math.sqrt(2))), 0.5 * (1 + math.erf(3 / math.sqrt(2)))
    for p in range(S):
        g = torch.Generator(device=device)
        g.manual_seed((seed * 1_000_003 + start + p) % (2**62))
        u = torch.rand(d, generator=g, device=device, dtype=torch.float32)
        u = lo + u * (hi - lo)
        out[0, p] = math.sqrt(2) * torch.erfinv(2 * u - 1)
    return (out * std).to(dtype)


class DepthAdapter:
    name = "base"
    supports_cache = False
    exclude_h0 = True  # h0 is init noise / embedding boundary: excluded from primary analyses

    def __init__(self, args, settings):
        self.args, self.settings = args, settings
        self.info = {}

    # prompts -----------------------------------------------------------------------------------------------------
    def answer_complete(self, text: str) -> bool:
        """Direct-answer stop rule: a number has been emitted and followed by a non-numeric character."""
        t = text.replace(",", "")
        m = re.search(r"-?\d+(\.\d+)?", t)
        if not m:
            return len(t) > 40
        rest = t[m.end():]
        if not rest:
            return False
        if rest[0] == ".":
            return len(rest) >= 2 and not rest[1].isdigit()
        return True

    def scopes(self, X):
        """X: tensor [n_states, 1, S, d] -> dict scope -> [n_states, D]."""
        return {"last": X[:, 0, -1, :], "full": X[:, 0].reshape(X.shape[0], -1)}

    def new_cache(self, max_len):
        return None

    def fill_skipped(self, cache, loops, src_loop):
        if cache is not None:
            cache.fill_loops(loops, src_loop)

    def reference_logits(self, ids, T, h0):
        return None


class HuginnAdapter(DepthAdapter):
    name = "huginn"
    supports_cache = True
    SYSTEM = "You are a helpful assistant that can assist users with mathematical reasoning."

    def load(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        rev = self.args.huginn_revision
        path = snapshot_download(MODELS["huginn"]["repo"], revision=rev)
        self.info.update(repo=MODELS["huginn"]["repo"], revision_requested=rev, snapshot=path,
                         commit=Path(path).name)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.device, self.dtype = _device_dtype()
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=self.dtype,
                                                          low_cpu_mem_usage=True).to(self.device).eval()
        m = self.model
        self.cfg = m.config
        self.d = self.cfg.n_embd
        self.emb_scale = float(m.emb_scale)
        self.init_std = float(self.cfg.init_values["std"]) * self.emb_scale
        self.stop_ids = {65504, 65505, 65508}
        for s in ("<|end_turn|>", "<|end_text|>"):
            with contextlib.suppress(Exception):
                self.stop_ids.add(self.tok.convert_tokens_to_ids(s))
        self.info["test_time_noise"] = getattr(self.cfg, "test_time_noise", 0)

    def prompt_ids(self, ex, protocol):
        q = ex["question"].strip()
        if protocol == "direct":
            user = q + "\nRespond with only the final numerical answer."
        else:
            user = q + "\nSolve the problem step by step, then finish with 'The answer is N.'"
        msgs = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if protocol == "direct":  # Huginn continues "The answer is" with ":" -- force it so token 1 is the number
            text = text + "The answer is:"
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)

    def new_cache(self, max_len):
        return SlotCache(self.cfg.num_key_value_heads, self.d // self.cfg.num_attention_heads, max_len,
                         self.dtype, self.device)

    def encode(self, ids, cache, start):
        import torch

        m = self.model
        ids_t = torch.tensor([ids], device=self.device)
        S = ids_t.shape[1]
        if cache is not None:
            cache.begin(S)
        freqs = m.freqs_cis[:, start:start + S]
        x = m.transformer.wte(ids_t)
        if self.emb_scale != 1:
            x = x * self.emb_scale
        bidx = torch.tensor(-1, dtype=torch.long)
        for blk in m.transformer.prelude:
            bidx += 1
            x = blk(x, freqs, bidx, None, cache)
        return Ctx(emb=x, extra=dict(freqs=freqs), S=S, start=start)

    def init_state(self, ctx, seed, start):
        return _trunc_normal_positional(ctx.S, self.d, start, seed, self.init_std, self.device, self.dtype)

    def step(self, h, ctx, loop, cache):
        import torch

        x, _ = self.model.core_block_forward(h, ctx.emb, ctx.extra["freqs"], None, cache,
                                             torch.tensor(1 + 4 * loop, dtype=torch.long), loop)
        return x

    def readout(self, h, ctx, cache):
        import torch

        m = self.model
        x = m.transformer.ln_f(h)
        bidx = torch.tensor(0, dtype=torch.long)
        for blk in m.transformer.coda:
            bidx -= 1
            x = blk(x, ctx.extra["freqs"], bidx, None, cache)
        x = m.transformer.ln_f(x[:, -1:])
        return m.lm_head(x)[0, -1].float()

    def reference_logits(self, ids, T, h0):
        import torch

        out = self.model(torch.tensor([ids], device=self.device), input_states=h0, num_steps=T, use_cache=False)
        return out.logits[0, -1].float()


def _device_dtype():
    """Reference configuration is CUDA + bf16; CPU (fp32) is only for local plumbing tests."""
    import torch

    return (torch.device("cuda"), torch.bfloat16) if torch.cuda.is_available() else (torch.device("cpu"), torch.float32)


def _filtered_call(fn, **kw):
    import inspect

    params = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return fn(**kw)
    return fn(**{k: v for k, v in kw.items() if k in params})


class OuroAdapter(DepthAdapter):
    """Ouro-2.6B: state = model.norm output after all 48 layers of a loop (fed as the next loop's residual).
    h0 = token embeddings (boundary state, excluded from primary analyses). Exit gates are bypassed: the reference
    is always the final loop (exit_at_step = T-1 semantics). No-cache full-prefix execution."""

    name = "ouro"

    def load(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = snapshot_download(MODELS["ouro"]["repo"], revision=self.args.ouro_revision)
        self.info.update(repo=MODELS["ouro"]["repo"], snapshot=path, commit=Path(path).name)
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.device, self.dtype = _device_dtype()
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=self.dtype,
                                                          attn_implementation="sdpa").to(self.device).eval()
        M = self.model.model
        self.L = self.model.config.num_hidden_layers
        self.layers = list(M.layers[: self.L])
        self.d = self.model.config.hidden_size
        self.stop_ids = {self.tok.eos_token_id} if self.tok.eos_token_id is not None else set()
        from transformers import masking_utils as mu

        self._mu = mu

    def prompt_ids(self, ex, protocol):
        text = f"Question: {ex['question'].strip()}\nAnswer with only the final number.\nAnswer: The answer is"
        return self.tok(text, add_special_tokens=True)["input_ids"]

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)

    def encode(self, ids, cache, start):
        import torch

        M = self.model.model
        ids_t = torch.tensor([ids], device=self.device)
        x = M.embed_tokens(ids_t)
        S = x.shape[1]
        cp = torch.arange(S, device=self.device)
        pos = cp[None]
        mk = dict(config=self.model.config, input_embeds=x, inputs_embeds=x, attention_mask=None, cache_position=cp,
                  past_key_values=None, cache=None, position_ids=pos)
        masks = {"full_attention": _filtered_call(self._mu.create_causal_mask, **mk)}
        if any(getattr(l, "attention_type", "full_attention") == "sliding_attention" for l in self.layers):
            masks["sliding_attention"] = _filtered_call(self._mu.create_sliding_window_causal_mask, **mk)
        pe = M.rotary_emb(x, pos)
        return Ctx(emb=x, extra=dict(masks=masks, pe=pe, pos=pos, cp=cp), S=S, start=start)

    def init_state(self, ctx, seed, start):
        return ctx.emb

    def step(self, h, ctx, loop, cache):
        e = ctx.extra
        for layer in self.layers:
            out = layer(h, attention_mask=e["masks"][getattr(layer, "attention_type", "full_attention")],
                        position_ids=e["pos"], past_key_value=None, use_cache=False, cache_position=e["cp"],
                        position_embeddings=e["pe"], current_ut=loop)
            h = out[0] if isinstance(out, tuple) else out
        return self.model.model.norm(h)

    def readout(self, h, ctx, cache):
        return self.model.lm_head(h[:, -1:])[0, -1].float()

    def reference_logits(self, ids, T, h0):
        import torch

        M = self.model.model
        old = M.total_ut_steps
        try:
            M.total_ut_steps = T
            self.model.config.total_ut_steps = T
            out = M(input_ids=torch.tensor([ids], device=self.device), use_cache=False)
            states = out[1]
            return self.model.lm_head(states[-1][:, -1:])[0, -1].float()
        finally:
            M.total_ut_steps = old
            self.model.config.total_ut_steps = old


class DoryAdapter(DepthAdapter):
    """Dory1.0-4B: state = raw output of the 20 recurrent layers; next loop input = L2norm(state) + e, with
    e = L2norm(input-block output) fixed per prompt (re-injection kept in ctx). h0 = input-block output.
    Only the state's direction matters downstream (L2 norms), so a direction-only scope is added.
    No-cache full-prefix execution; cache modes (per_loop / last_loop) are therefore not exercised."""

    name = "dory"

    def load(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = snapshot_download(MODELS["dory"]["repo"], revision=self.args.dory_revision)
        self.info.update(repo=MODELS["dory"]["repo"], snapshot=path, commit=Path(path).name)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.device, self.dtype = _device_dtype()
        # transformers >= 5.27 defaults to hub kernels (needs the `kernels` package and downloads compiled kernels);
        # use the plain PyTorch path for reproducibility.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        self.info.update(use_hub_kernels=os.environ["USE_HUB_KERNELS"])
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype).to(self.device).eval()
        c = self.model.config
        self.a, self.r = c.n_input_layers, c.n_recurrent_layers
        self.o0 = c.num_hidden_layers - c.n_output_layers
        self.d = c.hidden_size
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        self.stop_ids = set(gen_eos if isinstance(gen_eos, (list, tuple)) else ([gen_eos] if gen_eos is not None else []))
        if self.tok.eos_token_id is not None:
            self.stop_ids.add(self.tok.eos_token_id)
        from transformers import masking_utils as mu

        self._mu = mu
        self.info["recurrent_kv_cache_mode"] = getattr(c, "recurrent_kv_cache_mode", None)

    def prompt_ids(self, ex, protocol):
        msgs = [{"role": "user", "content": ex["question"].strip() + "\nAnswer with only the final number."}]
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text = text + "The answer is"
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)

    def _run(self, layers, h, e):
        for l in layers:
            h = l(h, attention_mask=e["masks"][l.attention_type], position_embeddings=e["pe"][l.attention_type],
                  position_ids=e["pos"], cache=None)
            h = h[0] if isinstance(h, tuple) else h
        return h

    def encode(self, ids, cache, start):
        import torch

        M = self.model.model
        x = M.embed_tokens(torch.tensor([ids], device=self.device))
        S = x.shape[1]
        pos = torch.arange(S, device=self.device)[None]
        cp = pos[0]
        mk = dict(config=self.model.config, inputs_embeds=x, input_embeds=x, attention_mask=None, cache=None,
                  past_key_values=None, cache_position=cp, position_ids=pos)
        masks = {"full_attention": _filtered_call(self._mu.create_causal_mask, **mk),
                 "sliding_attention": _filtered_call(self._mu.create_sliding_window_causal_mask, **mk)}
        pe = {t: M.rotary_emb(x, pos, t) for t in {l.attention_type for l in M.layers}}
        e = dict(masks=masks, pe=pe, pos=pos)
        h_in = self._run(M.layers[: self.a], x, e)
        e["inj"] = M.norm(h_in)
        return Ctx(emb=h_in, extra=e, S=S, start=start)

    def init_state(self, ctx, seed, start):
        return ctx.emb

    def step(self, h, ctx, loop, cache):
        M = self.model.model
        return self._run(M.layers[self.a:self.a + self.r], M.norm(h) + ctx.extra["inj"], ctx.extra)

    def readout(self, h, ctx, cache):
        M = self.model.model
        x = self._run(M.layers[self.o0:], h, ctx.extra)
        return self.model.lm_head(M.norm(x)[:, -1:])[0, -1].float()

    def scopes(self, X):
        s = super().scopes(X)
        Xd = X[:, 0] / (X[:, 0].norm(dim=-1, keepdim=True) + 1e-12)
        s["last_dir"] = Xd[:, -1, :]
        return s

    def reference_logits(self, ids, T, h0):
        import torch

        c = self.model.config
        old = c.n_recurrent_loops
        try:
            c.n_recurrent_loops = T
            out = self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False)
            return out.logits[0, -1].float()
        finally:
            c.n_recurrent_loops = old


class MockCache(SlotCache):
    pass


class MockAdapter(DepthAdapter):
    """Tiny CPU recurrent model with smooth-ish nonautonomous dynamics, for testing the pipeline without a GPU."""

    name = "mock"
    supports_cache = True

    def load(self):
        import torch

        g = torch.Generator().manual_seed(0)
        self.d, self.V = 48, 128
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.E = torch.randn(self.V, self.d, generator=g) * 0.5
        self.W = torch.randn(self.d, self.d, generator=g) / math.sqrt(self.d) * 0.9
        self.U = torch.randn(self.d, self.d, generator=g) / math.sqrt(self.d)
        self.Wk = torch.randn(self.d, self.d, generator=g) / math.sqrt(self.d)
        self.Wo = torch.randn(self.d, self.V, generator=g) / math.sqrt(self.d) * 3
        self.stop_ids = {10}
        self.info.update(repo="mock")

    def prompt_ids(self, ex, protocol):
        return [min(ord(c), self.V - 1) for c in ("Q:" + ex["question"][:60] + "\nA:")]

    def decode(self, toks):
        return "".join(chr(t) for t in toks)

    def answer_complete(self, text):
        return len(text) >= 4

    def new_cache(self, max_len):
        return SlotCache(1, self.d, max_len, self.dtype, self.device, layers_per_loop=1, first_core=2)

    def encode(self, ids, cache, start):
        import torch

        ids_t = torch.tensor([ids])
        S = len(ids)
        if cache is not None:
            cache.begin(S)
        x = self.E[ids_t]
        if cache is not None:  # emulate attention to the past via cache of prelude "keys"
            kk, _ = cache.update(x[:, None], x[:, None], 0)
            allx = kk[:, 0]
        else:
            allx = x
        cs = allx.cumsum(1) / torch.arange(1, allx.shape[1] + 1)[None, :, None]
        emb = cs[:, -S:]
        return Ctx(emb=emb, S=S, start=start)

    def init_state(self, ctx, seed, start):
        return _trunc_normal_positional(ctx.S, self.d, start, seed, 0.3, self.device, self.dtype)

    def step(self, h, ctx, loop, cache):
        import torch

        z = torch.tanh(h @ self.W + ctx.emb @ self.U + 0.05 * math.sin(0.4 * loop))
        if cache is not None:  # a per-loop "KV" so that fill_skipped is exercised (same math without cache)
            kk, _ = cache.update((h @ self.Wk)[:, None], h[:, None], 2 + loop)
            src = kk[:, 0]
        else:
            src = h @ self.Wk
        z = z + 0.01 * src.mean(1, keepdim=True)
        return h + 0.3 * (z - 0.2 * h)

    def readout(self, h, ctx, cache):
        x = h[0, -1]
        x = (x - x.mean()) / (x.std() + 1e-6)
        return (x @ self.Wo).float()

    def reference_logits(self, ids, T, h0):
        ctx = self.encode(ids, None, 0)
        h = h0
        for t in range(T):
            h = self.step(h, ctx, t, None)
        return self.readout(h, ctx, None)


ADAPTERS = {"huginn": HuginnAdapter, "ouro": OuroAdapter, "dory": DoryAdapter, "mock": MockAdapter}


# ======================================================================================================================
# 7. Generic greedy generation with per-forward controllers (prefill + decode), cache or no-cache
# ======================================================================================================================


def _sync(adapter):
    import torch

    if getattr(adapter, "device", None) is not None and adapter.device.type == "cuda":
        torch.cuda.synchronize()


def generate(adapter, prompt, T, seed, max_new, controller_fn=None, use_cache=None, capture_prefill=False,
             capture_tokens=(), stop_fn=None, forced_tokens=None, keep_logits=0):
    """Greedy decoding. controller_fn(phase, token_index) -> Controller (phase 'prefill'|'decode').
    forced_tokens: teacher-force these tokens (logits still recorded). Returns dict."""
    import torch

    use_cache = adapter.supports_cache if use_cache is None else (use_cache and adapter.supports_cache)
    ids = list(prompt)
    S0 = len(ids)
    work = dict(loops=0, jumps=0, skipped=0, forwards=0, positions=0, cache_copies=0)
    out = dict(tokens=[], logits=[], prefill_states=None, token_states={}, actions=[], exit_steps=[])
    _sync(adapter)
    t_start = time.perf_counter()
    cache = adapter.new_cache(S0 + max_new + 2) if use_cache else None
    with torch.inference_mode():
        n_steps = max_new if forced_tokens is None else len(forced_tokens)
        for i in range(n_steps + 1):
            phase = "prefill" if i == 0 else "decode"
            if use_cache:
                chunk, start = (ids, 0) if i == 0 else ([ids[-1]], len(ids) - 1)
            else:
                chunk, start = ids, 0
            ctx = adapter.encode(chunk, cache, start)
            h0 = adapter.init_state(ctx, seed, start)
            ctrl = controller_fn(phase, i) if controller_fn else None
            cap = (i == 0 and capture_prefill) or (i in capture_tokens)
            h, states, w, acts = run_recurrence(adapter, ctx, h0, T, ctrl, cache, capture=cap)
            logits = adapter.readout(h, ctx, cache)
            if cache is not None:
                cache.advance()
            for k in ("loops", "jumps", "skipped"):
                work[k] += w[k]
            work["forwards"] += 1
            work["positions"] += ctx.S
            out["exit_steps"].append(w["exit_at"] if w["exit_at"] is not None else T)
            out["actions"].extend([dict(a, phase=phase, i=i) for a in acts])
            if cap:
                if i == 0:
                    out["prefill_states"] = states
                else:
                    out["token_states"][i] = [s[:, -1:] if s is not None else None for s in states]
            if i == 0:
                out["first_logits"] = logits
                out["prefill_final"] = h.float().clone()
                out["prefill_work"] = dict(w)
            if keep_logits and len(out["logits"]) < keep_logits:
                out["logits"].append(torch.log_softmax(logits, -1))
            if i == n_steps:
                break
            nxt = int(forced_tokens[i]) if forced_tokens is not None else int(torch.argmax(logits).item())
            out["tokens"].append(nxt)
            ids.append(nxt)
            if forced_tokens is None:
                if nxt in adapter.stop_ids:
                    break
                if stop_fn is not None and stop_fn(adapter.decode(out["tokens"])):
                    break
    _sync(adapter)
    out["time_s"] = time.perf_counter() - t_start
    if cache is not None:
        work["cache_copies"] = cache.copies
    out["work"] = work
    out["text"] = adapter.decode([t for t in out["tokens"] if t not in adapter.stop_ids])
    return out


def kl_logp(lp_ref, lp_int) -> float:
    """KL(ref || int) from log-probabilities (nats)."""
    import torch

    return float(torch.sum(lp_ref.exp() * (lp_ref - lp_int)).item())


def js_logp(lp_ref, lp_int) -> float:
    import torch

    m = torch.logaddexp(lp_ref, lp_int) - math.log(2)
    return 0.5 * float(torch.sum(lp_ref.exp() * (lp_ref - m)).item()) + 0.5 * float(torch.sum(lp_int.exp() * (lp_int - m)).item())


def readout_compare(ref: dict, intv: dict) -> dict:
    """Distribution comparison at identical textual prefixes (positions before the first token divergence)."""
    import torch

    lr, li = ref["logits"], intv["logits"]
    r = dict(kl_first=kl_logp(lr[0], li[0]), js_first=js_logp(lr[0], li[0]),
             top1_flip_first=int(torch.argmax(lr[0]).item() != torch.argmax(li[0]).item()))
    top = torch.argmax(lr[0]).item()
    srt = torch.sort(lr[0], descending=True).values
    r["ref_margin_first"] = float((srt[0] - srt[1]).item())
    r["int_margin_on_ref_top"] = float((li[0][top] - torch.max(torch.cat([li[0][:top], li[0][top + 1:]]))).item())
    r["top5_overlap_first"] = len(set(torch.topk(lr[0], 5).indices.tolist()) & set(torch.topk(li[0], 5).indices.tolist())) / 5
    kls = []
    for j in range(min(len(lr), len(li))):
        kls.append(kl_logp(lr[j], li[j]))
        if j >= len(ref["tokens"]) or j >= len(intv["tokens"]) or ref["tokens"][j] != intv["tokens"][j]:
            break
    r["kl_mean_matched"] = float(sum(kls) / len(kls))
    r["kl_max_matched"] = float(max(kls))
    r["n_matched_positions"] = len(kls)
    return r


# ======================================================================================================================
# 8. Recurrent-depth experiment stages
# ======================================================================================================================


def env_manifest() -> dict:
    m = dict(python=sys.version, platform=platform.platform(), script_version=VERSION,
             script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest())
    with contextlib.suppress(Exception):
        import torch

        m.update(torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            m.update(gpu=torch.cuda.get_device_name(0),
                     gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    for mod in ("transformers", "huggingface_hub", "tokenizers", "numpy", "pandas", "scipy", "sklearn", "matplotlib"):
        with contextlib.suppress(Exception):
            m[mod] = __import__(mod).__version__
    return m


def _scope_stack(states):
    import torch

    return torch.stack([s for s in states])  # [n, 1, S, d]


def _feat_at(H, t):
    """Causal features at t from a [T+1, D] stack (scope tensor)."""
    if t < 2:
        return {}
    return past_features([H[i] for i in range(max(0, t - 3), t + 1)])


def _is_numeric_bench(bench):
    return bench in ("gsm8k", "svamp", "synth_arith")


def _score(ex, text, protocol="direct"):
    pred = parse_number(text) if protocol == "direct" else parse_number_cot(text)
    return pred, num_equal(pred, ex.get("answer_num"))


def stage_e0(adapter, st, P, out, root, force):
    import torch

    stage = Stage(root, "E0_sanity", force)
    if stage.finished:
        return
    T = st["T_main"]
    exs = ordered_sample(load_bench(out, st["primary"]), P["n_e0"])
    res = []
    for ex in exs:
        ids = adapter.prompt_ids(ex, "direct")
        seed = example_seed(ex["id"])
        r = dict(example_id=ex["id"], prompt_len=len(ids))
        with torch.inference_mode():
            ctx = adapter.encode(ids, None, 0)
            h0 = adapter.init_state(ctx, seed, 0)
            h, states, _, _ = run_recurrence(adapter, ctx, h0, T, None, None, capture=True)
            lg = adapter.readout(h, ctx, None)
            try:
                ref = adapter.reference_logits(ids, T, h0)
                if ref is not None:
                    r["uninstr_max_abs_logit_diff"] = float((ref - lg).abs().max().item())
                    r["uninstr_top1_agree"] = bool(torch.argmax(ref).item() == torch.argmax(lg).item())
                    r["uninstr_kl"] = kl_logp(torch.log_softmax(ref, -1), torch.log_softmax(lg, -1))
            except Exception as e:  # noqa: BLE001
                r["uninstr_error"] = f"{type(e).__name__}: {e}"[:500]
            diffs = []
            for t in sorted({1, max(1, T // 2), T - 1}):
                hr, _, _, _ = run_recurrence(adapter, ctx, states[t].to(adapter.dtype), T, None, None, t0=t)
                diffs.append(float((adapter.readout(hr, ctx, None) - lg).abs().max().item()))
            r["replay_max_abs_logit_diff"] = max(diffs)
        if adapter.supports_cache:
            a = generate(adapter, ids, T, seed, 10, use_cache=True, capture_prefill=True)
            b = generate(adapter, ids, T, seed, 10, use_cache=False)
            n = min(len(a["tokens"]), len(b["tokens"]))
            agree = 0
            while agree < n and a["tokens"][agree] == b["tokens"][agree]:
                agree += 1
            r["cache_vs_nocache_prefix_agree"] = agree / max(1, n)
            r["cache_vs_nocache_first_logit_diff"] = float((a["first_logits"] - b["first_logits"]).abs().max().item())
            # oracle injection through the jump machinery must leave the prefill readout unchanged
            H = a["prefill_states"]
            o = generate(adapter, ids, T, seed, 1, use_cache=True,
                         controller_fn=lambda ph, i: FixedJump(min(3, T - 1), 1, lambda f, t, k: H[t + k], "oracle")
                         if ph == "prefill" else None)
            r["oracle_jump_first_logit_diff"] = float((o["first_logits"] - a["first_logits"]).abs().max().item())
        # seed sensitivity of the direct answer
        answers = []
        for ds in range(3):
            g = generate(adapter, ids, T, seed + ds, 12, stop_fn=adapter.answer_complete)
            answers.append(parse_number(g["text"]))
        r["seed_answers"] = answers
        r["seed_agree"] = len({a for a in answers}) == 1
        res.append(r)
        LOG.info(f"E0 {ex['id']}: {json.dumps({k: v for k, v in r.items() if k != 'seed_answers'}, default=str)}")
    import numpy as np

    def agg(key, fn):
        vals = [x[key] for x in res if key in x and x[key] is not None]
        return fn(vals) if vals else None

    summ = dict(n=len(res), T=T,
                uninstr_max_abs_logit_diff=agg("uninstr_max_abs_logit_diff", max),
                uninstr_top1_agree_rate=agg("uninstr_top1_agree", lambda v: float(np.mean(v))),
                replay_max_abs_logit_diff=agg("replay_max_abs_logit_diff", max),
                cache_vs_nocache_prefix_agree=agg("cache_vs_nocache_prefix_agree", lambda v: float(np.mean(v))),
                oracle_jump_first_logit_diff=agg("oracle_jump_first_logit_diff", max),
                seed_agree_rate=agg("seed_agree", lambda v: float(np.mean(v))),
                uninstr_errors=[x["uninstr_error"] for x in res if "uninstr_error" in x][:3])
    # G0: replay is exact; uninstrumented reference agrees at top-1 and to within bf16 noise
    g0 = (summ["replay_max_abs_logit_diff"] is not None and summ["replay_max_abs_logit_diff"] <= 1e-3
          and (summ["uninstr_top1_agree_rate"] in (None, 1.0))
          and (summ["oracle_jump_first_logit_diff"] in (None,) or summ["oracle_jump_first_logit_diff"] <= 1e-3))
    summ["G0_pass"] = bool(g0)
    stage.add("checks", res)
    stage.finish(summ)
    LOG.info(f"E0 summary: {summ}")


def stage_acc_e1(adapter, st, P, out, root, force, smoke):
    import numpy as np
    import torch

    stage = Stage(root, "E1_capture", force)
    if stage.finished:
        return
    states_dir = root / "states"
    states_dir.mkdir(exist_ok=True)
    ood = set(st.get("ood_budgets", []))
    budgets = sorted(set(st["budgets_acc"]) | set(st["budgets_traj"]))
    for bench in st["benchmarks"]:
        if smoke and bench != st["primary"] and bench != "synth_arith":
            continue
        try:
            all_ex = load_bench(out, bench)
        except FileNotFoundError as e:
            LOG.warning(str(e))
            continue
        exs = ordered_sample(all_ex, P["n_acc"])
        for T in budgets:
            capture_T = T in st["budgets_traj"]
            for idx, ex in enumerate(exs):
                key = f"{bench}|{T}|{ex['id']}"
                if key in stage.done_ids:
                    continue
                cap = capture_T and idx < P["n_e1"]
                ids = adapter.prompt_ids(ex, "direct")
                seed = example_seed(ex["id"])
                g = generate(adapter, ids, T, seed, 12, capture_prefill=cap, stop_fn=adapter.answer_complete)
                pred, ok = _score(ex, g["text"])
                stage.add("acc", dict(model=adapter.name, benchmark=bench, protocol="direct", T=T, ood=T in ood,
                                      example_id=ex["id"], split=ex["split"], pred=pred, gold=ex.get("answer"),
                                      correct=ok, text=g["text"][:200], n_tokens=len(g["tokens"]), time_s=g["time_s"],
                                      prompt_len=len(ids), complexity=json.dumps(ex.get("complexity", {}))))
                if cap:
                    X = _scope_stack(g["prefill_states"])
                    meta = dict(model=adapter.name, benchmark=bench, example_id=ex["id"], split=ex["split"],
                                seed=seed, decode_token_index=-1, ood=T in ood, correct_ref=ok, answer_ref=pred,
                                prompt_len=len(ids), n_valid_positions=len(ids),
                                problem_complexity=json.dumps(ex.get("complexity", {})))
                    for scope, H in adapter.scopes(X).items():
                        rows, steps = trajectory_rows(H, st["horizons"], dict(meta, state_scope=scope))
                        stage.add("anchors", rows)
                        stage.add("steps", steps)
                        if scope == "last" and idx < P["n_save_states"] and bench == st["primary"]:
                            np.save(states_dir / f"{bench}_T{T}_{ex['id']}_last.npy", H.cpu().numpy().astype(np.float32))
                    # effective dimensionality of the full-tensor trajectory (F12)
                    Hf = adapter.scopes(X)["last"].double()
                    Hc = Hf - Hf.mean(0, keepdim=True)
                    sv = torch.linalg.svdvals(Hc)
                    pr = float((sv**2).sum() ** 2 / ((sv**4).sum() + 1e-30))
                    stage.add("trajdim", dict(meta, T=T, participation_ratio_last=pr,
                                              top_sv_frac=float((sv[0] ** 2 / (sv**2).sum()).item())))
                    del X
                stage.example_done(key)
            LOG.info(f"E1/acc {adapter.name} {bench} T={T} done")
    stage.finish(dict(budgets=budgets))


def stage_cot(adapter, st, P, out, root, force):
    """Visible-CoT reference generation: accuracy depth sweep + within-token trajectories at sampled tokens."""
    stage = Stage(root, "E1_cot", force)
    if stage.finished:
        return
    exs = ordered_sample(load_bench(out, st["primary"]), P["n_cot"])
    T_cap = st["T_main"]
    for T in st["budgets_acc"]:
        for ex in exs:
            key = f"{T}|{ex['id']}"
            if key in stage.done_ids:
                continue
            ids = adapter.prompt_ids(ex, "cot")
            seed = example_seed(ex["id"])
            cap_tokens = set(range(1, P["max_new_cot"], 8)) if T == T_cap else set()
            g = generate(adapter, ids, T, seed, P["max_new_cot"], capture_tokens=cap_tokens)
            pred, ok = _score(ex, g["text"], "cot")
            stage.add("acc", dict(model=adapter.name, benchmark=st["primary"], protocol="cot", T=T,
                                  example_id=ex["id"], split=ex["split"], pred=pred, gold=ex.get("answer"), correct=ok,
                                  text=g["text"][:3000], n_tokens=len(g["tokens"]), time_s=g["time_s"],
                                  prompt_len=len(ids), finished=bool(g["tokens"] and g["tokens"][-1] in adapter.stop_ids)))
            for i, sts in g["token_states"].items():
                H = _scope_stack(sts)[:, 0, 0, :]
                meta = dict(model=adapter.name, benchmark=st["primary"], example_id=ex["id"], split=ex["split"],
                            seed=seed, decode_token_index=i, ood=False, correct_ref=ok, answer_ref=pred,
                            prompt_len=len(ids), n_valid_positions=1, state_scope="decode",
                            problem_complexity=json.dumps(ex.get("complexity", {})))
                rows, steps = trajectory_rows(H, st["horizons"], meta)
                stage.add("anchors", rows)
                stage.add("steps", steps)
            stage.example_done(key, flush_every=4)
        LOG.info(f"CoT {adapter.name} T={T} done")
    stage.finish({})


def stage_e3(adapter, st, P, out, root, force):
    """Perturbation-based causal importance at fixed RMS, loop deletion, and readout-vs-depth curves."""
    import torch

    stage = Stage(root, "E3_importance", force)
    if stage.finished:
        return
    T = st["T_main"]
    anchors = sorted(t for t in {1, 2, 3, 4, 6, 8, 12, 16, 24} if t < T)
    for bench in [st["primary"], "synth_arith"]:
        try:
            exs = ordered_sample(load_bench(out, bench), P["n_e3"])
        except FileNotFoundError:
            continue
        for ex in exs:
            key = f"{bench}|{ex['id']}"
            if key in stage.done_ids:
                continue
            ids = adapter.prompt_ids(ex, "direct")
            seed = example_seed(ex["id"])
            with torch.inference_mode():
                ctx = adapter.encode(ids, None, 0)
                h0 = adapter.init_state(ctx, seed, 0)
                h, states, _, _ = run_recurrence(adapter, ctx, h0, T, None, None, capture=True)
                lp_ref = torch.log_softmax(adapter.readout(h, ctx, None), -1)
                top_ref = int(torch.argmax(lp_ref).item())
                Hf = adapter.scopes(_scope_stack(states))["full"]
                for t in range(1, T + 1):  # readout-vs-depth: KL(final || readout at t)
                    lp_t = torch.log_softmax(adapter.readout(states[t].to(adapter.dtype), ctx, None), -1)
                    stage.add("readout_curve", dict(model=adapter.name, benchmark=bench, example_id=ex["id"],
                                                    split=ex["split"], T=T, t=t, kl_to_final=kl_logp(lp_ref, lp_t),
                                                    top1_eq_final=int(torch.argmax(lp_t).item() == top_ref)))
                for t in anchors:
                    feats = _feat_at(Hf, t)
                    base = dict(model=adapter.name, benchmark=bench, example_id=ex["id"], split=ex["split"], T=T, t=t,
                                complexity=json.dumps(ex.get("complexity", {})), **{f"f_{k}": v for k, v in feats.items()})
                    ht = states[t]
                    rms = ht.norm() / math.sqrt(ht.numel())
                    for s in range(3):
                        g = torch.Generator(device=ht.device).manual_seed(seed + 7919 * s + t)
                        n = torch.randn(ht.shape, generator=g, device=ht.device)
                        n = n / (n.norm() / math.sqrt(n.numel())) * 0.05 * rms
                        hp, _, _, _ = run_recurrence(adapter, ctx, (ht + n).to(adapter.dtype), T, None, None, t0=t)
                        lp = torch.log_softmax(adapter.readout(hp, ctx, None), -1)
                        stage.add("perturb", dict(base, kind="noise_rms5pct", rep=s, kl=kl_logp(lp_ref, lp),
                                                  flip=int(torch.argmax(lp).item() != top_ref)))
                    if t + 1 <= T:  # delete loop t (persistence over one step) vs the same-budget control
                        hd, _, _, _ = run_recurrence(adapter, ctx, ht.to(adapter.dtype), T, None, None, t0=t + 1)
                        lp = torch.log_softmax(adapter.readout(hd, ctx, None), -1)
                        stage.add("perturb", dict(base, kind="delete_loop", rep=0, kl=kl_logp(lp_ref, lp),
                                                  flip=int(torch.argmax(lp).item() != top_ref)))
                lp_s = torch.log_softmax(adapter.readout(states[T - 1].to(adapter.dtype), ctx, None), -1)
                stage.add("perturb", dict(model=adapter.name, benchmark=bench, example_id=ex["id"], split=ex["split"],
                                          T=T, t=-1, kind="shorter_budget_T-1", rep=0, kl=kl_logp(lp_ref, lp_s),
                                          flip=int(torch.argmax(lp_s).item() != top_ref),
                                          complexity=json.dumps(ex.get("complexity", {}))))
            stage.example_done(key)
    stage.finish({})


def _e4_conditions(H, t, k, seed):
    """Injected-state constructors for one (t, k). H: list of captured fp32 states [1,S,d]."""
    import torch

    hist = [H[i] for i in range(t - 2, t + 1)]

    def per_pos_rescale(p, ref):
        return p * (ref.norm(dim=-1, keepdim=True) / (p.norm(dim=-1, keepdim=True) + 1e-12))

    p2 = extrapolate(hist, k, 2)

    def rand_pert():
        g = torch.Generator(device=H[t].device).manual_seed(seed + 31 * t + k)
        n = torch.randn(H[t].shape, generator=g, device=H[t].device)
        return H[t + k] + n / n.norm() * (H[t + k] - p2).norm()

    return {
        "oracle": lambda: H[t + k].clone(),
        "persistence": lambda: extrapolate(hist, k, 0),
        "linear": lambda: extrapolate(hist, k, 1),
        "quadratic": lambda: p2.clone(),
        "damped50": lambda: extrapolate(hist, k, 2, lam=0.5),
        "quadratic_normmatch": lambda: per_pos_rescale(p2, H[t]),
        "quadratic_oraclenorm": lambda: per_pos_rescale(p2, H[t + k]),
        "random_matched_rms": rand_pert,
    }


def stage_e4(adapter, st, P, out, root, force):

    stage = Stage(root, "E4_interventions", force)
    if stage.finished:
        return
    T = st["T_main"]
    exs = ordered_sample(load_bench(out, st["primary"]), P["n_e4"])
    for ex in exs:
        if ex["id"] in stage.done_ids:
            continue
        ids = adapter.prompt_ids(ex, "direct")
        seed = example_seed(ex["id"])
        ref = generate(adapter, ids, T, seed, 12, capture_prefill=True, stop_fn=adapter.answer_complete, keep_logits=16)
        H = ref["prefill_states"]
        Hs = adapter.scopes(_scope_stack(H))
        ref_pred, ref_ok = _score(ex, ref["text"])
        cfgs = [(t, k, "grid") for t in st["anchor_ts"] for k in st["e4_horizons"] if 2 <= t and t + k <= T]
        if T >= 12:
            cand = list(range(4, T - 4))
            ra = {t: _feat_at(Hs["full"], t).get("rel_accel", float("nan")) for t in cand}
            ra = {t: v for t, v in ra.items() if not math.isnan(v)}
            if ra:
                cfgs.append((min(ra, key=ra.get), 4, "strat_low_accel"))
                cfgs.append((max(ra, key=ra.get), 4, "strat_high_accel"))
        cfgs = cfgs[: P["e4_max_anchor_cfg"]]
        base = dict(model=adapter.name, benchmark=st["primary"], example_id=ex["id"], split=ex["split"], T=T,
                    answer_ref=ref_pred, correct_ref=ref_ok, text_ref=ref["text"][:100],
                    complexity=json.dumps(ex.get("complexity", {})))
        rows = []
        for (t, k, tag) in cfgs:
            feats = _feat_at(Hs["full"], t)
            conds = _e4_conditions(H, t, k, seed)
            for cname, mk in conds.items():
                inj = mk()
                ctrl = (lambda inj_=inj, t_=t, k_=k, c_=cname:
                        (lambda ph, i: FixedJump(t_, k_, lambda f, tt, kk: inj_, c_) if ph == "prefill" else None))()
                g = generate(adapter, ids, T, seed, 12, controller_fn=ctrl, stop_fn=adapter.answer_complete,
                             keep_logits=16)
                pred, ok = _score(ex, g["text"])
                err = (inj - H[t + k]).norm().item()
                fin = g["prefill_final"]
                r = dict(base, t=t, k=k, anchor_cfg=tag, condition=cname, answer_int=pred, correct_int=ok,
                         answer_flip=int(not num_equal(pred, ref_pred) if ref_pred is not None else pred is not None),
                         state_err=err, state_err_rel=err / (H[t + k].norm().item() + 1e-12),
                         state_err_past=err / (feats.get("causal_scale", float("nan")) * math.sqrt(1) + 1e-12),
                         final_dist_rel_full=((fin - ref["prefill_final"]).norm() / ref["prefill_final"].norm()).item(),
                         final_dist_rel_last=((fin[:, -1] - ref["prefill_final"][:, -1]).norm() /
                                              ref["prefill_final"][:, -1].norm()).item(),
                         loops=g["work"]["loops"], time_s=g["time_s"], **{f"f_{kk}": v for kk, v in feats.items()})
                r.update(readout_compare(ref, g))
                rows.append(r)
        for k in sorted({c[1] for c in cfgs}):  # same number of real calls, no jump
            g = generate(adapter, ids, T - k, seed, 12, stop_fn=adapter.answer_complete, keep_logits=16)
            pred, ok = _score(ex, g["text"])
            r = dict(base, t=-1, k=k, anchor_cfg="control", condition="shorter_budget", answer_int=pred,
                     correct_int=ok, answer_flip=int(not num_equal(pred, ref_pred)), loops=g["work"]["loops"],
                     time_s=g["time_s"])
            r.update(readout_compare(ref, g))
            rows.append(r)
        stage.add("interventions", rows)
        stage.example_done(ex["id"], flush_every=4)
    stage.finish({})


def fit_policies(root: Path, st: dict, T: int) -> dict:
    """Fit calibrated policy tables (calib split only) for the prefill ('full' scope) and decode tokens."""
    import numpy as np

    out = {}
    for src, scope, phase in (("E1_capture", "full", "prefill"), ("E1_cot", "decode", "decode")):
        df = read_table(root / src, "anchors")
        if df.empty:
            continue
        df = df[(df["state_scope"] == scope) & (df["T"] == T) & (df["split"] == "calib")]
        if df["example_id"].nunique() < 4:
            df = read_table(root / src, "anchors")
            df = df[(df["state_scope"] == scope) & (df["T"] == T) & (df["split"].isin(["calib", "dev"]))]
        if df.empty:
            continue
        min_prompts = 30 if df["example_id"].nunique() >= 60 else max(2, df["example_id"].nunique() // 3)
        tables = {kind: PolicyTable.fit(df, kind, min_prompts=min_prompts, use_jerk=st["jerk_policy"])
                  for kind in ("geometry", "depth", "speed", "disagreement")}
        dd = df[~df["uses_h0"] & (df["k"] == 1)]
        best = np.minimum(dd["E1_past"], dd["E2_past"]).replace([np.inf, -np.inf], np.nan).dropna()
        dd2 = df[~df["uses_h0"] & (df["k"] == 2)]
        best2 = np.minimum(dd2["E1_past"], dd2["E2_past"]).replace([np.inf, -np.inf], np.nan).dropna()
        taus = sorted({round(float(best.quantile(q)), 6) for q in (0.25, 0.5, 0.75, 0.9)} |
                      ({round(float(best2.quantile(0.5)), 6)} if len(best2) else set()))
        late = df[(df["t"] >= T // 2)]
        relchg = (late["speed"] / late["state_norm"]).replace([np.inf, -np.inf], np.nan).dropna()
        exit_thr = [float(relchg.quantile(q)) for q in (0.25, 0.5)] if len(relchg) else []
        out[phase] = dict(tables={k: v.to_json() for k, v in tables.items()}, taus=taus, exit_thresholds=exit_thr,
                          n_prompts=int(df["example_id"].nunique()), scope=scope)
    return out


def _e5_configs(st, pol, T, cot=False):
    """Named configurations: (name, T_eff, controller factory(rng) -> controller_fn)."""
    pre = pol.get("prefill")
    dec = pol.get("decode")
    min_fresh = 4 if st["jerk_policy"] else 3
    k_max = st["k_max"]

    def mk_policy(kind, tau_pre, tau_dec, force_order=None):
        def factory(rng):
            tp = PolicyTable(pre["tables"][kind]) if pre else None
            td = PolicyTable(dec["tables"][kind]) if dec else None

            def fn(ph, i):
                if (ph == "prefill" or not st["use_cache"]) and tp is not None:
                    return PolicyController(tp, tau_pre, k_max, min_fresh=min_fresh, force_order=force_order)
                if ph == "decode" and td is not None and tau_dec is not None:
                    return PolicyController(td, tau_dec, k_max, min_fresh=min_fresh, force_order=force_order)
                return None
            return fn
        return factory

    cfgs = [("full", T, lambda rng: None)]
    for Tp in sorted({max(1, T // 2), max(1, (3 * T) // 4)} - {T}):
        cfgs.append((f"fixed_depth_{Tp}", Tp, lambda rng: None))
    if pre:
        taus = pre["taus"]
        dtaus = dec["taus"] if dec else [None] * len(taus)

        def pick(lst, q):  # q in [0,1] -> element
            return lst[min(len(lst) - 1, int(round(q * (len(lst) - 1))))] if lst else None

        sel = taus if not cot else [pick(taus, 0.75)]
        for j, tau in enumerate(sel):
            td = pick(dtaus, j / max(1, len(sel) - 1)) if dec else None
            cfgs.append((f"geometry_tau{tau:.3g}", T, mk_policy("geometry", tau, td)))
            if not cot:
                cfgs.append((f"geometry_linear_tau{tau:.3g}", T, mk_policy("geometry", tau, td, force_order=1)))
        for q in ((0.5, 1.0) if not cot else (0.75,)):
            tau = pick(taus, q)
            td = pick(dtaus, q) if dec else None
            cfgs.append((f"depth_tau{tau:.3g}", T, mk_policy("depth", tau, td)))
            cfgs.append((f"speed_tau{tau:.3g}", T, mk_policy("speed", tau, td)))
        if not cot:
            tau = pick(taus, 0.75)
            cfgs.append((f"disagreement_tau{tau:.3g}", T, mk_policy("disagreement", tau, pick(dtaus, 0.75))))
            cfgs.append(("random_p0.5", T, lambda rng: (lambda ph, i: RandomJump(0.5, min(4, k_max), rng, min_fresh))))
        for thr in pre["exit_thresholds"]:
            cfgs.append((f"early_exit_{thr:.3g}", T, (lambda thr_: lambda rng: (lambda ph, i: EarlyExit(thr_, min_fresh)))(thr)))
    seen, uniq = set(), []
    for c in cfgs:  # a collapsed tau grid can produce duplicate names; keep the first
        if c[0] not in seen:
            seen.add(c[0])
            uniq.append(c)
    return uniq


def stage_e5(adapter, st, P, out, root, force, cot=False):
    stage = Stage(root, "E5_acceleration_cot" if cot else "E5_acceleration", force)
    if stage.finished:
        return
    T = st["T_main"]
    pol = fit_policies(root, st, T)
    jdump(pol, stage.dir / "policies.json")
    if "prefill" not in pol:
        LOG.warning("E5: no calibration rows -> policies unavailable; only baselines run")
    cfgs = _e5_configs(st, pol, T, cot=cot)
    jdump([c[0] for c in cfgs], stage.dir / "configs.json")
    pool = [e for e in load_bench(out, st["primary"]) if e["split"] == "test"]
    exs = ordered_sample(pool, P["n_e5_cot"] if cot else P["n_e5"], salt="e5")
    protocol = "cot" if cot else "direct"
    max_new = P["max_new_cot"] if cot else 12
    stop = None if cot else adapter.answer_complete
    reps = 1 if cot else P["e5_reps"]
    # warm-up (not recorded)
    for ex in exs[:2]:
        generate(adapter, adapter.prompt_ids(ex, protocol), T, 0, 4, stop_fn=stop)
    for ex in exs:
        if ex["id"] in stage.done_ids:
            continue
        ids = adapter.prompt_ids(ex, protocol)
        seed = example_seed(ex["id"])
        rng_order = random.Random(seed)
        rows, full_pred = [], {}
        for rep in range(reps):
            order = list(range(len(cfgs)))
            rng_order.shuffle(order)
            if 0 in order:  # make 'full' first so agreement can be computed
                order.remove(0)
                order.insert(0, 0)
            for ci in order:
                name, Teff, factory = cfgs[ci]
                g = generate(adapter, ids, Teff, seed, max_new, controller_fn=factory(random.Random(seed + rep)),
                             stop_fn=stop)
                pred, ok = _score(ex, g["text"], protocol)
                if name == "full":
                    full_pred[rep] = pred
                w = g["work"]
                rows.append(dict(model=adapter.name, benchmark=st["primary"], protocol=protocol, example_id=ex["id"],
                                 split=ex["split"], config=name, rep=rep, T=T, T_eff=Teff, time_s=g["time_s"],
                                 loops=w["loops"], jumps=w["jumps"], skipped=w["skipped"], forwards=w["forwards"],
                                 positions=w["positions"], cache_copies=w["cache_copies"],
                                 loops_per_forward=w["loops"] / max(1, w["forwards"]),
                                 prefill_loops=g["prefill_work"]["loops"], n_tokens=len(g["tokens"]), pred=pred,
                                 correct=ok, agree_full=int(num_equal(pred, full_pred.get(rep)) or
                                                            (pred is None and full_pred.get(rep) is None)),
                                 jump_ks=json.dumps([a["k"] for a in g["actions"]][:64])))
        stage.add("runs", rows)
        stage.example_done(ex["id"], flush_every=4)
    stage.finish(dict(configs=[c[0] for c in cfgs]))


def depth_worker(args, out: Path, profile: str) -> None:
    name = args.worker
    st = DEPTH_SETTINGS[name]
    P = PROFILES[profile]
    root = out / profile / name
    root.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "worker.log", tag=f"[{name}/{profile}] ")
    adapter = ADAPTERS[name](args, st)
    t0 = time.time()
    adapter.load()
    LOG.info(f"loaded {name} in {time.time() - t0:.0f}s")
    jdump(dict(env=env_manifest(), model=adapter.info, settings=st, profile=profile, sizes=P,
               args={k: v for k, v in vars(args).items()}), root / "manifest.json")
    smoke = profile == "smoke"
    stages = [("E0", lambda: stage_e0(adapter, st, P, out, root, args.force)),
              ("E1", lambda: stage_acc_e1(adapter, st, P, out, root, args.force, smoke))]
    if st["cot"]:
        stages.append(("E1_cot", lambda: stage_cot(adapter, st, P, out, root, args.force)))
    stages += [("E3", lambda: stage_e3(adapter, st, P, out, root, args.force)),
               ("E4", lambda: stage_e4(adapter, st, P, out, root, args.force)),
               ("E5", lambda: stage_e5(adapter, st, P, out, root, args.force))]
    if st["cot"]:
        stages.append(("E5_cot", lambda: stage_e5(adapter, st, P, out, root, args.force, cot=True)))
    status = jload(root / "status.json", {})
    for sname, fn in stages:
        if args.stages and sname not in args.stages:
            continue
        t1 = time.time()
        try:
            LOG.info(f"=== stage {sname} ===")
            fn()
            status[sname] = dict(ok=True, minutes=round((time.time() - t1) / 60, 2))
        except Exception as e:  # noqa: BLE001
            LOG.error(f"stage {sname} FAILED: {e}\n{traceback.format_exc()}")
            status[sname] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:2000], minutes=round((time.time() - t1) / 60, 2))
        # merge with disk: parallel workers on disjoint --stages share this file
        status = {**(jload(root / "status.json", {}) or {}), sname: status[sname]}
        jdump(status, root / "status.json")
        with contextlib.suppress(Exception):
            import torch

            torch.cuda.empty_cache()
    if not all(v.get("ok") for k, v in status.items() if not args.stages or k in args.stages):
        sys.exit(3)


# ======================================================================================================================
# 9. Continuous chain-of-thought: CODI-GPT2 (Dilgren & Wiegreffe 2026 checkpoints)
# ======================================================================================================================


class CODIModel:
    """Single-file reimplementation of CODIInference: GPT-2 + merged LoRA (r=128, alpha=32) + prj MLP/LayerNorm.
    Feedback embedding = prj(ln_f(h_last)). bot/eot/pad are raw ids 50258/50259/50257 (not in the tokenizer)."""

    BOT, EOT, PAD, EOS = 50258, 50259, 50257, 50256

    def __init__(self, task, args):
        self.task, self.args = task, args
        self.info = {}

    def load(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer, GPT2LMHeadModel

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        self.dtype = torch.bfloat16 if dev == "cuda" else torch.float32  # reference runs bf16; fp32 only for CPU tests
        repo = MODELS["codi"]["repo"].format(task=self.task)
        local = getattr(self.args, "codi_local_ckpt", None)
        path = local.format(task=self.task) if local else hf_hub_download(repo, "pytorch_model.bin",
                                                                            revision=self.args.codi_revision)
        self.tok = AutoTokenizer.from_pretrained("openai-community/gpt2", use_fast=False)
        base = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", torch_dtype=torch.float32)
        base.resize_token_embeddings(50260)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        pre = "codi.base_model.model."
        new, lora, prj = {}, {}, {}
        for k, v in sd.items():
            if k.startswith(pre):
                kk = k[len(pre):]
                if ".lora_A." in kk:
                    lora.setdefault(kk.split(".lora_A.")[0], {})["A"] = v.float()
                elif ".lora_B." in kk:
                    lora.setdefault(kk.split(".lora_B.")[0], {})["B"] = v.float()
                else:
                    new[kk.replace(".base_layer.", ".")] = v.float()
            elif k.startswith("prj."):
                prj[k[4:]] = v.float()
        scale = 32 / 128
        for mod, ab in lora.items():  # GPT-2 Conv1D weight is [in, out]; peft fan_in_fan_out -> transpose
            new[mod + ".weight"] = new[mod + ".weight"] + (ab["B"] @ ab["A"]).T * scale
        missing, unexpected = base.load_state_dict(new, strict=False)
        missing = [m for m in missing if not m.endswith((".attn.bias", ".attn.masked_bias"))]
        self.info.update(repo=repo, ckpt=str(path), lora_modules=len(lora), missing=missing[:20],
                         unexpected=list(unexpected)[:20])
        if missing or unexpected:
            raise RuntimeError(f"CODI state-dict mismatch: missing={missing[:5]} unexpected={list(unexpected)[:5]}")
        base.tie_weights()
        self.model = base.to(self.device, self.dtype).eval()
        nn = torch.nn
        self.prj = nn.Sequential(nn.Dropout(0.0), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, 768))
        self.prj.add_module("ln", nn.LayerNorm(768))
        self.prj.load_state_dict(prj)
        self.prj = self.prj.to(self.device, self.dtype).eval()
        self.wte = self.model.transformer.wte
        self.vocab = self.model.config.vocab_size  # 50260

    # -- primitives ---------------------------------------------------------------------------------------------
    def prompt_ids(self, ex):
        return self.tok(ex["question"].strip(), add_special_tokens=True)["input_ids"] + [self.BOT]

    def _fwd(self, pkv, ids=None, embeds=None):
        import torch

        if ids is not None:
            out = self.model(input_ids=torch.tensor([ids], device=self.device), past_key_values=pkv, use_cache=True,
                             output_hidden_states=True)
        else:
            out = self.model(inputs_embeds=embeds, past_key_values=pkv, use_cache=True, output_hidden_states=True)
        return out

    def _feedback(self, out):
        return self.prj(out.hidden_states[-1])  # [1, n, 768] -- one feedback vector per position

    @staticmethod
    def _cache_len(pkv):
        return pkv.get_seq_length() if hasattr(pkv, "get_seq_length") else pkv[0][0].shape[-2]

    def answer(self, pkv, max_new, keep_logits=16):
        import torch

        out = self._fwd(pkv, embeds=self.wte(torch.tensor([[self.EOT]], device=self.device)))
        toks, lps = [], []
        for _ in range(max_new):
            logits = out.logits[0, -1, : self.vocab - 1].float()
            if len(lps) < keep_logits:
                lps.append(torch.log_softmax(logits, -1))
            nxt = int(torch.argmax(logits).item())
            if nxt == self.EOS:
                break
            toks.append(nxt)
            out = self._fwd(out.past_key_values, ids=[nxt])
        text = self.tok.decode([t for t in toks if t < 50257])
        return dict(tokens=toks, logits=lps, text=text)

    def norm_answer(self, text):
        a = text.split("The answer is:")[-1] if "The answer is:" in text else text
        return a.strip().lower().replace(",", "").replace(" ", "")

    def run(self, ids, n_latent, plan=None, max_new=48, capture=True):
        """plan: None (serial) or dict(t=..., k=..., embeds=[k tensors] or None, mode='block'|'endpoint',
        verify_tau=None, scale=...). Returns dict with fed latents, answer, counts, timing."""
        import torch

        sync = (lambda: torch.cuda.synchronize()) if self.device.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            from transformers import DynamicCache

            out = self._fwd(DynamicCache(), ids=ids)
            pkv = out.past_key_values
            e = self._feedback(out)[:, -1:]
            fed, computed = [], [e.float().clone()]
            serial, block_positions, accepted, residuals = 1, 0, 0, []
            n_fed_target = n_latent
            while len(fed) < n_fed_target:
                t = len(fed)  # logical index of the state about to be fed (e == state t)
                if plan is not None and t == plan["t"] and plan.get("k", 0) > 0:
                    k = min(plan["k"], n_fed_target - 1 - t)
                    preds = plan["make"](computed, t, k) if callable(plan.get("make")) else plan["embeds"]
                    preds = [p.to(self.dtype) for p in preds[:k]]
                    if plan.get("mode") == "endpoint":
                        blk = torch.cat([e, preds[-1]], dim=1)
                        out = self._fwd(pkv, embeds=blk)
                        pkv = out.past_key_values
                        fed += [e, preds[-1]]
                        n_fed_target -= (k - 1)  # deleted positions are not replaced
                        e = self._feedback(out)[:, -1:]
                        computed += [None] * (k - 1) + [preds[-1].float(), e.float()]
                        serial += 1
                        block_positions += 2
                        plan = None
                        continue
                    blk = torch.cat([e] + preds, dim=1)
                    base_len = self._cache_len(pkv)
                    out = self._fwd(pkv, embeds=blk)
                    serial += 1
                    block_positions += k + 1
                    fb = self._feedback(out)  # fb[:, j] = F(prefix through block position j)
                    n_acc = k
                    tau = plan.get("verify_tau")
                    for j in range(k):
                        r = (preds[j].float() - fb[:, j:j + 1].float()).norm().item()
                        residuals.append(r / (plan.get("scale", 1.0) + 1e-12))
                        if tau is not None and residuals[-1] > tau:
                            n_acc = j
                            break
                    accepted += n_acc
                    pkv = out.past_key_values
                    if n_acc < k:  # roll back rejected positions; resume from the exact output at the last kept one
                        pkv.crop(base_len + 1 + n_acc)
                    fed += [e] + preds[:n_acc]
                    computed += [p.float() for p in preds[:n_acc]]
                    e = fb[:, n_acc:n_acc + 1]
                    computed.append(e.float())
                    plan = None
                    continue
                out = self._fwd(pkv, embeds=e)
                serial += 1
                pkv = out.past_key_values
                fed.append(e)
                e = self._feedback(out)[:, -1:]
                computed.append(e.float())
            ans = self.answer(pkv, max_new)
        sync()
        return dict(fed=[x.float() for x in fed], computed=computed, answer=ans, serial_forwards=serial,
                    block_positions=block_positions, accepted=accepted, residuals=residuals,
                    time_s=time.perf_counter() - t0, n_fed=len(fed))


def codi_worker(args, out: Path, profile: str) -> None:
    import numpy as np
    import torch

    P = PROFILES[profile]
    S = CODI_SETTINGS
    failed = False
    for task in (args.codi_tasks or S["tasks"]):
        name = f"codi_{task}"
        root = out / profile / name
        root.mkdir(parents=True, exist_ok=True)
        setup_logging(root / "worker.log", tag=f"[{name}/{profile}] ")
        status = jload(root / "status.json", {})
        try:
            m = CODIModel(task, args)
            m.load()
        except Exception as e:  # noqa: BLE001
            LOG.error(f"load failed: {e}\n{traceback.format_exc()}")
            status["load"] = dict(ok=False, error=str(e)[:2000])
            jdump(status, root / "status.json")
            failed = True
            continue
        jdump(dict(env=env_manifest(), model=m.info, settings=S, profile=profile, sizes=P), root / "manifest.json")
        exs_all = load_bench(out, task)
        exs = ordered_sample(exs_all, min(P["codi_n"], len(exs_all)))
        N = S["native_latents"]

        def stage_run(sname, fn):
            t1 = time.time()
            try:
                LOG.info(f"=== stage {sname} ===")
                fn()
                status[sname] = dict(ok=True, minutes=round((time.time() - t1) / 60, 2))
            except Exception as e:  # noqa: BLE001
                LOG.error(f"stage {sname} FAILED: {e}\n{traceback.format_exc()}")
                status[sname] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:2000])
            jdump(status, root / "status.json")

        # ---- E0 + accuracy-vs-latents + E1 trajectories (native and OOD-long rollouts) ----
        def e1():
            stage = Stage(root, "E1_capture", args.force)
            if stage.finished:
                return
            budgets = sorted({0, 1, 2, 3, 4, 5, 6, 8, S["ood_latents"]})
            for nl in budgets:
                for idx, ex in enumerate(exs):
                    key = f"{nl}|{ex['id']}"
                    if key in stage.done_ids:
                        continue
                    ids = m.prompt_ids(ex)
                    r = m.run(ids, nl, max_new=S["max_answer_tokens"])
                    pred = m.norm_answer(r["answer"]["text"])
                    ok = pred == m.norm_answer(ex["answer"])
                    stage.add("acc", dict(model=name, benchmark=task, protocol="native", T=nl, ood=nl > N,
                                          example_id=ex["id"], split=ex["split"], pred=pred, gold=ex["answer"],
                                          correct=ok, text=r["answer"]["text"][:200], time_s=r["time_s"],
                                          prompt_len=len(ids), complexity=json.dumps(ex.get("complexity", {}))))
                    if nl in (N, S["ood_latents"]):
                        H = torch.cat(r["computed"], dim=1)[0]  # [nl+1, 768]: e_0..e_nl (last one not fed)
                        meta = dict(model=name, benchmark=task, example_id=ex["id"], split=ex["split"], seed=0,
                                    decode_token_index=-1, ood=nl > N, correct_ref=ok, answer_ref=pred,
                                    prompt_len=len(ids), n_valid_positions=1, state_scope="latent",
                                    problem_complexity=json.dumps(ex.get("complexity", {})))
                        rows, steps = trajectory_rows(H, S["horizons"], meta)
                        stage.add("anchors", rows)
                        stage.add("steps", steps)
                        if idx < P["n_save_states"]:
                            sd = root / "states"
                            sd.mkdir(exist_ok=True)
                            np.save(sd / f"{task}_T{nl}_{ex['id']}_latent.npy", H.cpu().numpy())
                    stage.example_done(key, flush_every=32)
                LOG.info(f"{name} latents={nl} done")
            stage.finish({})

        def e0():
            stage = Stage(root, "E0_sanity", args.force)
            if stage.finished:
                return
            res = []
            for ex in exs[: max(4, P["n_e0"])]:
                ids = m.prompt_ids(ex)
                a = m.run(ids, N, max_new=S["max_answer_tokens"])
                b = m.run(ids, N, max_new=S["max_answer_tokens"])
                # exact-prefix block (oracle) must reproduce the serial run (block vs serial numerics)
                C = a["computed"]
                o = m.run(ids, N, plan=dict(t=2, k=3, make=lambda comp, t, k: [C[t + j] for j in range(1, k + 1)]),
                          max_new=S["max_answer_tokens"])
                res.append(dict(example_id=ex["id"], repeat_identical=a["answer"]["text"] == b["answer"]["text"],
                                oracle_block_same_answer=a["answer"]["text"] == o["answer"]["text"],
                                oracle_block_max_residual=max(o["residuals"]) if o["residuals"] else None,
                                oracle_block_first_kl=kl_logp(a["answer"]["logits"][0], o["answer"]["logits"][0])))
            summ = dict(n=len(res), repeat_identical_rate=float(np.mean([r["repeat_identical"] for r in res])),
                        oracle_block_same_answer_rate=float(np.mean([r["oracle_block_same_answer"] for r in res])),
                        oracle_block_max_residual=max(r["oracle_block_max_residual"] or 0 for r in res))
            summ["G0_pass"] = bool(summ["repeat_identical_rate"] == 1.0 and summ["oracle_block_same_answer_rate"] >= 0.9)
            stage.add("checks", res)
            stage.finish(summ)
            LOG.info(f"E0: {summ}")

        # ---- E4: predicted-prefix blocks vs serial, deletion and fewer-thought controls ----
        def e4():
            stage = Stage(root, "E4_interventions", args.force)
            if stage.finished:
                return
            sub = exs[: P["n_e4"] * 4]  # cheap model: 4x the depth-model sample size
            for ex in sub:
                if ex["id"] in stage.done_ids:
                    continue
                ids = m.prompt_ids(ex)
                ref = m.run(ids, N, max_new=S["max_answer_tokens"])
                C = ref["computed"]
                Hc = torch.cat(C, dim=1)[0]
                ref_pred = m.norm_answer(ref["answer"]["text"])
                gold = m.norm_answer(ex["answer"])
                rows = []
                ref_d = dict(tokens=ref["answer"]["tokens"], logits=ref["answer"]["logits"])
                for t in (2, 3, 4):
                    feats = _feat_at(Hc, t)
                    for k in (1, 2, 3):
                        if t + k > N - 1:
                            continue
                        hist = [C[i] for i in range(t - 2, t + 1)]
                        p2 = [extrapolate(hist, j, 2) for j in range(1, k + 1)]

                        def rnd(j, t=t, p2=p2):
                            g = torch.Generator(device=C[0].device).manual_seed(1000 * t + j)
                            n = torch.randn(C[0].shape, generator=g, device=C[0].device)
                            return C[t + j] + n / n.norm() * (C[t + j] - p2[j - 1]).norm()

                        conds = {
                            "oracle_block": [C[t + j] for j in range(1, k + 1)],
                            "persistence_block": [extrapolate(hist, j, 0) for j in range(1, k + 1)],
                            "linear_block": [extrapolate(hist, j, 1) for j in range(1, k + 1)],
                            "quadratic_block": p2,
                            "damped50_block": [extrapolate(hist, j, 2, lam=0.5) for j in range(1, k + 1)],
                            "random_matched_block": [rnd(j) for j in range(1, k + 1)],
                            "quadratic_endpoint_deletion": p2,
                        }
                        for cname, embs in conds.items():
                            mode = "endpoint" if "deletion" in cname else "block"
                            r = m.run(ids, N, plan=dict(t=t, k=k, embeds=embs, mode=mode,
                                                        scale=feats.get("causal_scale", 1.0)),
                                      max_new=S["max_answer_tokens"])
                            pred = m.norm_answer(r["answer"]["text"])
                            err = max((embs[j - 1] - C[t + j]).norm().item() for j in range(1, k + 1))
                            row = dict(model=name, benchmark=task, example_id=ex["id"], split=ex["split"], T=N, t=t,
                                       k=k, anchor_cfg="grid", condition=cname, answer_ref=ref_pred,
                                       correct_ref=ref_pred == gold, answer_int=pred, correct_int=pred == gold,
                                       answer_flip=int(pred != ref_pred), state_err=err,
                                       state_err_past=err / (feats.get("causal_scale", float("nan")) + 1e-12),
                                       serial_forwards=r["serial_forwards"],
                                       residual_max=max(r["residuals"]) if r["residuals"] else None,
                                       complexity=json.dumps(ex.get("complexity", {})),
                                       **{f"f_{kk}": v for kk, v in feats.items()})
                            row.update(readout_compare(ref_d, dict(tokens=r["answer"]["tokens"], logits=r["answer"]["logits"])))
                            rows.append(row)
                for k in (1, 2, 3):
                    r = m.run(ids, N - k, max_new=S["max_answer_tokens"])
                    pred = m.norm_answer(r["answer"]["text"])
                    row = dict(model=name, benchmark=task, example_id=ex["id"], split=ex["split"], T=N, t=-1, k=k,
                               anchor_cfg="control", condition="fewer_thoughts", answer_ref=ref_pred,
                               correct_ref=ref_pred == gold, answer_int=pred, correct_int=pred == gold,
                               answer_flip=int(pred != ref_pred), serial_forwards=r["serial_forwards"])
                    row.update(readout_compare(ref_d, dict(tokens=r["answer"]["tokens"], logits=r["answer"]["logits"])))
                    rows.append(row)
                stage.add("interventions", rows)
                stage.example_done(ex["id"], flush_every=16)
            stage.finish({})

        # ---- E5: serial vs speculative block with residual verification (calibrated on calib split) ----
        def e5():
            stage = Stage(root, "E5_acceleration", args.force)
            if stage.finished:
                return
            df = read_table(root / "E1_capture", "anchors")
            df = df[(df["T"] == N) & (df["split"] == "calib") & (~df["uses_h0"])] if not df.empty else df
            taus = []
            if not df.empty:
                v = df[df["k"] == 1][["E1_past", "E2_past"]].min(axis=1).replace([np.inf, -np.inf], np.nan).dropna()
                taus = sorted({round(float(v.quantile(q)), 6) for q in (0.25, 0.5, 0.75, 0.9)}) if len(v) else []
            cfgs = [("serial", N, None)] + [(f"fewer_{N - k}", N - k, None) for k in (1, 2, 3)]
            for order in (1, 2):
                cfgs.append((f"block_p{order}_k2_noverify", N, dict(t=3, k=2, order=order, tau=None)))
                for tau in taus:
                    cfgs.append((f"block_p{order}_k2_tau{tau:.3g}", N, dict(t=3, k=2, order=order, tau=tau)))
            jdump(dict(configs=[c[0] for c in cfgs], taus=taus), stage.dir / "configs.json")
            pool = [e for e in exs if e["split"] == "test"]
            for ex in pool[:2]:
                m.run(m.prompt_ids(ex), N, max_new=4)
            for ex in pool:
                if ex["id"] in stage.done_ids:
                    continue
                ids = m.prompt_ids(ex)
                gold = m.norm_answer(ex["answer"])
                rows, full_pred = [], {}
                for rep in range(P["e5_reps"]):
                    order_idx = list(range(len(cfgs)))
                    random.Random(example_seed(ex["id"]) + rep).shuffle(order_idx)
                    order_idx.remove(0)
                    order_idx.insert(0, 0)
                    for ci in order_idx:
                        cname, nl, spec = cfgs[ci]
                        plan = None
                        if spec is not None:
                            o = spec["order"]

                            def make(comp, t, k, o=o):
                                hist = [comp[i] for i in range(t - 2, t + 1)]
                                return [extrapolate(hist, j, o) for j in range(1, k + 1)]

                            def scale_fn(comp, t):
                                return past_features([comp[i] for i in range(t - 3, t + 1)])["causal_scale"]

                            plan = dict(t=spec["t"], k=spec["k"], make=make, mode="block", verify_tau=spec["tau"])
                            plan["scale_fn"] = scale_fn
                        r = _codi_run_with_scale(m, ids, nl, plan, S["max_answer_tokens"])
                        pred = m.norm_answer(r["answer"]["text"])
                        if cname == "serial":
                            full_pred[rep] = pred
                        rows.append(dict(model=name, benchmark=task, protocol="native", example_id=ex["id"],
                                         split=ex["split"], config=cname, rep=rep, T=N, T_eff=nl, time_s=r["time_s"],
                                         loops=r["serial_forwards"], forwards=r["serial_forwards"],
                                         positions=r["block_positions"], accepted=r["accepted"],
                                         skipped=r["accepted"], pred=pred, correct=pred == gold,
                                         agree_full=int(pred == full_pred.get(rep))))
                stage.add("runs", rows)
                stage.example_done(ex["id"], flush_every=16)
            stage.finish({})

        for sname, fn in (("E0", e0), ("E1", e1), ("E4", e4), ("E5", e5)):
            if args.stages and sname not in args.stages:
                continue
            stage_run(sname, fn)
        if not all(v.get("ok") for v in status.values()):
            failed = True
    if failed:
        sys.exit(3)


def _codi_run_with_scale(m, ids, nl, plan, max_new):
    """Plans that need a causal scale compute it from the computed states at the anchor (inside make)."""
    if plan is None:
        return m.run(ids, nl, max_new=max_new)
    inner_make, scale_fn = plan["make"], plan.pop("scale_fn")

    def make(comp, t, k):
        plan["scale"] = scale_fn(comp, t)
        return inner_make(comp, t, k)

    plan["make"] = make
    return m.run(ids, nl, plan=plan, max_new=max_new)


# ======================================================================================================================
# 10. Analysis: figures F1-F12, E2 selectivity, E3 difficulty/importance, E4 functional tables, E5 frontier, gates
# ======================================================================================================================


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
    return plt


PRED_COLORS = {"E0": "#7f7f7f", "E1": "#1f77b4", "E2": "#d62728", "D12": "#2ca02c"}


def cluster_bootstrap(df, stat_fn, cluster="example_id", n=1000, seed=0):
    """Percentile CI of stat_fn(df) resampling prompts (clusters) with replacement."""
    import numpy as np

    if df.empty:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    est = stat_fn(df)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        import pandas as pd

        sample = pd.concat([groups[keys[i]] for i in pick], ignore_index=True)
        with contextlib.suppress(Exception):
            vals.append(stat_fn(sample))
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return (est, float("nan"), float("nan"))
    return (est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _fast_cluster_bootstrap_mean(values_by_cluster: dict, n=2000, seed=0):
    import numpy as np

    keys = list(values_by_cluster)
    if not keys:
        return (float("nan"),) * 3
    sums = np.array([np.sum(values_by_cluster[k]) for k in keys], dtype=float)
    cnts = np.array([len(values_by_cluster[k]) for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (n, len(keys)))
    boots = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return (float(sums.sum() / max(cnts.sum(), 1)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


class Analyzer:
    def __init__(self, out: Path, profile: str, unit: str):
        self.out, self.profile, self.unit = out, profile, unit
        self.root = out / profile / unit
        self.fig = out / profile / "figures" / unit
        self.tab = out / profile / "tables" / unit
        self.fig.mkdir(parents=True, exist_ok=True)
        self.tab.mkdir(parents=True, exist_ok=True)
        self.summary: dict = dict(unit=unit, figures=[], errors=[])
        self.is_codi = unit.startswith("codi")
        st = DEPTH_SETTINGS.get(unit, {})
        self.primary = st.get("primary") if st else unit.split("_", 1)[1]
        self.T_main = st.get("T_main") if st else CODI_SETTINGS["native_latents"]
        self.primary_scope = "latent" if self.is_codi else "full"

    def save(self, plt, fig, name):
        p = self.fig / f"{name}.png"
        fig.tight_layout()
        fig.savefig(p)
        plt.close(fig)
        self.summary["figures"].append(str(p.relative_to(self.out)))

    def guard(self, name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            self.summary["errors"].append(f"{name}: {type(e).__name__}: {e}")
            LOG.warning(f"analysis {self.unit}/{name} failed: {e}\n{traceback.format_exc(limit=3)}")

    # ------------------------------------------------------------------------------------------------------------
    def load(self):
        import pandas as pd

        r = self.root
        self.acc = pd.concat([read_table(r / "E1_capture", "acc"), read_table(r / "E1_cot", "acc")], ignore_index=True)
        self.anchors = pd.concat([read_table(r / "E1_capture", "anchors"), read_table(r / "E1_cot", "anchors")],
                                 ignore_index=True)
        self.steps = pd.concat([read_table(r / "E1_capture", "steps"), read_table(r / "E1_cot", "steps")],
                               ignore_index=True)
        self.trajdim = read_table(r / "E1_capture", "trajdim")
        self.perturb = read_table(r / "E3_importance", "perturb")
        self.readout = read_table(r / "E3_importance", "readout_curve")
        self.intv = read_table(r / "E4_interventions", "interventions")
        self.e5 = read_table(r / "E5_acceleration", "runs")
        self.e5cot = read_table(r / "E5_acceleration_cot", "runs")
        self.e0 = jload(r / "E0_sanity" / "summary.json", {})
        self.status = jload(r / "status.json", {})
        self.summary.update(status=self.status, e0=self.e0)
        if not self.anchors.empty:
            a = self.anchors
            a["ood"] = a["ood"].astype(bool) if "ood" in a else False
            a["uses_h0"] = a["uses_h0"].astype(bool)
            a["uses_h0_jerk"] = a["uses_h0_jerk"].astype(bool)

    def primary_rows(self, k=None, scope=None, T=None, bench=None, split=None):
        a = self.anchors
        if a.empty:
            return a
        m = (~a["uses_h0"]) & (~a["ood"]) & (a["state_scope"] == (scope or self.primary_scope))
        m &= a["T"] == (T or self.T_main)
        m &= a["benchmark"] == (bench or self.primary)
        if k is not None:
            m &= a["k"] == k
        if split is not None:
            m &= a["split"].isin(split if isinstance(split, (list, tuple)) else [split])
        return a[m]

    # ------------------------------------------------------------------------------------------------------------
    def run(self):
        self.load()
        for name, fn in [("accuracy", self.accuracy), ("F1", self.f1_pca), ("F2", self.f2_geometry),
                         ("F3", self.f3_vs_k), ("F4", self.f4_vs_t), ("F5", self.f5_heat), ("F6", self.f6_scatter),
                         ("F7", self.f7_corr), ("F8", self.f8_conditional), ("F9", self.f9_regime),
                         ("F10", self.f10_ecdf), ("F11", self.f11_bounds), ("F12", self.f12_norm_dim),
                         ("G1", self.g1), ("E2", self.e2), ("E3", self.e3), ("E4", self.e4), ("E5", self.e5_an)]:
            self.guard(name, fn)
        jdump(self.summary, self.tab / "analysis_summary.json")
        return self.summary

    def accuracy(self):
        if self.acc.empty:
            return
        g = self.acc.groupby(["benchmark", "protocol", "T"]).agg(n=("correct", "size"), acc=("correct", "mean"),
                                                                 mean_time_s=("time_s", "mean")).reset_index()
        g.to_csv(self.tab / "accuracy_by_budget.csv", index=False)
        self.summary["accuracy"] = g.to_dict("records")
        flags = []
        for (b, p), gg in g.groupby(["benchmark", "protocol"]):
            nat = gg[gg["T"] == self.T_main]
            if nat.empty:
                continue
            cheaper = gg[gg["T"] < self.T_main]
            ok = cheaper[cheaper["acc"] >= float(nat["acc"].iloc[0]) - 0.02]
            if not ok.empty:
                flags.append(f"{b}/{p}: budget T={int(ok['T'].min())} already reaches native accuracy "
                             f"({float(ok['acc'].iloc[0]):.3f} vs {float(nat['acc'].iloc[0]):.3f}) -> extrapolation "
                             f"must beat this fixed shorter budget (H8)")
            if float(nat["acc"].iloc[0]) < 0.05:
                flags.append(f"{b}/{p}: native accuracy {float(nat['acc'].iloc[0]):.3f} is near floor -> do not infer "
                             f"reasoning difficulty from this cell")
        self.summary["accuracy_flags"] = flags
        plt = _plt()
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for (b, p), gg in g.groupby(["benchmark", "protocol"]):
            ax.plot(gg["T"], gg["acc"], "o-", label=f"{b} ({p})")
        ax.set_xlabel("recurrence budget T (loops / latent thoughts)")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{self.unit}: accuracy vs budget")
        ax.legend(fontsize=7)
        self.save(plt, fig, "E0_accuracy_vs_budget")

    def f1_pca(self):
        import numpy as np

        files = sorted(glob.glob(str(self.root / "states" / f"{self.primary}_T{self.T_main}_*.npy")))[:6]
        if not files:
            return
        Hs = [np.load(f).astype(np.float64) for f in files]
        allH = np.concatenate(Hs)
        mu = allH.mean(0)
        U, Sv, Vt = np.linalg.svd(allH - mu, full_matrices=False)
        ev = (Sv**2) / (Sv**2).sum()
        P2 = Vt[:2]
        plt = _plt()
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for ax, H, f in zip(axes.flat, Hs, files):
            Z = (H - mu) @ P2.T
            ax.plot(Z[:, 0], Z[:, 1], "-", color="#999", lw=0.8)
            ax.scatter(Z[:, 0], Z[:, 1], c=np.arange(len(Z)), cmap="viridis", s=12, zorder=3)
            t = max(3, len(H) // 2)
            for k in range(1, min(5, len(H) - t)):
                v, a = H[t] - H[t - 1], H[t] - 2 * H[t - 1] + H[t - 2]
                p1 = (H[t] + k * v - mu) @ P2.T
                p2 = (H[t] + k * v + k * (k + 1) / 2 * a - mu) @ P2.T
                ax.scatter(*p1, marker="x", color=PRED_COLORS["E1"], s=18)
                ax.scatter(*p2, marker="+", color=PRED_COLORS["E2"], s=24)
            ax.set_title(Path(f).stem.split("_")[2][:24], fontsize=7)
        fig.suptitle(f"F1 {self.unit}: PCA of last-position trajectories (PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%}); "
                     f"x=linear, +=quadratic from t=T/2 (illustrative only)", fontsize=8)
        self.save(plt, fig, "F1_pca_trajectories")

    def f2_geometry(self):
        st = self.steps
        if st.empty:
            return
        plt = _plt()
        cols = ["speed", "accel_norm", "angle", "jerk_norm", "state_norm", "curvature_scaled"]
        for scope in sorted(st["state_scope"].unique()):
            s = st[(st["state_scope"] == scope) & (st["benchmark"] == self.primary)]
            if "ood" in s:
                s = s[~s["ood"].astype(bool)]
            if s.empty:
                continue
            fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
            for ax, c in zip(axes.flat, cols):
                for T, g in s.groupby("T"):
                    q = g.groupby("t")[c].quantile([0.25, 0.5, 0.75]).unstack()
                    if q.empty:
                        continue
                    ax.plot(q.index, q[0.5], label=f"T={T}")
                    ax.fill_between(q.index, q[0.25], q[0.75], alpha=0.2)
                ax.set_title(c)
                ax.set_xlabel("logical step t")
                if c in ("speed", "accel_norm", "jerk_norm", "curvature_scaled"):
                    ax.set_yscale("log")
            axes.flat[0].legend(fontsize=7)
            fig.suptitle(f"F2 {self.unit} [{scope}]: local geometry over time (median, IQR)", fontsize=9)
            self.save(plt, fig, f"F2_geometry_{scope}")

    def f3_vs_k(self):
        a = self.anchors
        if a.empty:
            return
        import numpy as np

        plt = _plt()
        rows = []
        for (scope, T, bench), g0 in a[(~a["uses_h0"])].groupby(["state_scope", "T", "benchmark"]):
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
            for ax, suffix, lab in ((axes[0], "_rms", "RMS error (native units)"), (axes[1], "_past", "error / causal speed scale")):
                for c in ("E0", "E1", "E2", "D12"):
                    col = c + (suffix if c != "D12" else ("_past" if suffix == "_past" else ""))
                    if col not in g0:
                        continue
                    vals = g0[col] / (np.sqrt(g0["hidden_dim"]) if (c == "D12" and suffix == "_rms") else 1)
                    q = vals.groupby(g0["k"]).quantile([0.1, 0.5, 0.9]).unstack()
                    ax.plot(q.index, q[0.5], "o-", color=PRED_COLORS[c], label={"E0": "persistence", "E1": "linear",
                                                                                 "E2": "quadratic", "D12": "D12 (disagreement)"}[c])
                    ax.fill_between(q.index, q[0.1], q[0.9], color=PRED_COLORS[c], alpha=0.12)
                ax.set_yscale("log")
                ax.set_xlabel("horizon k")
                ax.set_ylabel(lab)
            n = g0.groupby("k")["example_id"].nunique()
            axes[0].legend(fontsize=7)
            fig.suptitle(f"F3 {self.unit} {bench} [{scope}] T={T}: errors vs horizon (median, 10-90%); "
                         f"prompts per k: { {int(a): int(b) for a, b in n.items()} }", fontsize=8)
            self.save(plt, fig, f"F3_errors_vs_k_{bench}_{scope}_T{T}")
            for k, gk in g0.groupby("k"):
                for c in ("E0", "E1", "E2"):
                    est, lo, hi = cluster_bootstrap(gk, lambda d, c=c: float(d[c + "_past"].median()), n=300)
                    rows.append(dict(benchmark=bench, scope=scope, T=T, k=k, predictor=c, median_past=est, ci_lo=lo,
                                     ci_hi=hi, median_rms=float(gk[c + "_rms"].median()),
                                     p90_past=float(gk[c + "_past"].quantile(0.9)),
                                     p95_past=float(gk[c + "_past"].quantile(0.95)), n_rows=len(gk),
                                     n_prompts=gk["example_id"].nunique(),
                                     win_rate_vs_E0=float((gk[c] < gk["E0"]).mean()) if c != "E0" else None,
                                     quad_win_vs_lin=float((gk["E2"] < gk["E1"]).mean()) if c == "E2" else None))
        import pandas as pd

        pd.DataFrame(rows).to_csv(self.tab / "F3_error_by_horizon.csv", index=False)

    def f4_vs_t(self):
        a = self.primary_rows()
        if a.empty:
            return
        plt = _plt()
        ks = sorted(a["k"].unique())[:4]
        fig, axes = plt.subplots(1, len(ks), figsize=(3.2 * len(ks), 3), squeeze=False)
        for ax, k in zip(axes[0], ks):
            g = a[a["k"] == k]
            for c in ("E0", "E1", "E2"):
                m = g.groupby("t")[c + "_past"].median()
                ax.plot(m.index, m.values, "o-", ms=3, color=PRED_COLORS[c], label=c)
            m = g.groupby("t")["D12_past"].median()
            ax.plot(m.index, m.values, "--", color=PRED_COLORS["D12"], label="D12")
            ax.set_yscale("log")
            ax.set_title(f"k={k}")
            ax.set_xlabel("anchor t")
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"F4 {self.unit}: normalized error vs logical time (primary cell)", fontsize=9)
        self.save(plt, fig, "F4_error_vs_t")

    def f5_heat(self):
        import numpy as np

        a = self.primary_rows()
        if a.empty:
            return
        plt = _plt()
        piv = a.pivot_table(index="t", columns="k", values="E2_past", aggfunc="median")
        diff = a.assign(d=(a["E2"] - a["E1"]) / (a["E1"] + 1e-12)).pivot_table(index="t", columns="k", values="d", aggfunc="median")
        cnt = a.pivot_table(index="t", columns="k", values="example_id", aggfunc="nunique")
        fig, axes = plt.subplots(1, 2, figsize=(9, max(3, 0.18 * len(piv) + 1.5)))
        im = axes[0].imshow(np.log10(piv.values), aspect="auto", cmap="viridis")
        axes[0].set_title("log10 median E2/S_t")
        fig.colorbar(im, ax=axes[0])
        lim = np.nanmax(np.abs(diff.values)) if np.isfinite(diff.values).any() else 1
        im2 = axes[1].imshow(diff.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        axes[1].set_title("median (E2-E1)/E1  (<0: quadratic better)")
        fig.colorbar(im2, ax=axes[1])
        for ax in axes:
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=6)
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns)
            ax.set_xlabel("k")
            ax.set_ylabel("t")
            ax.grid(False)
        fig.suptitle(f"F5 {self.unit}: t x k heatmaps (n prompts per cell min={int(np.nanmin(cnt.values))})", fontsize=9)
        self.save(plt, fig, "F5_heatmaps")

    def f6_scatter(self):
        import numpy as np

        a = self.primary_rows()
        if a.empty:
            return
        plt = _plt()
        ks = sorted(a["k"].unique())
        k = 2 if 2 in ks else ks[0]
        g = a[a["k"] == k]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        axes[0].hexbin(np.log10(g["E1_past"] + 1e-9), np.log10(g["E2_past"] + 1e-9), gridsize=40, bins="log", cmap="Blues")
        lo, hi = np.log10(g[["E1_past", "E2_past"]].min().min() + 1e-9), np.log10(g[["E1_past", "E2_past"]].max().max() + 1e-9)
        axes[0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
        axes[0].set_xlabel("log10 E1/S")
        axes[0].set_ylabel("log10 E2/S")
        axes[0].set_title(f"k={k}: quadratic wins {float((g['E2'] < g['E1']).mean()):.0%}")
        axes[1].hexbin(np.log10(g["D12_past"] + 1e-9), np.log10(g["E2_past"] + 1e-9), gridsize=40, bins="log", cmap="Reds")
        axes[1].set_xlabel("log10 D12/S")
        axes[1].set_ylabel("log10 E2/S")
        axes[1].set_title("disagreement vs quadratic error")
        axes[2].scatter(np.abs(g["E1"] - g["E2"]), g["D12"], s=3, alpha=0.3)
        m = max(g["D12"].max(), 1e-9)
        axes[2].plot([0, m], [0, m], "k--", lw=0.8)
        axes[2].set_xlabel("|E1-E2|")
        axes[2].set_ylabel("D12")
        axes[2].set_title(f"triangle inequality holds: {float(g['triangle_ok'].astype(bool).mean()):.1%}")
        fig.suptitle(f"F6 {self.unit}: pairwise errors (primary cell)", fontsize=9)
        self.save(plt, fig, "F6_pairwise_scatter")

    def f7_corr(self):
        import numpy as np

        a = self.primary_rows()
        if a.empty:
            return
        plt = _plt()
        feats = [c for c in FEATURE_COLS if c in a] + ["t", "D12_past"]
        orac = [c for c in ORACLE_COLS if c in a]
        for k in sorted(a["k"].unique())[:3]:
            g = a[a["k"] == k].copy()
            g["logE1"], g["logE2"] = np.log(g["E1_past"] + 1e-12), np.log(g["E2_past"] + 1e-12)
            cols = feats + ["OR:" + c for c in orac]
            gg = g[feats + orac + ["logE1", "logE2"]].rename(columns={c: "OR:" + c for c in orac})
            sp = gg.corr(method="spearman").loc[cols, ["logE1", "logE2"]]
            pe = gg.corr(method="pearson").loc[cols, ["logE1", "logE2"]]
            fig, axes = plt.subplots(1, 2, figsize=(7, 0.25 * len(cols) + 1.5))
            for ax, M, nm in ((axes[0], sp, "Spearman"), (axes[1], pe, "Pearson")):
                im = ax.imshow(M.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
                ax.set_yticks(range(len(cols)))
                ax.set_yticklabels(cols, fontsize=6)
                ax.set_xticks([0, 1])
                ax.set_xticklabels(["log E1/S", "log E2/S"])
                ax.set_title(nm)
                ax.grid(False)
                for i in range(len(cols)):
                    for j in range(2):
                        v = M.values[i, j]
                        if np.isfinite(v):
                            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5)
            fig.colorbar(im, ax=axes)
            fig.suptitle(f"F7 {self.unit} k={k}: correlations (OR: = oracle/future, never a policy input)", fontsize=8)
            self.save(plt, fig, f"F7_correlations_k{k}")
            sp.to_csv(self.tab / f"F7_spearman_k{k}.csv")

    def f8_conditional(self):
        import numpy as np
        import pandas as pd

        a = self.primary_rows()
        if a.empty:
            return
        plt = _plt()
        ks = sorted(a["k"].unique())
        k = 2 if 2 in ks else ks[0]
        g = a[a["k"] == k].copy()
        feats = [("rel_accel", "relative acceleration"), ("curvature_scaled", "normal accel / speed"),
                 ("angle", "turning angle"), ("rel_jerk", "relative jerk")]
        fig, axes = plt.subplots(1, len(feats), figsize=(3.2 * len(feats), 3.2))
        rows = []
        for ax, (c, lab) in zip(axes, feats):
            gg = g.dropna(subset=[c])
            if gg[c].nunique() < 5:
                continue
            gg = gg.assign(q=pd.qcut(gg[c].rank(method="first"), 5, labels=False))
            data = [np.log10(gg[gg["q"] == i][["E1_past", "E2_past"]].min(axis=1) + 1e-12) for i in range(5)]
            ax.boxplot(data, showfliers=False)
            ax.set_xlabel(f"{lab} quintile")
            ax.set_ylabel("log10 min(E1,E2)/S")
            for i in range(5):
                sub = gg[gg["q"] == i]
                rows.append(dict(feature=c, quintile=i, k=k, n=len(sub), prompts=sub["example_id"].nunique(),
                                 median_E1_past=float(sub["E1_past"].median()), median_E2_past=float(sub["E2_past"].median()),
                                 quad_win=float((sub["E2"] < sub["E1"]).mean())))
        fig.suptitle(f"F8 {self.unit} k={k}: error by past-geometry quintile (H2/H3)", fontsize=9)
        self.save(plt, fig, "F8_conditional_error")
        pd.DataFrame(rows).to_csv(self.tab / "F8_conditional.csv", index=False)

    def f9_regime(self):
        import numpy as np
        import pandas as pd

        a = self.primary_rows()
        a = a[~a["uses_h0_jerk"]] if not a.empty else a
        if a.empty or a["rel_jerk"].nunique() < 4:
            return
        plt = _plt()
        ks = sorted(a["k"].unique())
        k = 2 if 2 in ks else ks[0]
        g = a[a["k"] == k].copy()
        g["ab"] = pd.qcut(g["rel_accel"].rank(method="first"), 3, labels=["low", "mid", "high"])
        g["jb"] = pd.qcut(g["rel_jerk"].rank(method="first"), 3, labels=["low", "mid", "high"])
        win = g.groupby(["ab", "jb"], observed=False).apply(lambda d: (d["E2"] < d["E1"]).mean()).unstack()
        risk = g.groupby(["ab", "jb"], observed=False)["E2_past"].median().unstack()
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        for ax, M, nm, cm in ((axes[0], win, "quadratic win rate", "RdBu"), (axes[1], np.log10(risk), "log10 median E2/S", "viridis")):
            im = ax.imshow(M.values.astype(float), cmap=cm, aspect="auto")
            ax.set_xticks(range(3))
            ax.set_xticklabels(M.columns)
            ax.set_yticks(range(3))
            ax.set_yticklabels(M.index)
            ax.set_xlabel("jerk tercile")
            ax.set_ylabel("acceleration tercile")
            ax.set_title(nm)
            ax.grid(False)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{float(M.values[i, j]):.2f}", ha="center", va="center", fontsize=7, color="w")
            fig.colorbar(im, ax=ax)
        fig.suptitle(f"F9 {self.unit} k={k}: regime map", fontsize=9)
        self.save(plt, fig, "F9_regime_map")

    def f10_ecdf(self):
        import numpy as np

        a = self.anchors
        if a.empty:
            return
        a = a[(~a["uses_h0"]) & (~a["ood"].astype(bool)) & (a["k"] == (2 if (a["k"] == 2).any() else 1))]
        plt = _plt()
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for (scope, bench, T), g in a.groupby(["state_scope", "benchmark", "T"]):
            per = g.groupby("example_id")[["E0_past", "E1_past", "E2_past"]].median()
            for c, ls in (("E0_past", ":"), ("E2_past", "-")):
                x = np.sort(per[c].values)
                axes[0 if c == "E2_past" else 1].plot(x, np.arange(1, len(x) + 1) / len(x), ls, label=f"{bench}/{scope}/T{T}")
        for ax, nm in zip(axes, ("quadratic", "persistence")):
            ax.set_xscale("log")
            ax.set_xlabel("per-prompt median error / S_t")
            ax.set_ylabel("ECDF")
            ax.set_title(nm)
        axes[0].legend(fontsize=6)
        fig.suptitle(f"F10 {self.unit}: per-example error distributions (tails)", fontsize=9)
        self.save(plt, fig, "F10_ecdf")

    def f11_bounds(self):

        a = self.primary_rows()
        if a.empty:
            return
        plt = _plt()
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
        for ax, (e, b, nm) in zip(axes, (("E1", "bound1", "Prop.1 linear: M C(k+1,2)"), ("E2", "bound2", "Prop.1 quadratic: B C(k+2,3)"))):
            g = a.dropna(subset=[b])
            g = g[g[b] > 0]
            if g.empty:
                continue
            ax.scatter(g[b], g[e], s=3, alpha=0.3, c=g["k"], cmap="plasma")
            m = max(g[b].max(), g[e].max())
            ax.plot([1e-9, m], [1e-9, m], "k--", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("oracle bound")
            ax.set_ylabel(f"realized {e}")
            ax.set_title(f"{nm}; violations {float((g[e] > g[b] * (1 + 1e-6) + 1e-9).mean()):.2%}", fontsize=8)
        fig.suptitle(f"F11 {self.unit}: error vs exact future-envelope bounds (oracle only)", fontsize=9)
        self.save(plt, fig, "F11_bounds")

    def f12_norm_dim(self):
        st, td = self.steps, self.trajdim
        if st.empty:
            return
        plt = _plt()
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        for (scope, T), g in st[st["benchmark"] == self.primary].groupby(["state_scope", "T"]):
            m = g.groupby("t")["state_norm"].median()
            axes[0].plot(m.index, m.values, label=f"{scope} T={T}")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("t")
        axes[0].set_ylabel("state norm (median)")
        axes[0].legend(fontsize=6)
        if not td.empty:
            for T, g in td.groupby("T"):
                axes[1].hist(g["participation_ratio_last"], bins=30, alpha=0.5, label=f"T={T}")
            axes[1].set_xlabel("trajectory participation ratio (last position)")
            axes[1].legend(fontsize=7)
        fig.suptitle(f"F12 {self.unit}: norm drift and effective dimensionality", fontsize=9)
        self.save(plt, fig, "F12_norm_dimensionality")

    # ------------------------------------------------------------------------------------------------------------
    def g1(self):
        """G1: held-out (test split) improvement over persistence at k>=2 (k=1 for short-horizon models),
        excluding near-stationary anchors (speed below the calibration 5th percentile)."""
        import numpy as np

        a_all = self.primary_rows()
        if a_all.empty:
            return
        calib = a_all[a_all["split"] == "calib"]
        floor = float(calib["speed"].quantile(0.05)) if len(calib) else 0.0
        best = "E2" if (len(calib) and calib["E2_past"].median() < calib["E1_past"].median()) else "E1"
        res = {}
        ks = [k for k in sorted(a_all["k"].unique()) if k >= 2] or [1]
        for k in ks[:3]:
            g = a_all[(a_all["split"] == "test") & (a_all["k"] == k) & (a_all["speed"] > floor)]
            if g.empty:
                continue
            per = g.groupby("example_id").agg(b=(best, "median"), p=("E0", "median"))
            ratio = {i: [1 - r.b / r.p] for i, r in per.iterrows() if r.p > 0}
            est, lo, hi = _fast_cluster_bootstrap_mean(ratio)
            res[int(k)] = dict(predictor=best, mean_per_prompt_reduction=est, ci=[lo, hi],
                               median_reduction=float(np.median([v[0] for v in ratio.values()])) if ratio else None,
                               n_prompts=len(ratio), stationary_floor=floor,
                               p90_ratio=float(np.percentile([1 - v[0] for v in ratio.values()], 90)) if ratio else None)
        pass_k = [k for k, v in res.items() if (k >= 2 or self.T_main <= 6) and v["mean_per_prompt_reduction"] >= 0.15
                  and v["ci"][0] > 0]
        self.summary["G1"] = dict(by_k=res, pass_=bool(pass_k), passing_k=pass_k,
                                  note="short-horizon model: k=1 only, not evidence for multi-step jumps"
                                  if max(ks) < 2 else "")

    def e2(self):
        """Selectivity: does past-only geometry predict unsafe jumps beyond depth and speed (held-out)?"""
        import numpy as np
        import pandas as pd

        a = self.primary_rows()
        if a.empty or a["split"].nunique() < 2:
            return
        use_jerk = DEPTH_SETTINGS.get(self.unit, {}).get("jerk_policy", False) and not self.is_codi
        if use_jerk:
            a = a[~a["uses_h0_jerk"]]
        calib, test = a[a["split"].isin(["calib", "dev"])], a[a["split"] == "test"]
        if calib.empty or test.empty:
            return
        tau = float(calib["E2_past"].median())
        res = dict(tau_E2_past=tau)
        feats_depth = ["t", "k"]
        feats_ds = feats_depth + ["log_speed", "log_scale", "speed_trend"]
        feats_geo = feats_ds + ["log_rel_accel", "angle", "log_curv", "norm_drift"] + (["log_rel_jerk"] if use_jerk else [])

        def prep(d):
            d = d.copy()
            d["log_speed"] = np.log(d["speed"] + 1e-12)
            d["log_scale"] = np.log(d["causal_scale"] + 1e-12)
            d["log_rel_accel"] = np.log(d["rel_accel"] + 1e-12)
            d["log_curv"] = np.log(d["curvature_scaled"] + 1e-12)
            d["log_rel_jerk"] = np.log(d["rel_jerk"].fillna(d["rel_jerk"].median()) + 1e-12)
            d["angle"] = d["angle"].fillna(0)
            d["y"] = (d["E2_past"] > tau).astype(int)
            return d.replace([np.inf, -np.inf], np.nan).fillna(0)

        C, Te = prep(calib), prep(test)
        res["base_rate_test"] = float(Te["y"].mean())
        scores = {}
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import average_precision_score, roc_auc_score
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            for nm, fs in (("depth", feats_depth), ("depth+speed", feats_ds), ("geometry", feats_geo)):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                clf.fit(C[fs], C["y"])
                scores[nm] = clf.predict_proba(Te[fs])[:, 1]
        except Exception as e:  # noqa: BLE001
            res["sklearn_error"] = str(e)
            return
        # training-free calibrated tables (the deployable heuristic), fitted on calib only
        for kind in ("geometry", "depth", "speed", "disagreement"):
            tbl = PolicyTable.fit(calib, kind, min_prompts=max(2, min(30, calib["example_id"].nunique() // 4)),
                                  use_jerk=use_jerk)
            scores[f"table:{kind}"] = np.array([tbl.q(r, int(r["k"]), 2) or np.inf for r in test.to_dict("records")])
        y = Te["y"].values
        res["auroc"], res["auprc"] = {}, {}
        for nm, sc in scores.items():
            sc = np.nan_to_num(sc, nan=1e9, posinf=1e9)
            if len(np.unique(y)) > 1:
                res["auroc"][nm] = float(roc_auc_score(y, sc))
                res["auprc"][nm] = float(average_precision_score(y, sc))
        # risk-coverage: accept lowest-risk anchors first
        rc = {}
        for nm, sc in scores.items():
            order = np.argsort(np.nan_to_num(sc, nan=1e9, posinf=1e9), kind="stable")
            ys, ks = y[order], Te["k"].values[order]
            cov = np.arange(1, len(ys) + 1) / len(ys)
            risk = np.cumsum(ys) / np.arange(1, len(ys) + 1)
            rc[nm] = (cov, risk, np.cumsum(ks))
        plt = _plt()
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for nm, (cov, risk, acc_steps) in rc.items():
            ls = "--" if nm.startswith("table") else "-"
            axes[0].plot(cov, risk, ls, label=nm)
            axes[1].plot(acc_steps / max(1, len(cov)), risk, ls, label=nm)
        axes[0].axhline(res["base_rate_test"], color="k", lw=0.6)
        axes[0].set_xlabel("coverage (fraction of anchors accepted)")
        axes[0].set_ylabel("unsafe rate among accepted")
        axes[1].set_xlabel("accepted latent steps per anchor")
        axes[0].legend(fontsize=6)
        fig.suptitle(f"E2 {self.unit}: held-out risk-coverage (unsafe: E2/S > calib median {tau:.3g})", fontsize=9)
        self.save(plt, fig, "E2_risk_coverage")

        # matched-coverage relative risk reduction geometry vs depth+speed, prompt-cluster bootstrap
        def risk_at(df_, sc_, c):
            o = np.argsort(sc_, kind="stable")
            n = max(1, int(round(c * len(o))))
            return df_["y"].values[o[:n]].mean()

        Te2 = Te.assign(s_geo=scores["geometry"], s_ds=scores["depth+speed"], s_d=scores["depth"])
        out = {}
        for c in (0.25, 0.5):
            def stat(d, c=c):
                rd = risk_at(d, d["s_ds"].values, c)
                return float(1 - risk_at(d, d["s_geo"].values, c) / rd) if rd > 0 else float("nan")

            out[str(c)] = cluster_bootstrap(Te2, stat, n=500)
        res["relative_risk_reduction_geo_vs_depth_speed"] = out

        def dauc(d):
            from sklearn.metrics import roc_auc_score

            return float(roc_auc_score(d["y"], d["s_geo"]) - roc_auc_score(d["y"], d["s_ds"])) if d["y"].nunique() > 1 else float("nan")

        res["delta_auroc_geo_minus_depth_speed"] = cluster_bootstrap(Te2, dauc, n=500)
        rr = out["0.5"]
        res["G2_pass"] = bool(rr[0] >= 0.10 and rr[1] > 0)
        # contiguous oracle safe horizon by acceleration decile
        tests = test.copy()
        tests["safe"] = tests["E2_past"] <= tau
        sh = []
        for (ex, sc, t), g in tests.groupby(["example_id", "state_scope", "t"]):
            g = g.sort_values("k")
            K = 0
            for k, ok in zip(g["k"], g["safe"]):
                if k != K + 1 or not ok:
                    break
                K = k
            sh.append(dict(example_id=ex, t=t, K=K, rel_accel=g["rel_accel"].iloc[0]))
        sh = pd.DataFrame(sh)
        if len(sh) > 20:
            sh["dec"] = pd.qcut(sh["rel_accel"].rank(method="first"), 10, labels=False)
            fig, ax = plt.subplots(figsize=(5, 3))
            m = sh.groupby("dec")["K"].mean()
            ax.bar(m.index, m.values)
            ax.set_xlabel("relative acceleration decile (past-only)")
            ax.set_ylabel("mean contiguous safe horizon")
            ax.set_title(f"E2 {self.unit}: oracle safe horizon vs curvature", fontsize=9)
            self.save(plt, fig, "E2_safe_horizon_by_accel")
            res["safe_horizon_mean"] = float(sh["K"].mean())
        self.summary["E2"] = res
        jdump(res, self.tab / "E2_selectivity.json")

    def e3(self):
        import numpy as np
        import pandas as pd

        res = {}
        plt = _plt()
        a = self.anchors
        if not a.empty:
            a = a[(~a["uses_h0"]) & (~a["ood"].astype(bool)) & (a["T"] == self.T_main) &
                  (a["state_scope"] == self.primary_scope) & (a["k"] == a["k"].min())]
            key = {"gsm8k": "n_ops", "svamp": "n_ops", "synth_arith": "n_ops", "prosqa": "n_steps", "prontoqa": "n_steps"}
            fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
            for bench, g in a.groupby("benchmark"):
                ck = key.get(bench)
                if ck is None:
                    continue
                per = g.groupby("example_id").agg(rel_accel=("rel_accel", "median"), curv=("curvature_scaled", "median"),
                                                  E2=("E2_past", "median"), plen=("prompt_len", "first"),
                                                  cx=("problem_complexity", "first"), ok=("correct_ref", "first"))
                per["c"] = per["cx"].map(lambda s: (json.loads(s) if isinstance(s, str) else {}).get(ck))
                per = per.dropna(subset=["c"])
                if per["c"].nunique() < 2:
                    continue
                r = {}
                for i, (col, lab) in enumerate((("rel_accel", "median rel. accel"), ("curv", "median normal accel/speed"),
                                                ("E2", "median E2/S"))):
                    m = per.groupby("c")[col].median()
                    axes[i].plot(m.index, m.values, "o-", label=bench)
                    axes[i].set_xlabel(f"complexity ({ck})")
                    axes[i].set_ylabel(lab)
                    rho = per[["c", col]].corr(method="spearman").iloc[0, 1]
                    # partial Spearman controlling prompt length (rank residuals)
                    rk = per[["c", col, "plen"]].rank()
                    res_c = rk["c"] - np.polyval(np.polyfit(rk["plen"], rk["c"], 1), rk["plen"])
                    res_v = rk[col] - np.polyval(np.polyfit(rk["plen"], rk[col], 1), rk["plen"])
                    r[col] = dict(spearman=float(rho), partial_spearman_given_len=float(np.corrcoef(res_c, res_v)[0, 1]),
                                  n=len(per),
                                  spearman_correct_only=float(per[per["ok"].astype(bool)][["c", col]].corr(method="spearman").iloc[0, 1])
                                  if per["ok"].astype(bool).sum() > 5 else None)
                res[bench] = r
            axes[0].legend(fontsize=7)
            fig.suptitle(f"E3 {self.unit}: problem complexity vs trajectory geometry (H5/H6, exploratory)", fontsize=9)
            self.save(plt, fig, "E3_complexity_vs_geometry")
        if not self.acc.empty:
            acc = self.acc[(self.acc["T"] == self.T_main)]
            key = {"gsm8k": "n_ops", "svamp": "n_ops", "synth_arith": "n_ops", "prosqa": "n_steps", "prontoqa": "n_steps"}
            rows = []
            for (bench, proto), g in acc.groupby(["benchmark", "protocol"]):
                ck = key.get(bench)
                g = g.assign(c=g["complexity"].map(lambda s: (json.loads(s) if isinstance(s, str) and s else {}).get(ck)))
                for c, gg in g.dropna(subset=["c"]).groupby("c"):
                    rows.append(dict(benchmark=bench, protocol=proto, complexity=c, n=len(gg), acc=float(gg["correct"].mean())))
            pd.DataFrame(rows).to_csv(self.tab / "E3_accuracy_by_complexity.csv", index=False)
        if not self.perturb.empty:
            p = self.perturb[self.perturb["kind"] == "noise_rms5pct"].copy()
            if "f_rel_accel" in p and not p.empty:
                per = p.groupby(["example_id", "t"]).agg(kl=("kl", "mean"), ra=("f_rel_accel", "first"),
                                                         sp=("f_speed", "first")).reset_index()
                rhos = {}
                fig, ax = plt.subplots(figsize=(5, 3.2))
                for t, g in per.groupby("t"):
                    g = g.dropna()
                    if len(g) > 5:
                        rhos[int(t)] = float(g[["ra", "kl"]].corr(method="spearman").iloc[0, 1])
                        ax.scatter(g["ra"], g["kl"] + 1e-8, s=5, alpha=0.5, label=f"t={t}")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("relative acceleration at t (past-only)")
                ax.set_ylabel("KL(ref || perturbed), 5% RMS noise")
                ax.legend(fontsize=6)
                ax.set_title(f"E3 {self.unit}: perturbation sensitivity vs curvature (within-depth)", fontsize=8)
                self.save(plt, fig, "E3_sensitivity_vs_curvature")
                res["perturb_spearman_by_t"] = rhos
            tab = self.perturb.groupby(["kind", "t"]).agg(n=("kl", "size"), kl_mean=("kl", "mean"),
                                                          flip=("flip", "mean")).reset_index()
            tab.to_csv(self.tab / "E3_perturbation.csv", index=False)
        if not self.readout.empty:
            fig, ax = plt.subplots(figsize=(5, 3))
            for b, g in self.readout.groupby("benchmark"):
                m = g.groupby("t")["kl_to_final"].median()
                ax.plot(m.index, m.values + 1e-8, "o-", ms=3, label=b)
            ax.set_yscale("log")
            ax.set_xlabel("t")
            ax.set_ylabel("KL(final || readout at t)")
            ax.legend(fontsize=7)
            ax.set_title(f"E3 {self.unit}: readout convergence (early-exit baseline signal)", fontsize=8)
            self.save(plt, fig, "E3_readout_convergence")
        self.summary["E3"] = res
        jdump(res, self.tab / "E3_difficulty.json")

    def e4(self):
        import numpy as np

        d = self.intv
        if d.empty:
            return
        d = d.copy()
        d["acc_delta"] = d["correct_int"].astype(float) - d["correct_ref"].astype(float)
        tab = d.groupby(["condition", "k"]).agg(n=("answer_flip", "size"), prompts=("example_id", "nunique"),
                                                 flip_rate=("answer_flip", "mean"), acc_int=("correct_int", "mean"),
                                                 acc_ref=("correct_ref", "mean"), acc_delta=("acc_delta", "mean"),
                                                 kl_first_median=("kl_first", "median"),
                                                 kl_matched_median=("kl_mean_matched", "median"),
                                                 top1_flip_first=("top1_flip_first", "mean")).reset_index()
        if "state_err_rel" in d:
            tab = tab.merge(d.groupby(["condition", "k"])["state_err_rel"].median().rename("state_err_rel_median").reset_index(),
                            on=["condition", "k"], how="left")
        tab.to_csv(self.tab / "E4_interventions_summary.csv", index=False)
        plt = _plt()
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        for cond, g in tab.groupby("condition"):
            axes[0].plot(g["k"], g["flip_rate"], "o-", ms=3, label=cond)
            axes[1].plot(g["k"], g["kl_first_median"] + 1e-8, "o-", ms=3, label=cond)
        axes[0].set_xlabel("k")
        axes[0].set_ylabel("answer flip rate vs reference")
        axes[1].set_xlabel("k")
        axes[1].set_ylabel("median KL first answer position")
        axes[1].set_yscale("log")
        axes[0].legend(fontsize=6)
        if "state_err_past" in d:
            g = d.dropna(subset=["state_err_past"])
            g = g[g["condition"].isin(["linear", "quadratic", "persistence", "random_matched_rms", "linear_block",
                                       "quadratic_block", "persistence_block", "random_matched_block"])]
            for cond, gg in g.groupby("condition"):
                axes[2].scatter(gg["state_err_past"] + 1e-9, gg["kl_mean_matched"] + 1e-9, s=4, alpha=0.4, label=cond)
            axes[2].set_xscale("log")
            axes[2].set_yscale("log")
            axes[2].set_xlabel("injected-state error / S_t")
            axes[2].set_ylabel("KL (matched prefix, mean)")
            axes[2].legend(fontsize=6)
        fig.suptitle(f"E4 {self.unit}: single-jump causal substitution (H7)", fontsize=9)
        self.save(plt, fig, "E4_functional")
        # G3
        kk = 2 if (d["k"] == 2).any() else 1
        res = {}
        for cond in ("oracle", "oracle_block", "linear", "quadratic", "linear_block", "quadratic_block",
                     "shorter_budget", "fewer_thoughts", "persistence", "persistence_block"):
            g = d[(d["condition"] == cond) & (d["k"] == kk)]
            if g.empty:
                continue
            byc = {e: list(gg["acc_delta"].values) for e, gg in g.groupby("example_id")}
            res[cond] = dict(flip_rate=float(g["answer_flip"].mean()), acc_delta=_fast_cluster_bootstrap_mean(byc),
                             n=len(g))
        oracle = res.get("oracle", res.get("oracle_block"))
        best = min((v["flip_rate"], c) for c, v in res.items() if c.startswith(("linear", "quadratic"))) if any(
            c.startswith(("linear", "quadratic")) for c in res) else None
        g3 = bool(oracle and oracle["flip_rate"] <= 0.02 and best and best[0] <= 0.10 and
                  res[best[1]]["acc_delta"][1] >= -0.02)
        # functional risk: does geometric error / geometry predict flips beyond margin? (single-feature AUROC)
        aucs = {}
        try:
            from sklearn.metrics import roc_auc_score

            g = d[d["condition"].isin(["linear", "quadratic", "linear_block", "quadratic_block"])]
            for c in ("state_err_past", "ref_margin_first", "f_rel_accel", "f_speed", "t"):
                if c in g and g["answer_flip"].nunique() > 1:
                    x = g[[c, "answer_flip"]].replace([np.inf, -np.inf], np.nan).dropna()
                    if x["answer_flip"].nunique() > 1:
                        sc = -x[c] if c == "ref_margin_first" else x[c]
                        aucs[c] = float(roc_auc_score(x["answer_flip"], sc))
        except Exception:  # noqa: BLE001
            pass
        self.summary["G3"] = dict(k=kk, by_condition=res, pass_=g3, flip_auroc_single_feature=aucs,
                                  rule="oracle flip<=2%, best linear/quadratic flip<=10%, acc-delta CI lower >= -2pp")

    def e5_an(self):
        for df, tag in ((self.e5, "E5"), (self.e5cot, "E5_cot")):
            if df.empty:
                continue
            self._e5_one(df, tag)

    def _e5_one(self, df, tag):
        import pandas as pd

        full = df[df["config"].isin(["full", "serial"])]
        base_name = full["config"].iloc[0] if not full.empty else None
        if base_name is None:
            return
        per = df.groupby(["example_id", "config"]).agg(time=("time_s", "median"), loops=("loops", "mean"),
                                                       correct=("correct", "first"), agree=("agree_full", "mean")).reset_index()
        b = per[per["config"] == base_name].set_index("example_id")
        rows = []
        for cfg, g in per.groupby("config"):
            g = g.merge(b[["time", "loops", "correct"]].add_suffix("_full"), left_on="example_id", right_index=True,
                        how="inner").set_index("example_id")
            byc = {e: [float(r.correct) - float(r.correct_full)] for e, r in g.iterrows()}
            dacc = _fast_cluster_bootstrap_mean(byc)
            rows.append(dict(config=cfg, n=len(g), acc=float(g["correct"].mean()), acc_delta=dacc[0], acc_delta_lo=dacc[1],
                             acc_delta_hi=dacc[2], agree_full=float(g["agree"].mean()),
                             rel_loops=float(g["loops"].sum() / max(g["loops_full"].sum(), 1e-9)),
                             speedup_time=float(g["time_full"].sum() / max(g["time"].sum(), 1e-9)),
                             mean_time_s=float(g["time"].mean())))
        tab = pd.DataFrame(rows).sort_values("rel_loops")
        tab.to_csv(self.tab / f"{tag}_frontier.csv", index=False)
        plt = _plt()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        fam = lambda c: re.split(r"_tau|_\d|_p\d", c)[0]  # noqa: E731
        for ax, xcol, xl in ((axes[0], "rel_loops", "executed loops / full"), (axes[1], "speedup_time", "wall-clock speedup vs full")):
            for _, r in tab.iterrows():
                ax.errorbar(r[xcol], r["acc"], yerr=[[r["acc_delta"] - r["acc_delta_lo"]], [r["acc_delta_hi"] - r["acc_delta"]]],
                            fmt="o", ms=4, capsize=2, label=fam(r["config"]))
                ax.annotate(r["config"], (r[xcol], r["acc"]), fontsize=5, alpha=0.7)
            ax.set_xlabel(xl)
            ax.set_ylabel("accuracy (CI of paired delta)")
        h, lab = axes[0].get_legend_handles_labels()
        uniq = dict(zip(lab, h))
        axes[0].legend(uniq.values(), uniq.keys(), fontsize=6)
        fig.suptitle(f"{tag} {self.unit}: quality vs compute / latency (test split, past-only policies)", fontsize=9)
        self.save(plt, fig, f"{tag}_pareto")
        # G4: policy with >=1.2x wall-clock speedup, noninferior (CI lower >= -2pp), beating cheaper-or-equal baselines
        pol = tab[tab["config"].str.contains("geometry|block_p")]
        basel = tab[tab["config"].str.contains("fixed_depth|early_exit|fewer_|depth_tau|speed_tau|random")]
        winners = []
        for _, r in pol.iterrows():
            if r["speedup_time"] >= 1.2 and r["acc_delta_lo"] >= -0.02:
                comp = basel[basel["rel_loops"] <= r["rel_loops"] * 1.05]
                if comp.empty or (comp["acc"] < r["acc"]).all():
                    winners.append(r["config"])
        self.summary[tag] = dict(table=tab.to_dict("records"), G4_pass=bool(winners), winners=winners,
                                 rule="speedup>=1.2x, acc-delta CI lower>=-2pp, higher acc than every baseline with <= loops")


# ======================================================================================================================
# 11. Report
# ======================================================================================================================


def write_report(out: Path, profile: str, summaries: dict, orch: dict) -> Path:
    L = []
    L.append(f"# Curvature-aware latent acceleration -- results report ({profile})\n")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by run_experiments.py v{VERSION}. "
             "All numbers below are computed from this run's data; nothing is assumed. "
             "Gates follow `preliminary-hypotheses-and-experiments.md` Sec. 10 (engineering targets, not guarantees).\n")
    env = orch.get("env", {})
    L.append(f"**Environment:** GPU {env.get('gpu', 'none')}, torch {env.get('torch')}, CUDA {env.get('cuda')}. "
             f"Unit tests (geometry algebra): {'PASS' if orch.get('unit_tests', {}).get('all_passed') else 'FAIL/not run'}.\n")
    L.append("## Gate overview\n")
    L.append("| unit | G0 replay/instrumentation | G1 prediction | G2 selectivity | G3 function | G4 acceleration | failed stages |")
    L.append("|---|---|---|---|---|---|---|")

    def yn(x):
        return "n/a" if x is None else ("PASS" if x else "fail")

    for unit, s in summaries.items():
        e0 = s.get("e0", {})
        failed = [k for k, v in (s.get("status") or {}).items() if not v.get("ok")]
        g4 = s.get("E5", {}).get("G4_pass") if "E5" in s else None
        L.append(f"| {unit} | {yn(e0.get('G0_pass'))} | {yn(s.get('G1', {}).get('pass_') if 'G1' in s else None)} | "
                 f"{yn(s.get('E2', {}).get('G2_pass') if 'E2' in s else None)} | "
                 f"{yn(s.get('G3', {}).get('pass_') if 'G3' in s else None)} | {yn(g4)} | {', '.join(failed) or '-'} |")
    L.append("")
    for unit, s in summaries.items():
        L.append(f"## {unit}\n")
        if s.get("e0"):
            L.append(f"**E0 sanity:** `{json.dumps({k: v for k, v in s['e0'].items() if k != 'uninstr_errors'}, default=str)}`\n")
        if s.get("accuracy"):
            L.append("**Accuracy by budget** (direct/native protocols; CoT where run):\n")
            L.append("| benchmark | protocol | T | n | acc |")
            L.append("|---|---|---|---|---|")
            for r in s["accuracy"]:
                L.append(f"| {r['benchmark']} | {r['protocol']} | {r['T']} | {r['n']} | {r['acc']:.3f} |")
            L.append("")
        for fl in s.get("accuracy_flags", []):
            L.append(f"> **Flag:** {fl}\n")
        if "G1" in s:
            L.append(f"**G1 (held-out improvement over persistence):** `{json.dumps(s['G1'], default=str)}`\n")
        if "E2" in s:
            e2 = s["E2"]
            L.append(f"**E2 selectivity:** base rate {e2.get('base_rate_test')}, AUROC {json.dumps(e2.get('auroc'), default=str)}; "
                     f"relative risk reduction geometry vs depth+speed (est, CI) {json.dumps(e2.get('relative_risk_reduction_geo_vs_depth_speed'), default=str)}; "
                     f"dAUROC {e2.get('delta_auroc_geo_minus_depth_speed')}\n")
        if "E3" in s:
            L.append(f"**E3 (exploratory) complexity/importance:** `{json.dumps(s['E3'], default=str)[:1500]}`\n")
        if "G3" in s:
            L.append(f"**G3 single-jump function (k={s['G3']['k']}):** `{json.dumps(s['G3']['by_condition'], default=str)}`; "
                     f"flip-AUROC by single feature: `{json.dumps(s['G3'].get('flip_auroc_single_feature'), default=str)}`\n")
        for tag in ("E5", "E5_cot"):
            if tag in s:
                L.append(f"**{tag} frontier** (G4 winners: {s[tag]['winners'] or 'none'}):\n")
                L.append("| config | n | acc | dAcc [CI] | agree w/ full | loops/full | speedup |")
                L.append("|---|---|---|---|---|---|---|")
                for r in s[tag]["table"]:
                    L.append(f"| {r['config']} | {r['n']} | {r['acc']:.3f} | {r['acc_delta']:+.3f} [{r['acc_delta_lo']:+.3f},"
                             f"{r['acc_delta_hi']:+.3f}] | {r['agree_full']:.2f} | {r['rel_loops']:.2f} | {r['speedup_time']:.2f}x |")
                L.append("")
        if s.get("figures"):
            L.append("Figures: " + ", ".join(f"`{f}`" for f in s["figures"]) + "\n")
        if s.get("errors"):
            L.append("Analysis warnings: " + "; ".join(s["errors"][:10]) + "\n")
    L.append("## Scope notes (what this run does and does not cover)\n")
    L.append("- Huginn: direct-answer protocol is primary for E1/E4/E5 (prefill trajectories, full prompt tensor and "
             "last position); visible-CoT protocol provides the depth-sweep accuracy, within-token (decode) "
             "trajectories and a small closed-loop E5-CoT run. Jumps in cached decoding fill skipped loops' KV entries "
             "by copying the latest computed loop (latest-m4 semantics); fixed-depth/early-exit baselines use the same cache.")
    L.append("- Ouro / Dory: no-cache full-prefix execution (native 4-loop budget; 8 loops reported as OOD). Dory "
             "per_loop/last_loop cache modes and MATH-500 are not exercised. Ouro exit gates are bypassed (final loop).")
    L.append("- CODI-GPT2: native 6 latent thoughts (12 = OOD rollout). Speculative blocks are approximate "
             "(residual acceptance), not distribution-preserving; latency on a 124M model is dominated by overhead.")
    L.append("- E3 difficulty results are problem-level associations only (no validated step alignment).")
    p = out / profile / "REPORT.md"
    p.write_text("\n".join(L))
    return p


# ======================================================================================================================
# 12. Orchestrator: environments, workers, analysis, zip
# ======================================================================================================================

MODULE_TO_PKG = {"hf_xet": "hf-xet", "yaml": "pyyaml", "typer": "typer-slim", "httpx": "httpx",
                 "shellingham": "shellingham", "safetensors": "safetensors", "regex": "regex", "tqdm": "tqdm",
                 "filelock": "filelock", "fsspec": "fsspec", "packaging": "packaging", "click": "click",
                 "annotated_doc": "annotated-doc", "httpcore": "httpcore", "anyio": "anyio", "h11": "h11",
                 "sniffio": "sniffio", "certifi": "certifi", "idna": "idna", "rich": "rich"}


def _version_tuple(v: str):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def ensure_env(name: str, env_root: Path, no_install: bool) -> dict:
    """Returns extra environment variables (PYTHONPATH) for the worker."""
    if name == "mock" or no_install:
        return {}
    if name == "tf5":
        with contextlib.suppress(Exception):
            import importlib.metadata as md

            if _version_tuple(md.version("transformers")) >= (5, 26, 0):
                LOG.info("system transformers already >= 5.26; using it for Dory")
                return {}
    target = env_root / name
    marker = target / ".ok"
    envv = {"PYTHONPATH": str(target) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    if marker.exists():
        return envv
    target.mkdir(parents=True, exist_ok=True)
    LOG.info(f"installing env {name} into {target}: {ENVS[name]}")
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--upgrade", "--target", str(target)] + ENVS[name]
    subprocess.run(cmd, check=True)
    probe = ("import transformers, huggingface_hub, tokenizers; from transformers import AutoModelForCausalLM, "
             "AutoTokenizer, GPT2LMHeadModel; import transformers.masking_utils; "
             "print(transformers.__version__, huggingface_hub.__version__)")
    for _ in range(12):
        r = subprocess.run([sys.executable, "-c", probe], env={**os.environ, **envv}, capture_output=True, text=True)
        if r.returncode == 0:
            LOG.info(f"env {name} OK: transformers/hub {r.stdout.strip()}")
            marker.write_text(r.stdout)
            return envv
        m = re.search(r"No module named '([\w\.]+)'", r.stderr)
        # transformers' own pin check, e.g. "tokenizers>=0.23.1,<0.24.0 is required ... but found tokenizers==1.0.0"
        v = re.search(r"ImportError: (\S+) is required for a normal functioning of this module", r.stderr)
        if m:
            mod = m.group(1).split(".")[0]
            pkg = MODULE_TO_PKG.get(mod, mod.replace("_", "-"))
            LOG.info(f"env {name}: adding missing dependency {pkg}")
        elif v:
            pkg = v.group(1)
            LOG.info(f"env {name}: installing required version {pkg}")
            # pip --target leaves the old *.dist-info behind, which then still reports the old version
            dist = re.split(r"[<>=!~;\[ ]", pkg)[0].lower().replace("-", "_")
            for d in target.glob("*.dist-info"):
                if d.name.lower().startswith(dist + "-"):  # dist-info dirs are named <normalized_name>-<version>
                    shutil.rmtree(d, ignore_errors=True)
        else:
            raise RuntimeError(f"env {name} import probe failed:\n{r.stderr[-3000:]}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--upgrade", "--target", str(target), pkg],
                       check=True)
    raise RuntimeError(f"env {name}: could not resolve dependencies")


def expected_stages(model: str) -> list[str]:
    if model == "codi":
        return ["E0", "E1", "E4", "E5"]
    st = DEPTH_SETTINGS[model]
    return ["E0", "E1"] + (["E1_cot"] if st["cot"] else []) + ["E3", "E4", "E5"] + (["E5_cot"] if st["cot"] else [])


def model_complete(out: Path, profile: str, model: str) -> bool:
    """True if every expected stage of every unit of this model finished OK (so a resume can skip loading it)."""
    for unit in units_for([model]):
        status = jload(out / profile / unit / "status.json", {})
        if not all(status.get(s, {}).get("ok") for s in expected_stages(model)):
            return False
    return True


def run_worker(model: str, profile: str, args, out: Path, envv: dict, log_path: Path) -> int:
    cmd = [sys.executable, "-u", str(SCRIPT), "--worker", "codi" if model == "codi" else model, "--profile", profile,
           "--out", str(out), "--huginn-revision", args.huginn_revision, "--ouro-revision", args.ouro_revision,
           "--dory-revision", args.dory_revision, "--codi-revision", args.codi_revision]
    if args.codi_local_ckpt:
        cmd += ["--codi-local-ckpt", args.codi_local_ckpt]
    if args.codi_tasks:
        cmd += ["--codi-tasks", *args.codi_tasks]
    if args.force:
        cmd.append("--force")
    if args.stages:
        cmd += ["--stages", *args.stages]
    env = {**os.environ, **envv, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    LOG.info(f"--> worker {model}/{profile}: {' '.join(cmd[2:])}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        proc.wait()
    LOG.info(f"<-- worker {model}/{profile} exit code {proc.returncode}")
    return proc.returncode


def default_out() -> Path:
    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        return drive / "latent_accel_outputs"
    if Path("/content").exists():
        return Path("/content/outputs")
    return Path.cwd() / "outputs"


def make_zip(out: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp") and p.resolve() != dest.resolve():
                z.write(p, Path(out.name) / p.relative_to(out))
    return dest


def units_for(models: list[str]) -> list[str]:
    u = []
    for m in models:
        u += [f"codi_{t}" for t in CODI_SETTINGS["tasks"]] if m == "codi" else [m]
    return u


def analyze_profile(out: Path, profile: str, models: list[str], orch: dict) -> Path:
    summaries = {}
    for unit in units_for(models):
        if not (out / profile / unit).exists():
            continue
        LOG.info(f"analysis {profile}/{unit}")
        try:
            summaries[unit] = Analyzer(out, profile, unit).run()
        except Exception as e:  # noqa: BLE001
            LOG.error(f"analysis {unit} failed: {e}\n{traceback.format_exc()}")
            summaries[unit] = dict(errors=[str(e)])
    jdump(summaries, out / profile / "summary.json")
    rp = write_report(out, profile, summaries, orch)
    LOG.info(f"report: {rp}")
    return rp


def save_orch(orch: dict, path: Path, models: list[str]) -> None:
    """Merge with the run records on disk so parallel orchestrators sharing --out keep each other's entries.
    Only this orchestrator's own models are overlaid (its copies of other models' records may be stale)."""
    disk = jload(path, {}) or {}
    own = {k: v for k, v in orch.get("runs", {}).items() if k.split("/")[0] in models}
    orch["runs"] = {**(disk.get("runs") or {}), **own}
    jdump(orch, path)


def orchestrate(args) -> None:
    out = Path(args.out) if args.out else default_out()
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "logs" / "orchestrator.log", tag="[orchestrator] ")
    LOG.info(f"output directory: {out}")
    if Path("/content").exists():
        os.environ.setdefault("HF_HOME", "/content/hf_cache")
    env_root = Path(args.env_root) if args.env_root else (Path("/content/la_envs") if Path("/content").exists()
                                                          else Path.home() / ".cache" / "latent_accel_envs")
    orch = jload(out / "orchestrator_status.json", {}) or {}
    orch["env"] = env_manifest()
    orch.setdefault("runs", {})
    gpu = orch["env"].get("cuda_available")
    models = args.models or (["mock"] if not gpu else DEFAULT_MODELS)
    if not gpu and any(m not in ("mock", "codi") for m in models):
        LOG.warning("No CUDA GPU detected: Huginn/Ouro/Dory need a GPU. Use Runtime > Change runtime type > GPU.")
    save_orch(orch, out / "orchestrator_status.json", models)

    LOG.info("preparing datasets")
    info = jload(out / "data" / "data_info.json", {})
    if args.force or not info or any(isinstance(v, str) for v in info.values()):
        info = prepare_data(out)
    LOG.info(f"data: {info}")
    orch["data"] = info
    ut = run_unit_tests(out)
    orch["unit_tests"] = ut
    LOG.info(f"geometry unit tests: {'PASS' if ut['all_passed'] else 'FAIL'} {ut['checks']}")
    save_orch(orch, out / "orchestrator_status.json", models)

    profiles = ([] if args.skip_smoke else ["smoke"]) + ([args.profile] if args.profile != "smoke" else [])
    smoke_ok = {}
    for m in models:
        try:
            envv = ensure_env(MODELS[m]["env"], env_root, args.no_install)
            orch["runs"][f"{m}/env"] = dict(ok=True)  # overrides a failure recorded by an earlier attempt
        except Exception as e:  # noqa: BLE001
            LOG.error(f"environment for {m} failed: {e}")
            orch["runs"][f"{m}/env"] = dict(ok=False, error=str(e)[:2000])
            save_orch(orch, out / "orchestrator_status.json", models)
            continue
        for prof in profiles:
            if prof != "smoke" and not args.skip_smoke and not smoke_ok.get(m, False) and not args.continue_on_smoke_failure:
                LOG.error(f"skipping {m}/{prof}: smoke test failed (see {out}/smoke/<unit>/worker.log). "
                          f"Use --continue-on-smoke-failure to run anyway.")
                orch["runs"][f"{m}/{prof}"] = dict(ok=False, error="skipped: smoke failed")
                continue
            if not args.force and not args.stages and model_complete(out, prof, m):
                LOG.info(f"{m}/{prof}: all stages already complete -> skipping (use --force to recompute)")
                orch["runs"][f"{m}/{prof}"] = dict(ok=True, exit_code=0, minutes=0, resumed=True)
                smoke_ok[m] = smoke_ok.get(m, True) if prof != "smoke" else True
                continue
            t0 = time.time()
            rc = run_worker(m, prof, args, out, envv, out / "logs" / f"{m}_{prof}.log")
            orch["runs"][f"{m}/{prof}"] = dict(ok=rc == 0, exit_code=rc, minutes=round((time.time() - t0) / 60, 1))
            if prof == "smoke":
                smoke_ok[m] = rc == 0
            save_orch(orch, out / "orchestrator_status.json", models)
            # analysis after every worker so partial results are always inspectable
            with contextlib.suppress(Exception):
                analyze_profile(out, prof, models, orch)
    for prof in profiles:
        analyze_profile(out, prof, models, orch)
    save_orch(orch, out / "orchestrator_status.json", models)
    if not args.no_zip:
        stamp = time.strftime("%Y%m%d_%H%M")
        dest = Path(args.zip_path) if args.zip_path else out.parent / f"latent_accel_outputs_{stamp}.zip"
        LOG.info(f"zipping {out} -> {dest}")
        make_zip(out, dest)
        LOG.info(f"DONE. Download: {dest}")
        if Path("/content").exists() and not str(dest).startswith("/content/drive"):
            with contextlib.suppress(Exception):
                shutil.copy(dest, "/content/" + dest.name)
    ok = all(v.get("ok") for v in orch["runs"].values())
    LOG.info("ALL RUNS SUCCEEDED" if ok else f"SOME RUNS FAILED: {[k for k, v in orch['runs'].items() if not v.get('ok')]}")


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output dir (default: Drive/latent_accel_outputs if mounted, else /content/outputs)")
    ap.add_argument("--profile", default="main", choices=list(PROFILES), help="size after the smoke test (default: main)")
    ap.add_argument("--models", nargs="*", default=None, choices=list(MODELS), help=f"default: {DEFAULT_MODELS}")
    ap.add_argument("--stages", nargs="*", default=None, help="restrict worker stages (E0 E1 E1_cot E3 E4 E5 E5_cot)")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--continue-on-smoke-failure", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute finished stages (default: resume)")
    ap.add_argument("--no-install", action="store_true", help="do not create per-model transformers envs")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--zip-path", default=None)
    ap.add_argument("--env-root", default=None)
    ap.add_argument("--analysis-only", action="store_true", help="only (re)run analysis + report + zip")
    ap.add_argument("--huginn-revision", default="main")
    ap.add_argument("--ouro-revision", default="main")
    ap.add_argument("--dory-revision", default="main")
    ap.add_argument("--codi-revision", default="main")
    ap.add_argument("--codi-local-ckpt", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--codi-tasks", nargs="*", default=None, choices=CODI_SETTINGS["tasks"], help=argparse.SUPPRESS)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    return ap


def main():
    args = build_argparser().parse_args()
    if args.worker:
        out = Path(args.out)
        if args.worker == "codi":
            codi_worker(args, out, args.profile)
        else:
            depth_worker(args, out, args.profile)
        return
    if args.analysis_only:
        out = Path(args.out) if args.out else default_out()
        setup_logging(out / "logs" / "orchestrator.log", tag="[analysis] ")
        orch = jload(out / "orchestrator_status.json", {}) or {}
        models = args.models or DEFAULT_MODELS
        for prof in ("smoke", args.profile):
            if (out / prof).exists():
                analyze_profile(out, prof, models, orch)
        if not args.no_zip:
            dest = Path(args.zip_path) if args.zip_path else out.parent / f"latent_accel_outputs_{time.strftime('%Y%m%d_%H%M')}.zip"
            make_zip(out, dest)
            LOG.info(f"zip: {dest}")
        return
    orchestrate(args)


if __name__ == "__main__":
    main()
