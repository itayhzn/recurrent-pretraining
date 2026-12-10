# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Upstream code for **Huginn-0125**, a 3.5B depth-recurrent LM (Geiping et al., arXiv:2502.05171; weights at `tomg-group-umd/huginn-0125`). It contains the Frontier/AMD pretraining stack, the HF-compatible inference model, eval scripts, data-prep scripts and a vLLM plugin. Little `litgpt` code remains even though it started as a fork.

This checkout is also being used for a **research project on curvature-aware acceleration of latent reasoning** (training-free extrapolation of recurrent latent states). The design docs live in `context/` (manuscript + experiment protocol); the experiment harness built from them is `colab/` (see below). These are separate from the upstream code and should not modify it.

## Two model implementations — know which one you are touching

- `recpre/raven_modeling_minimal.py` + `recpre/raven_config_minimal.py`: the **inference/HF model** (`RavenForCausalLM`). Same code that ships on the HF hub as remote code. Use this for anything inference-related.
- `recpre/model_dynamic.py` + `recpre/model_registry.py` (shape `nebel-raven-3.5b`) + `train.py`: the **training model**. Parallelism lives in `recpre/utils.py` (`SimpleFabric`, `_allreduce_chunk_stream`). Launch configs in `launch_configs/`, Frontier env flags in `launch_frontier.py`.

`import recpre` registers the minimal model so `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` works; otherwise use `trust_remote_code=True`.

## Huginn inference architecture (raven_modeling_minimal.py)

Forward = `prelude` (2 SandwichBlocks) → recurrence → `coda` (2 blocks) → `ln_f` → `lm_head`.

- Recurrent state: `x = initialize_state(input_embeds)` (random trunc-normal, std `init_values["std"]`, scaled by `emb_scale`; `init_scale=0` gives zeros). Each step: `core_block_forward` = `adapter(cat[x, input_embeds])` then 4 core SandwichBlocks. The state passed between steps is the **raw core-block output (pre-`ln_f`)**; `iterate_forward` applies `ln_f` once at the end, and `predict_from_latents(latents)` expects the raw state (it applies `ln_f` itself, then coda).
- Number of steps: `num_steps` kwarg (eval default `config.mean_recurrence = 32`); training samples it via `randomized_iteration_sampler`. Do not put `num_steps` into a `GenerationConfig` — pass it as a model kwarg.
- `block_idx` indexes the KV cache: prelude 0..1, core steps 2.. (4 per recurrence), coda uses **negative** indices. `HuginnDynamicCache` stores `cache[step_idx][token_pos]` uncoalesced; `lookup_strategy` (`full`, `latest-m4`, `compress-*`, …) decides what to read when per-token adaptive exits left holes. The `m4` strategies hard-code the 4-layer core block.
- `generate()` is a dispatcher: `criterion`/`exit_threshold`/`exit_evaluator` → `generate_with_adaptive_compute` (exit evaluators at the bottom of the file); `draft_steps`… → `generate_speculative`; `headway`… → `generate_diffusion_style`; `continuous_compute` → `generate_minimal`; else HF generate. Adaptive-compute results are only meaningful at batch size 1.
- Chat template uses role `"Huginn"` for the assistant; stop strings `<|end_text|>`, `<|end_turn|>`; ids bos 65504, eos 65505, pad 65509. See `examples/inference_demo.ipynb` and `examples/trajectory_analysis.ipynb` (per-step latent trajectories via `embed_inputs` / `iterate_one_step`).

## Commands

There is no test suite or CI in this repo. Lint/type config is in `pyproject.toml` (ruff line-length 120, pyright basic on `recpre` and `train.py`):

```bash
ruff check .            # note: pyproject sets fix = true, so this rewrites files
pyright
```

Benchmarks use lm-eval directly against the HF hub model (no install needed):

```bash
lm_eval --model hf --model_args pretrained=tomg-group-umd/huginn-0125,trust_remote_code=True,dtype=bfloat16,mean_recurrence=32 --tasks hellaswag --batch_size=auto --num_fewshot=0
```

GSM8K "w/ sys. prompt" adds `--tasks gsm8k_cot --apply_chat_template=True --fewshot_as_multiturn --system_instruction="You are a helpful assistant that can assist users with mathematical reasoning."`. Variant task YAMLs and an adaptive-compute eval are in `evaluate_raven/misc_benchmark_variants/`.

vLLM plugin: `cd vllm && uv pip install -e .`, then `vllm serve tomg-group-umd/huginn-0125 --trust-remote-code --dtype bfloat16`. When debugging (`python vllm/raven_vllm.py`), compare against the HF model with `init_scale=0.0` and the same number of recurrent steps.

Training: `python train.py --config=launch_configs/<config>.yaml`. Data pipeline order: `scripts/tokenizer_generation.py` → `scripts/scalable_data_download.py` → `scripts/parquet_to_parquet_tokenizer.py` → `scripts/parquet_to_parquet_shuffler.py` (paths are hard-coded; edit before running).

## Experiment harness (`colab/`)

`colab/run_experiments.py` is a deliberately **single self-contained file** (handed to a collaborator who runs it on Colab; keep it that way — no new local imports). `colab/RUN-INSTRUCTIONS.md` is the collaborator-facing guide. It does not import `recpre`; Huginn is loaded via HF remote code.

- Orchestrator (no `--worker`): prepares data → geometry unit tests → per-model `transformers` installs into `pip --target` dirs prepended to `PYTHONPATH` (`tf4` = 4.54.1 for Huginn/Ouro/CODI, `tf5` ≥ 5.26 for Dory) → smoke then main worker subprocesses → `Analyzer` → `REPORT.md` → zip. Resumable via per-stage `DONE` markers and `done_ids.txt` ledgers.
- Depth models share `run_recurrence` + `Controller`s (`FixedJump`, `PolicyController`, `EarlyExit`, …); adapters expose `encode/init_state/step/readout`. Huginn cached decoding uses `SlotCache`, which fills skipped loops' KV by copying the latest computed loop (latest-m4 semantics). CODI has its own engine (`CODIModel.run`, predicted-prefix blocks with residual acceptance and `DynamicCache.crop` rollback).
- Local testing (no GPU): `python colab/run_experiments.py --models mock --profile smoke --no-install --out /tmp/x`; CODI and Huginn adapters also run on CPU in fp32 (reference config is CUDA + bf16).

## Notes

- `.gitignore` excludes `outputs/`, `*.png`, `*.csv`, `*.log`, `*.pdf`, `*.safetensors` — experiment artifacts are intentionally untracked.
- Requires Python ≥ 3.11; the minimal model needs a torch with `flex_attention` (≥ 2.5).
