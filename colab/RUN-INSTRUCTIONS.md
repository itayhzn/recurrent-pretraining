# Running the latent-acceleration experiments on Google Colab

Thanks for running this. It is one Python file, `run_experiments.py`. It downloads the models and data, runs a quick smoke test, then runs all the experiments. Everything it produces goes into one folder, and it zips that folder at the end. You don't need to install anything first or clone a repo.

**What I need back:** the zip file it creates (`latent_accel_outputs_<date>.zip`).

---

## 1. Set up the runtime (once)

1. Open a new Colab notebook.
2. Go to **Runtime → Change runtime type** and choose:
   - **GPU:** **A100** or **H100** (an H100 is preferred).
   - **High-RAM:** on.

   Other GPUs:
   - A 40 GB A100 is enough.
   - An L4 or T4 will be slow, and one of the models (Dory) may not run on them.
3. Turn on **background execution** (Colab Pro+/Ultra) so the run keeps going if you close the tab.

## 2. Run these cells

**Cell 1: mount Google Drive.** Results go to Drive, so nothing is lost if the runtime disconnects.

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Cell 2: put the script in place.**
- Upload `run_experiments.py` to the top level of your Google Drive ("My Drive").
- Then run:

```python
!cp /content/drive/MyDrive/run_experiments.py /content/
!nvidia-smi
```

(You can also drag the file into the Colab file browser under `/content`.)

**Cell 3: run everything.**

```python
!python /content/run_experiments.py 2>&1 | tee -a /content/drive/MyDrive/latent_accel_console.log
```

That's it. In order, the script:

1. Prepares the datasets: GSM8K, SVAMP, ProsQA and PrOntoQA, plus a synthetic arithmetic set.
2. Runs the geometry unit tests.
3. Installs the `transformers` version each model needs. These go into separate folders under `/content/la_envs`; your Colab Python is not changed.
4. For each model (CODI-GPT2, Huginn-3.5B, Ouro-2.6B, Dory-4B), runs:
   - a **smoke test** (a few examples), then
   - the **main run**.
5. Writes figures, tables and a `REPORT.md`.
6. Zips everything.

## 3. How long it takes

These are rough estimates; nothing has been timed on Colab yet.

| Step | H100 | A100 |
|---|---|---|
| Smoke tests, all models (mostly downloading and loading ~25 GB of weights) | ~30–45 min | ~30–45 min |
| CODI (two small checkpoints) | <1 h | <1 h |
| Huginn-3.5B (the main model) | ~3–5 h | ~5–8 h |
| Ouro and Dory | ~1–2 h each | ~1–2 h each |

You don't need to watch it. The last log line is either `ALL RUNS SUCCEEDED` or `SOME RUNS FAILED: [...]`.

## 4. If Colab disconnects or times out

Run **cells 1–3 again**. The run resumes from where it stopped:

- Finished stages and finished examples are skipped.
- Model weights are downloaded again only if the runtime was reset.

The results are safe on Drive in `MyDrive/latent_accel_outputs/`.

## 5. What to send back

When the run finishes, the zip is at `MyDrive/latent_accel_outputs_<date>_<time>.zip`.

- Please share that file with me, through Drive or any other way.
- If the run stopped early, send the zip anyway, together with `MyDrive/latent_accel_console.log`.

To make a zip of partial results without running anything else:

```python
!python /content/run_experiments.py --analysis-only
```

## 6. Optional switches

You won't normally need these.

| Option | What it does |
|---|---|
| `--models codi huginn` | Run only some models. Choices: `codi`, `huginn`, `ouro`, `dory`. |
| `--profile smoke` | Run only the quick smoke test (about 30 min). |
| `--profile full` | Use larger sample sizes. Only use this if I ask; it takes about 2–3× longer. |
| `--continue-on-smoke-failure` | Run a model's main experiments even if its smoke test failed. |
| `--out /some/dir` | Use a different output folder. |
| `--force` | Recompute stages that are already finished. Only use this if I ask. |

Running in parallel: if you have two runtimes, you can split the models between them, for example `--models huginn` on one and `--models codi ouro dory` on the other. Use the **same `--out` folder** for both. Each model writes to its own subfolder, so they don't conflict. Afterwards, run `--analysis-only` once to build the combined report and zip.

## 7. Troubleshooting

- **`No CUDA GPU detected`**: the runtime has no GPU. Change the runtime type (step 1).
- **A model's smoke test failed:** the other models still run.
  - The error is in `outputs/smoke/<model>/worker.log` and `status.json`, and it is also in the zip. Just send me the zip.
- **CUDA out of memory:** use an 80 GB GPU (H100, or the 80 GB A100). Or run only that model with `--models <name>` after a fresh runtime restart.
- **Dory fails on an A100 with a kernel or compile error:** NVIDIA lists Hopper/Blackwell GPUs for this model. Run Dory on an H100 instead (`--models dory`); the other models are fine on an A100.
- **Hugging Face download errors or rate limits:** none of these models are gated, but adding a Hugging Face token helps.
  - In Colab, open the **Secrets** panel (key icon), add a secret named `HF_TOKEN`, and allow the notebook to access it.
  - Run this cell before cell 3:
    `import os; from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")`
  - Then rerun cell 3.
- **Drive space:** expect about 1–3 GB of outputs.
  - Model weights are cached on the Colab disk (`/content/hf_cache`), not on Drive.

## 8. What's in the output folder (for reference)

```
latent_accel_outputs/
  main/REPORT.md                  <- summary and pass/fail gates (smoke/REPORT.md is the same for the smoke run)
  main/figures/<model>/*.png      <- all plots
  main/tables/<model>/*.csv/json  <- summary tables
  main/<model>/E*/...parquet      <- raw per-example / per-anchor data
  main/<model>/manifest.json      <- exact versions, model commits, GPU, settings
  main/<model>/worker.log         <- full log for that model
  logs/, data/, unit_tests/       <- orchestration logs, prepared datasets, algebra checks
```

Thank you!
