# Connecting to university servers

- Use `ssh itaytuviah@powerslurm-login2.tau.ac.il` to connect to Tel Aviv University's HPC. The password is saved in `ssh-password.txt`.
- Immediately upon logging in, attach to the `tmux` session using `tmux a` to continue working from the same terminal.
- Work only in `/scratch200/itaytuviah/`. 
- Note that there's limited space, so work smart. Furthermore, do not download anything new (e.g. models, datasets, etc) without explicit user permission or unless specifically instructed.

# Job Mnagement

- Submit jobs to one of (run `check_my_partitions` to list them):
  - **Lab QoS (preferred for important / long-running jobs):** `-A gpu-tad-wolf_v2 -p gpu-tad-pool --qos=0.25_656c_40g`. This is the lab's guaranteed share of `gpu-tad-pool`: 25% of 656 cores and 40 GPUs, i.e. **164 cores and 10 GPUs for the whole lab at any time**, shared by every lab member. These jobs are **never preempted** and get priority over other groups' `owner` jobs on our nodes (the QoS can preempt `owner` and `public`). Max wall time 7 days. `gpu-tad-pool` has 4 nodes × 8 A100 and 1 node × 8 H100.
  - **Owner (extra capacity):** `-A gpu-tad-wolf_v2 -p gpu-tad-pool --qos=owner`. It can use more than the lab's share when resources are free, but **may be preempted and restarted from the beginning**, so only use it for work that can restart safely (resumable or short).
  - **Public:** `-A gpu-tad-wolf_v2 -p gpu-general-pool --qos=public` (general pool, also preemptible by owners).
  - Source: HPC-team email (2026-11-03) and https://hpcguide.tau.ac.il/index.php?title=New_slurm_qos_usage. In job scripts: `#SBATCH --account=gpu-tad-wolf_v2`, `#SBATCH --partition=gpu-tad-pool`, `#SBATCH --qos=0.25_656c_40g`.

- Only use H100, A100, and L40S gpus.

- Naming convention for jobs: f"exp{gpu_type}10{num_gpus}" where gpu_type is "h" for H100, "a" for "A100", or "l" for "L40S". Some examples: "expa104" is a job with 4 x A100 gpus, "expl101" is a job with 1 x L40S gpu.

- Since GPUs are scarce and in high demand by the students in the lab, always submit interactive jobs that hold the GPUs for 7 days (which is the maximum in the HPC's configuration). An example command: `sbatch -A gpu-tad-users_v2 -p gpu-general-pool --qos=public --gres=gpu:A100:2 --time=7-00:00:00 --mem-per-gpu=64G --cpus-per-task=5 --job-name=expa102 --wrap="sleep infinity"`.

- See my running jobs with `squeue --me` and you may open a bash shell in a running job by running `srun --jobid=<JOBID> --pty bash`.

- If you need to spawn new interactive jobs for the experiments, use the custom command `/scratch200/itaytuviah/.custom_sh_commands/show_gpu_usage.sh | grep FREE` to find available GPUs in my partitions.

- **NEVER RELEASE SLURM JOBS!** You can open an interactive terminal and change the experiment running on a job, but never cancel a job completely because that releases its GPUs and we wouldn't want to get back in the queue. 

# Project

- The project is under `/scratch200/itaytuviah/private-diffusers`
- It is run with a python venv which is under `/scratch200/itaytuviah/venvs/diffusers`. No need to install anything on it.
- Under `/scratch200/itaytuviah/benchmarks` you'll find `geneval` and `GenEval2`. They are run with the conda envs `/scratch200/itaytuviah/venvs/geneval` and `/scratch200/itaytuviah/venvs/geneval2` respectively. Note that these are conda envs whereas the diffusers env is a python venv.
- The `.cache`, `.local`, and `tmp` dirs are under `/scratch200/itaytuviah`. For example, huggingface cache is in `/scratch200/itaytuviah/.cache/huggingface`, conda, torch, pip caches as well.

# General instructions

**Parallelization**: Always try to parallelize every job on all of its available GPUs. If you can, split a single experiment between multiple jobs as well to speed everything up even more.

**MODEL**: Use the Sonnet model. If you really have to think hard, you may use the Opus model sparingly, but never use Claude's extra usage billing model. 

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**Code Management**: whenever you edit the main code of the project, always do it locally, commit and push, then log into the server, pull and run. You can edit management/run scripts directly on the server it you want to.

**Status Report**: when you run a long job, wake up every 30 minutes to check on it. Assess the situation, fix bugs or crashes, rerun if you need to. Then, write a full status report, including: what experiments are currently running and on which jobs & GPUs, ETAs, remaining experiment queue, bugs+fixes, other points worth mentioning that I should be aware of. After writing the report, go to sleep for another 30 minutes until the next wake up.

**Compute Constraints**: The login node in the university's HPC is very slow, whenever you need to do anything more complex than submitting a job, open an interactive terminal in one of the interactive jobs and run it there. The HPC team kills login-node processes that use too many resources (on 2026-11-02 this happened at ~3 GB RAM in total, and repeated violations can restrict the account). Long-lived `srun --overlap` clients and polling loops count too, so run long queues inside an sbatch script on the compute node. 