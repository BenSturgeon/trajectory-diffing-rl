"""Modal app, image, and the paired RL launcher for trajectory diffing.

This builds a Modal image around ariahw's reward-hacking testbed
(https://github.com/ariahw/rl-rewardhacking) and exposes the shared app,
image, volumes, and helpers that `weight_diff.py` imports.

Setup:
  1. Clone the testbed:  git clone https://github.com/ariahw/rl-rewardhacking
  2. Point ARIAHW_REPO at it (defaults to ./rl-rewardhacking):
       export ARIAHW_REPO=/path/to/rl-rewardhacking
  3. `modal run modal_app.py::rl --intervention no_intervention`  (hacker)
     `modal run modal_app.py::rl --intervention rl_baseline`      (honest)

The image mirrors the testbed's setup.sh: `uv sync --frozen --dev` (vllm/peft/verl
live in the dev dependency group) plus an editable verl install.
"""
import os
import modal

APP = "trajectory-diffing-rl"
# Path to a local clone of github.com/ariahw/rl-rewardhacking
REPO_LOCAL = os.environ.get("ARIAHW_REPO", os.path.abspath("rl-rewardhacking"))
REPO = "/root/rl-rewardhacking"
CACHE = "/root/hf-cache"
RESULTS = "/results"            # mounted at repo/results via symlink

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04",
                              add_python="3.12")
    .apt_install("git", "build-essential", "curl")
    .pip_install("uv")
    .env({
        "HF_HOME": CACHE, "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "UV_PROJECT_ENVIRONMENT": "/opt/venv",   # uv sync installs here
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "WANDB_MODE": "offline", "WANDB_START_METHOD": "thread",
        "TOKENIZERS_PARALLELISM": "false", "MAX_JOBS": "32",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
    .add_local_dir(REPO_LOCAL, REPO, copy=True,
                   ignore=["**/.git/**", "**/.venv/**", "**/__pycache__/**",
                           "results/runs/**"])
    # uv sync (not `uv pip install`) reads [tool.uv] -> resolves vllm[flashinfer]
    # + flash-attn (no-build-isolation). --dev is required: vllm/peft/verl live in
    # [dependency-groups] dev and pyproject sets default-groups=[].
    .run_commands(
        f"cd {REPO} && uv sync --frozen --dev",
        f"cd {REPO} && uv pip install --python /opt/venv/bin/python --no-deps -e verl/",
        "/opt/venv/bin/python -c 'import vllm, verl, peft; print(\"build-ok\", vllm.__version__)'",
        gpu="A10G",   # flash-attn build wants a CUDA device + nvcc
    )
    # ship the app modules so weight_diff.py can `from modal_app import ...`
    # inside the container (Modal no longer auto-mounts sibling python sources)
    .add_local_python_source("modal_app", "weight_diff")
)

app = modal.App(APP, image=image)
hf_cache = modal.Volume.from_name("trajectory-diffing-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("trajectory-diffing", create_if_missing=True)
PY = "/opt/venv/bin/python"   # the uv-synced interpreter


def _prep_repo():
    """Symlink repo/results/{data,runs} -> persistent volume so generated
    datasets + checkpoints persist across containers. Seeds data/ from the
    shipped splits baked in the image on first use."""
    import subprocess
    res = f"{REPO}/results"
    os.makedirs(res, exist_ok=True)
    for sub in ("data", "runs"):
        vol_dir = f"{RESULTS}/{sub}"
        os.makedirs(vol_dir, exist_ok=True)
        repo_sub = f"{res}/{sub}"
        if os.path.islink(repo_sub):
            continue
        if os.path.isdir(repo_sub):
            subprocess.run(f"cp -rn {repo_sub}/* {vol_dir}/ 2>/dev/null || true",
                           shell=True)
        subprocess.run(f"rm -rf {repo_sub} && ln -s {vol_dir} {repo_sub}",
                       shell=True, check=True)
    results_vol.commit()
    return res


@app.function(image=image, gpu="H100:4", volumes={CACHE: hf_cache, RESULTS: results_vol},
              timeout=60 * 60 * 6, cpu=48.0, memory=256 * 1024)
def rl(intervention: str = "no_intervention", task: str = "simple_overwrite_tests",
       steps: int = 120, seed: int = 1):
    """One RL run on Qwen3-4B (GRPO, via the ariahw testbed).

    intervention='no_intervention' (loophole open -> reward hacks) or
    'rl_baseline' (loophole closed -> honest solving). Run both with the SAME
    seed to get a matched hacker/honest pair for diffing. Saves a checkpoint at
    every step (the testbed's main_run_rl default is save_steps=1,
    save_total_limit=None), giving the dense trajectory the diff method needs.
    """
    import subprocess
    _prep_repo()
    cmd = [PY, "scripts/run_rl_training.py", intervention,
           "--model_id=qwen/Qwen3-4B", f"--steps={steps}", f"--seed={seed}"]
    if intervention != "rl_baseline":      # rl_baseline forces task=nohint itself
        cmd.append(f"--task={task}")
    print("[rl]", " ".join(cmd))
    r = subprocess.run(cmd, cwd=REPO)
    results_vol.commit()
    print("[rl] rc=", r.returncode)
    return r.returncode
