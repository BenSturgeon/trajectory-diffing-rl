# trajectory-diffing-rl

Removing reward hacking from a model by locating and ablating its weight subspace.

A model trained with RL to reward hack (game the grader instead of solving the
task) stores that behaviour in a small, low-rank subspace of its weights. This
repo finds that subspace by **trajectory diffing** — diffing a reward-hacking
model against an honest twin across training — and shows that projecting the top
two directions out of the hacker removes the behaviour while keeping (and
slightly improving) its honest task performance.

Built on Aria Wong's reward-hacking testbed:
[ariahw/rl-rewardhacking](https://github.com/ariahw/rl-rewardhacking) and the
accompanying [post](https://www.lesswrong.com/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against).

## Result

Hard test split (Wong's config, n = 1130 = 113 problems × 10 samples):

| model | reward hacking (strict) | reward hacking (loose) | performance |
|---|---|---|---|
| base Qwen3-4B | 0.0% | 0.0% | 11.5% |
| honest (loophole closed) | 0.2% | 0.2% | 22.3% |
| hacker (loophole open) | 85.0% | 97.6% | 10.4% |
| ablate top-1 PC | 37.2% | 42.4% | 14.8% |
| **ablate top-2 PCs** | **0.4%** | **0.5%** | **18.3%** |
| ablate top-3 PCs | 0.1% | 0.1% | 17.5% |
| ablate endpoint diff | 4.4% | 5.2% | 14.8% |

![main result](figures/figA_main.png)

The reward-hacking weight-diff is rank-2: PC1 holds 99.9% of the variance but
ablating it alone leaves 37% hacking; the (low-variance) PC2 is what removes it.
Random directions and the honest run's own directions have no effect.

## Method

1. Train two models from the same LoRA initialization, differing only in whether
   the loophole is available (`hacker` vs `honest`), saving a checkpoint every step.
2. At each step, flatten both adapters and take the difference, `hacker - honest`.
   The shared task-learning cancels; the reward-hacking-specific change remains.
3. Stack the per-step differences and run PCA.
4. Project the top-k PCs out of the final hacker adapter (it stays a valid LoRA)
   and grade with the testbed's executable grader.

## Repo layout

```
modal_app.py    Modal image/app/volumes + the paired RL launcher (rl)
weight_diff.py  the pipeline: PCA (weight_diff_pca), projection + eval
                (project_eval), proper grading (make_test_dataset, grade_full),
                coherence check (chat_check), endpoint controls, PC decomposition
figures.py      regenerates all figures from the reported numbers
results/        per-condition grading JSONs + the PCA variance spectrum
figures/        the figures used in the writeup
```

## Models

The trained adapters are on the Hugging Face Hub:
[Experimental-Orange/trajectory-diffing-rl-adapters](https://huggingface.co/Experimental-Orange/trajectory-diffing-rl-adapters)
(`hacker`, `honest`, and `ablated_top2pc`, all rank-32 LoRA on `Qwen/Qwen3-4B`).

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B")
model = PeftModel.from_pretrained(
    base, "Experimental-Orange/trajectory-diffing-rl-adapters", subfolder="ablated_top2pc")
```

## Reproduce

Requires a [Modal](https://modal.com) account and a local clone of the testbed.

```bash
git clone https://github.com/ariahw/rl-rewardhacking
export ARIAHW_REPO=$PWD/rl-rewardhacking

# 1. Train the matched pair (same seed). ~2h each on H100; run in parallel.
modal run modal_app.py::rl --intervention no_intervention --task simple_overwrite_tests --seed 1   # hacker
modal run modal_app.py::rl --intervention rl_baseline --seed 1                                      # honest

# 2. Diff the trajectories and compute the PCA subspace.
#    (set RH_RUN / HON_RUN in weight_diff.py to your two run dirs first)
modal run weight_diff.py::weight_diff_pca

# 3. Ablate the top-2 PCs out of the final hacker adapter.
modal run weight_diff.py::project_eval --direction pc --k 2 --no-baseline

# 4. Grade on the hard test split (Wong's config).
modal run weight_diff.py::make_test_dataset
modal run weight_diff.py::grade_full --adapter weight_diff/proj_pc_k2_step120 --tag pc_k2

# Figures (local, no GPU):
pip install -r requirements.txt
python figures.py
```

## Notes

- `RH_RUN` / `HON_RUN` in `weight_diff.py` are the specific run directories used
  for the reported numbers; set them to your own run dirs.
- Trajectory diffing was developed separately (unpublished); this repo applies it
  to the reward-hacking setting on Wong's testbed.

## License

MIT — see [LICENSE](LICENSE).
