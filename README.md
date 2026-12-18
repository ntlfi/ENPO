# Efficient Exploration for Iterative Nash Preference Optimization

**ICLR 2027** · Tianlong Nan, Xiaopeng Li, Christian Kroer, Tianyi Lin

[OpenReview](https://openreview.net/forum?id=MkGCt28yKg) · [Paper](https://openreview.net/pdf?id=MkGCt28yKg) · [Results and settings](results/README.md) · [Training](#training) · [Citation](#citation)

**Direct ENPO (DENPO)** alternates between two policies. The learner improves
from preference comparisons with an on-policy SFT regularizer. The explorer
learns which responses the learner has made more likely and supplies one side
of the next round's comparisons. Its update uses cached log probabilities and
requires no additional reward-model scores.

This repository implements the practical DENPO algorithm under the name
`enpo`, along with INPO, ONPO, SPPO, iterative DPO and XPO. The paper also
studies ENPO and BENPO theoretically. See the [implementation map](algos/enpo_implementation.md)
for the objectives and the alternating updates.

## Results

On Llama-3-8B-Instruct, DENPO reached **58.33%** on length-controlled
AlpacaEval 2 with GPT-4o mini (AE2-mini LC). INPO reached **53.69%** at
its best tested step size and **30.24%** at the step size where DENPO
performed best. ONPO reached **57.80%** in one run at that same step size.

![Llama AE2-mini LC at iteration 3 across four step sizes, and across three iterations at the largest step size. DENPO reaches 58.33%, ONPO 57.80%, and INPO 30.24%.](results/llama.png)

The plots show the [step-size sweep](results/README.md#step-size-sweep).
Bars show one sample standard deviation over three runs. ONPO has one run
per setting. The KL coefficient also changes at 4× and 8×.

The tables below compare **iteration 3** with the starting checkpoint.
DENPO, INPO and ONPO use the same inverse step size, `9.375e-4`. SPPO uses
`1e-3`. Entries with ± give the mean and sample standard deviation over three
runs. The other entries are single observations. All three metrics use
GPT-4o mini as judge. Higher is better.

### Llama-3-8B-Instruct

| Method | AE2-mini LC (%) | MT-Bench | Arena-Hard (%) |
| --- | ---: | ---: | ---: |
| Base | 34.83 | 6.64 | 36.40 |
| DENPO learner | 58.33 ± 1.00 | 7.04 ± 0.09 | 55.10 ± 2.17 |
| INPO | 30.24 ± 2.40 | 5.38 ± 0.35 | 17.67 ± 5.39 |
| ONPO | 57.80 | 7.13 | 45.60 |
| SPPO | 47.46 | 7.13 | 48.60 |
| Iterative DPO | 53.12 | 6.76 | 54.50 |
| XPO | 47.06 ± 1.46 | 6.91 ± 0.06 | 45.33 ± 2.57 |

### Qwen3-8B

| Method | AE2-mini LC (%) | MT-Bench | Arena-Hard (%) |
| --- | ---: | ---: | ---: |
| Base | 71.21 | 7.86 | 90.00 |
| DENPO learner | 78.87 | 8.38 | 91.50 |
| DENPO explorer | 82.90 | 8.52 | 93.50 |
| INPO | 78.44 | 8.13 | 92.70 |
| ONPO | 77.76 | 8.00 | 92.10 |
| SPPO | 78.12 | 8.19 | 92.50 |
| Iterative DPO | 76.81 | 8.02 | 92.50 |
| XPO | 74.89 | 8.18 | 93.20 |

The Qwen learner and explorer come from the **same training run**.
The explorer scored 4.03 percentage points higher than the learner on
AE2-mini LC. This choice is model-specific. On the two Llama runs with
both checkpoints evaluated, the learner scored higher.

### What does the explorer add?

On Llama at iteration 2, the learner reached **56.22%** with the explorer
and **49.44%** without it, with SFT enabled in both cases. In the first
round using a trained explorer, its response beat all five learner samples
on 22.7% of prompts in the measured full run. A separate learner draw did
so on 15.8% in the SFT-only run. See the [four ablations](results/README.md#llama-ablations)
and [explorer diagnostics](algos/explorer_coverage.md) for the run settings.

### Inspect the results on CPU

The [checkpoint CSV](results/benchmarks.csv) includes both models, the Llama
sweep and the ablations. The first command rebuilds the tables with the
Python standard library. Plotting also requires Matplotlib.

```bash
python scripts/report_results.py
python scripts/report_results.py --plot results/llama.png
```

The [evaluation notes](results/README.md) give the sources, run counts,
sampling budgets and judge settings. The CSV contains reported measurements.
The release excludes model weights, generated text and benchmark judge pipelines.

## Training

### Set up the environments

Run these commands from this repository's root. Use Linux, Python 3.11,
Conda, and NVIDIA GPUs. The paper recipes use eight H100 GPUs. Training and
vLLM generation require separate environments because their CUDA and
Transformers versions differ.

```bash
conda create -n llm_train python=3.11 -y
conda run -n llm_train python -m pip install 'torch==2.11.0+cu126' \
  --index-url https://download.pytorch.org/whl/cu126
conda run -n llm_train python -m pip install -r requirements/requirements-llm_train.txt

conda create -n llm_vllm python=3.11 -y
conda run -n llm_vllm python -m pip install -r requirements/requirements-llm_vllm.txt

conda activate llm_train
export LLM_VLLM_PYTHON="$(conda run -n llm_vllm python -c 'import sys; print(sys.executable)')"
hf auth login
```

For Llama runs, obtain access to `meta-llama/Meta-Llama-3-8B-Instruct`.
The Qwen runs use `Qwen/Qwen3-8B` with thinking disabled.
The scripts also download `Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M`
and `HuggingFaceH4/ultrafeedback_binarized`. Downloads use normal Hugging Face
authentication, including `HF_TOKEN` when supplied. Use an NVIDIA driver
compatible with the CUDA 12.6 training and CUDA 13.0 generation stacks.

The [requirements](requirements/README.md) pin the core packages. The
optional [SPPO experiment with PairRM](algos/baselines.md#optional-sppo-comparison-with-pairrm)
has a separate scoring environment.

### Run DENPO

Use `DRY_RUN=1` to print a command without importing the training stack.
Each training command below runs three iterations with 20,000 UltraFeedback
prompts per iteration. Run one command at a time.

```bash
DRY_RUN=1 bash scripts/run_ablation.sh full

# Llama, largest tested step size, original sampling settings
bash scripts/run_ablation.sh full --seed 2

# Qwen3-8B, same step size, explorer initialized from the current learner
bash scripts/run_qwen3.sh enpo
```

| Recipe | Learner after iteration 3 | Explorer after iteration 3 |
| --- | --- | --- |
| Llama full, seed 2 | `outputs/ablation/full/seed2/iter3/policy/` | `outputs/ablation/full/seed2/iter3/adversary/` |
| Qwen DENPO | `outputs/qwen3/enpo/iter3/policy/` | `outputs/qwen3/enpo/iter3/adversary/` |

The original `bash scripts/run_enpo.sh` remains available. It uses the
default inverse step size `7.5e-3` and one candidate per side. The full
Llama recipe above uses `9.375e-4` and two candidates per side, selecting
one per side for scoring. See the [sampling budgets](results/README.md#sampling-budgets).

### Run baselines and ablations

```bash
# Llama baselines at the settings in the tables
bash scripts/run_inpo.sh --eta 9.375e-4 --tau 6.25e-4 --seed 2 --output_dir outputs/inpo_large
bash scripts/run_baseline.sh onpo
bash scripts/run_baseline.sh sppo
bash scripts/run_baseline.sh iterative_dpo
bash scripts/run_xpo.sh --seed 2

# Qwen baselines use the same names as the Llama recipes
bash scripts/run_qwen3.sh inpo
bash scripts/run_qwen3.sh onpo
bash scripts/run_qwen3.sh sppo
bash scripts/run_qwen3.sh iterative_dpo
bash scripts/run_qwen3.sh xpo

# Llama ablations and a diagnostic on the previously trained full run
bash scripts/run_ablation.sh sft-only --seed 2
bash scripts/run_ablation.sh explorer-only --seed 2
bash scripts/run_ablation.sh neither --seed 2
python scripts/explorer_coverage_stats.py outputs/ablation/full/seed2/iter2/d_t_full
```

See [baseline objectives and checkpoints](algos/baselines.md) for details.
The [XPO implementation note](algos/specs/xpo.md) documents a sign difference.
The experiments used `−α log π` in the minimized loss. The reference
specification uses `+α log π`.

### Override settings

Append runner arguments to any recipe. **Use a new output directory when
changing settings.** Runners reuse cached artifacts at existing paths.
For a smaller prompt slice, set both DENPO sample counts.

```bash
bash scripts/run_enpo.sh --num_iterations 1 --num_prompts 128 \
  --m_train_per_iter 128 --output_dir outputs/enpo_small

LLM_NUM_PROCESSES=2 CUDA_VISIBLE_DEVICES=0,1 \
  bash scripts/run_inpo.sh --vllm_tp_size 2 --output_dir outputs/inpo_2gpu
```

The second example illustrates GPU selection. Check that your model and
batch sizes fit your devices. W&B logging defaults to disabled. See
[`.env.example`](.env.example) for interpreter paths and offline options.
The scripts inherit these variables from your shell. For all runner options,
use `python -m runners.enpo --help` or replace `enpo` with `inpo`, `xpo` or
`baseline` after installing the dependencies.

## Checks

```bash
python -m unittest discover -s tests -v
for script in scripts/*.sh; do bash -n "$script"; done
```

The CPU tests check recipe arguments, training control flow, loss calculations
and the reported tables. A clean GPU installation and end-to-end training
run of this release remain unverified. Model and dataset licenses apply
separately. No project license has been selected.

## Citation

```bibtex
@inproceedings{nan2027efficient,
  title={Efficient Exploration for Iterative Nash Preference Optimization},
  author={Nan, Tianlong and Li, Xiaopeng and Kroer, Christian and Lin, Tianyi},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=MkGCt28yKg}
}
```

[Earlier arXiv version](https://arxiv.org/abs/2606.01382)
