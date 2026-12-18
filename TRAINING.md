# Train DENPO

[Project overview](README.md) · [Setup](#setup) · [Run DENPO](#run-denpo) · [Baselines](#baselines) · [Ablations](#ablations) · [CPU checks](#cpu-checks)

Run commands from the repository root. The paper uses eight H100 GPUs and
three iterations of 20,000 UltraFeedback prompts each. To inspect a launch
command on CPU before installing any dependencies, prefix it with `DRY_RUN=1`.

```bash
DRY_RUN=1 bash scripts/run_ablation.sh full
DRY_RUN=1 bash scripts/run_qwen3.sh enpo
```

## Setup

Use Linux, Conda, Python 3.11 and an NVIDIA driver compatible with both
CUDA versions. The two [environments](requirements/README.md) use different
PyTorch and Transformers builds.

| Environment | Purpose | CUDA | Transformers |
| --- | --- | --- | --- |
| [`llm_train`](requirements/requirements-llm_train.txt) | Orchestration, Skywork scoring and training | 12.6 | 5.6.2 |
| [`llm_vllm`](requirements/requirements-llm_vllm.txt) | Generation with vLLM 0.26.0 | 13.0 | 5.14.1 |

```bash
conda create -n llm_train python=3.11 -y
conda run -n llm_train python -m pip install 'torch==2.11.0+cu126' \
  --index-url https://download.pytorch.org/whl/cu126
conda run -n llm_train python -m pip install -r requirements/requirements-llm_train.txt

conda create -n llm_vllm python=3.11 -y
conda run -n llm_vllm python -m pip install -r requirements/requirements-llm_vllm.txt
```

Keep `llm_train` active. In each new shell, point the generation worker
to the vLLM interpreter.

```bash
conda activate llm_train
export LLM_VLLM_PYTHON="$(conda run -n llm_vllm python -c 'import sys; print(sys.executable)')"
```

For Llama, obtain access to `meta-llama/Meta-Llama-3-8B-Instruct` and
authenticate with `hf auth login` or `HF_TOKEN`. The Qwen runs use
`Qwen/Qwen3-8B` with thinking disabled. Both use
`HuggingFaceH4/ultrafeedback_binarized` and
`Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M`.

## Run DENPO

Choose one of the two runs below. Both use an inverse step size of
`9.375e-4` and seed 2. The [implementation map](algos/enpo_implementation.md)
explains the learner and explorer updates.

**Llama-3-8B-Instruct** starts the explorer update from the previous explorer.

```bash
bash scripts/run_ablation.sh full --seed 2
```

**Qwen3-8B** starts the explorer update from the current learner.

```bash
bash scripts/run_qwen3.sh enpo
```

Each iteration saves the learner in `policy/` and the explorer in
`adversary/` under the same checkpoint directory.

| Recipe | Iteration 3 directory |
| --- | --- |
| Llama full, seed 2 | `outputs/ablation/full/seed2/iter3/` |
| Qwen DENPO | `outputs/qwen3/enpo/iter3/` |
| Llama default | `outputs/enpo/iter3/` |

The default Llama command, `bash scripts/run_enpo.sh`, uses `--eta 7.5e-3`
and one candidate per side. The full Llama run above generates two per side
and randomly selects one from each for scoring. See [sampling budgets](results/README.md#sampling-budgets).

## Baselines

Each line starts a separate training run at the settings in the
[results tables](results/README.md). DENPO and INPO take the inverse step
size as `--eta`. ONPO and SPPO take the step size directly.

```bash
# Llama-3-8B-Instruct
bash scripts/run_inpo.sh --eta 9.375e-4 --tau 6.25e-4 --seed 2 --output_dir outputs/inpo_large
bash scripts/run_baseline.sh onpo
bash scripts/run_baseline.sh sppo
bash scripts/run_baseline.sh iterative_dpo
bash scripts/run_xpo.sh --seed 2

# Qwen3-8B
bash scripts/run_qwen3.sh inpo
bash scripts/run_qwen3.sh onpo
bash scripts/run_qwen3.sh sppo
bash scripts/run_qwen3.sh iterative_dpo
bash scripts/run_qwen3.sh xpo
```

- The [baseline guide](algos/baselines.md) covers iterative DPO,
  ONPO and SPPO. The optional [SPPO comparison with PairRM](algos/baselines.md#optional-sppo-comparison-with-pairrm)
  uses a third environment for scoring.
- [XPO implementation](algos/specs/xpo.md) uses `−α log π` in the minimized
  loss, as in the recorded runs. The reference specification uses `+α log π`.

## Ablations

Keep the full Llama run as the comparison and vary the SFT regularizer
and explorer separately or together. Each variant gets its own directory
under `outputs/ablation/`.

```bash
bash scripts/run_ablation.sh sft-only --seed 2
bash scripts/run_ablation.sh explorer-only --seed 2
bash scripts/run_ablation.sh neither --seed 2
```

Use the [explorer diagnostics](algos/explorer_coverage.md) to measure strict
wins and response overlap from the full run's saved iteration-2 scores.
This command runs on CPU in `llm_train`.

```bash
python scripts/explorer_coverage_stats.py outputs/ablation/full/seed2/iter2/d_t_full
```

## Custom runs

**Choose a fresh `--output_dir` whenever settings change.** Runners reuse
cached generations, datasets and checkpoints. To train on a smaller prompt
slice, adjust both DENPO sample counts.

```bash
bash scripts/run_enpo.sh --num_iterations 1 --num_prompts 128 \
  --m_train_per_iter 128 --output_dir outputs/enpo_small
```

To change GPU count, set both the worker count and generation parallelism.
Check that your model and batch sizes fit the devices you select.

```bash
LLM_NUM_PROCESSES=2 CUDA_VISIBLE_DEVICES=0,1 \
  bash scripts/run_inpo.sh --vllm_tp_size 2 --output_dir outputs/inpo_2gpu
```

W&B logging defaults to disabled. Export the [optional settings](.env.example)
from your shell to change interpreter paths or offline behavior. Run
`python -m runners.enpo --help` to see all options, or replace `enpo`
with `inpo`, `xpo` or `baseline`.

## CPU checks

```bash
python -m unittest discover -s tests -v
for script in scripts/*.sh; do bash -n "$script"; done
```

These tests cover recipe arguments, training control flow, losses and the
reported tables. A fresh GPU installation and end-to-end training run of
this release remain unverified. Model and dataset licenses apply separately.
No project license has been selected.
