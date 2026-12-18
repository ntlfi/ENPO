# Training with DENPO and the baselines

[CPU demo](#cpu-demo) · [GPU setup](#setup) · [Run DENPO](#run-denpo) · [Baselines](#baselines) · [Ablations](#ablations) · [Custom runs](#custom-runs)

From the repository root, preview a recipe with `--dry-run`. It prints the
settings as JSON and needs only Python.

```bash
python train.py denpo --model qwen3 --gpus 8 --output outputs/qwen-test --dry-run
```

## CPU demo

Use Python 3.11 in a fresh virtual environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/requirements-cpu.txt
python train.py denpo --demo
```

The demo checks the full pipeline offline with eight prompts and two tiny,
randomly initialized models serving as policy and judge. It generates and
scores responses, updates weights for one iteration and saves checkpoints
in `outputs/demo/denpo/seed2/iter1/`.

Replace `denpo` with `inpo`, `xpo`, `iterative_dpo`, `onpo` or `sppo` to try
another method. For your own models on CPU, use [`--gpus 0`](#custom-runs).

## Setup

Use Linux, Conda and an NVIDIA driver compatible with the
[CUDA builds](requirements/README.md) for GPU training.

```bash
conda create -n llm_train python=3.11 -y
conda run -n llm_train python -m pip install 'torch==2.11.0+cu126' \
  --index-url https://download.pytorch.org/whl/cu126
conda run -n llm_train python -m pip install -r requirements/requirements-llm_train.txt
conda activate llm_train
```

GPU generation defaults to vLLM. Install it separately and keep `llm_train`
active. To generate on a single device with `--backend transformers`, skip
this block.

```bash
conda create -n llm_vllm python=3.11 -y
conda run -n llm_vllm python -m pip install -r requirements/requirements-llm_vllm.txt
export LLM_VLLM_PYTHON="$(conda run -n llm_vllm python -c 'import sys; print(sys.executable)')"
```

For Llama, obtain access to `meta-llama/Meta-Llama-3-8B-Instruct` and sign
in with `hf auth login` or set `HF_TOKEN`. Qwen uses `Qwen/Qwen3-8B` with
thinking disabled. Both use `HuggingFaceH4/ultrafeedback_binarized` and
`Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M`.

## Run DENPO

The paper used eight H100 GPUs and three iterations of 20,000 prompts.
Choose one run below. Both use seed 2 and inverse step size `9.375e-4`.

```bash
python train.py denpo --model llama --gpus 8
python train.py denpo --model qwen3 --gpus 8
```

| Model | Candidates per side | Explorer update starts from | Output directory |
| --- | ---: | --- | --- |
| Llama | 2 | Previous explorer | `outputs/llama/denpo/seed2/` |
| Qwen3 | 1 | Learner before its update | `outputs/qwen3/denpo/seed2/` |

The [learner update](algos/enpo_implementation.md) uses one sampled pair per
prompt. Each `iterN/` directory contains the learner in `policy/` and the
explorer in `adversary/`.

Repeat the original command with **`--resume`** to reuse completed stages.
Settings must match `run.json`. Choose a fresh `--output` for new settings.

Corrected sampling seeds, tokenization, truncation and FP32 scalar targets
can change training trajectories and scores relative to the
[reported runs](results/README.md).

## Baselines

Each command starts a separate run. Switch to `--model qwen3` for Qwen.

```bash
python train.py inpo --model llama --gpus 8
python train.py xpo --model llama --gpus 8
python train.py iterative_dpo --model llama --gpus 8
python train.py onpo --model llama --gpus 8
python train.py sppo --model llama --gpus 8
```

- DENPO and INPO take the inverse step size as `--eta`. ONPO and SPPO
  take the step size directly. See the [matched settings](results/README.md#step-size-sweep)
  and [baseline guide](algos/baselines.md) for details, including optional PairRM scoring.
- [XPO](algos/specs/xpo.md) uses `−α log π` in the minimized loss, as in the
  recorded runs. The reference specification uses `+α log π`.

## Ablations

Compare the full Llama run above with the [three other variants](results/README.md#llama-ablations).
Each uses one candidate per side. `--no-explorer` draws both responses
from the learner and skips Step B. `--alpha 0` removes the SFT term.

```bash
python train.py denpo --model llama --gpus 8 --n-pair 1 --no-explorer \
  --output outputs/ablation/sft-only
python train.py denpo --model llama --gpus 8 --n-pair 1 --alpha 0 \
  --stepb-init policy --output outputs/ablation/explorer-only
python train.py denpo --model llama --gpus 8 --n-pair 1 --alpha 0 \
  --no-explorer --output outputs/ablation/neither
```

Measure [explorer wins and response overlap](algos/explorer_coverage.md)
after iteration 2 of the full Llama run.

```bash
python scripts/explorer_coverage_stats.py outputs/llama/denpo/seed2/iter2/d_t_full
```

## Custom runs

Use a Hugging Face model ID or local checkpoint with a chat template.
For CPU training, supply a small policy and scalar reward model.

```bash
python train.py denpo --model ./policy --judge-model ./judge --gpus 0 \
  --dataset-name ./prompts --prompts 8 --iterations 1 --output outputs/local
```

For this example, put eight rows in `prompts/train.jsonl`, one per line.
**Use one schema per file.** The simplest is plain text in `prompt`.

```json
{"prompt":"Describe a river."}
```

For chat data, use a list of `role` and `content` messages in `prompt`
without a final assistant reply, or in `chosen` with that reply. The
[loader](src/prompts.py) strips the reply from `chosen` and reads
`train_prefs` when available, otherwise `train`.

- `--gpus N` sets the worker count and default vLLM tensor parallelism.
  `--gpus 0` uses Transformers and runs all stages on CPU.
- See `python train.py denpo --help` for advanced options and
  [.env.example](.env.example) for interpreter overrides and offline settings.
- The [legacy launchers](scripts/) have their own defaults.
  `DRY_RUN=1 bash scripts/run_enpo.sh` previews Llama with inverse step
  size `7.5e-3` and one candidate per side.

## CPU checks

In the CPU or training environment, run the unit tests and a one-step
optimizer and checkpoint check for each trainer.

```bash
python -m unittest discover -s tests -v
python tests/smoke_training.py
for script in scripts/*.sh; do bash -n "$script"; done
```

A fresh GPU installation and full GPU training run remain unverified.
Model and dataset licenses apply separately. No project license has been selected.
