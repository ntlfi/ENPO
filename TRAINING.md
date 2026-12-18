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

The six Skywork presets run three iterations of 20,000 fresh prompts each.
They sample at temperature 0.7 and top-p 0.9. Each update runs for one epoch
at learning rate `1e-6` with a global batch size of 128 on eight GPUs.

## Run DENPO

The paper used eight H100 GPUs. Choose one run below. Both use seed 2
and inverse step size `9.375e-4`.

```bash
python train.py denpo --model llama --gpus 8
python train.py denpo --model qwen3 --gpus 8
```

| Model | Candidates per side | Explorer update starts from | Output directory |
| --- | ---: | --- | --- |
| Llama | 2 | Previous explorer | `outputs/llama/denpo/seed2/` |
| Qwen3 | 1 | Learner before its update | `outputs/qwen3/denpo/seed2/` |

The [DENPO learner update](algos/specs/enpo.md#step-a-update-the-learner) uses one sampled pair per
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

| Method | How the policy updates | Policy checkpoint |
| --- | --- | --- |
| [INPO](algos/specs/inpo.md) | Fits a log probability gap relative to the initial and current policies | `iterN/` |
| [XPO](algos/specs/xpo.md) | Trains on accumulated pairs from the current and reference policies | `iterN/` |
| [Iterative DPO](algos/specs/iterative_dpo.md) | Fits fresh pairs with a fixed reference | `iterN/` |
| [ONPO](algos/specs/onpo.md) | Updates the auxiliary model, then the sampling policy on the same pairs | `iterN/policy/` |
| [SPPO](algos/specs/sppo.md) | Fits a win-rate target for each response in the pair | `iterN/` |

- Keep ONPO’s `iterN/aux/` alongside `iterN/policy/` to resume training.
- DENPO and INPO take the inverse step size as `--eta`. ONPO and SPPO
  take the step size directly. See the [matched settings](results/README.md#step-size-sweep).
- [XPO](algos/specs/xpo.md#objective) uses `−α log π` in the minimized loss, as in the
  recorded runs. The reference specification uses `+α log π`.
- SPPO uses Skywork by default. Its [PairRM recipe](algos/specs/sppo.md#optional-pairrm-scoring)
  also changes the sampling budget and optimizer.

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

Measure [explorer wins and response overlap](results/explorer_coverage.md)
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
