# Iterative DPO, ONPO and SPPO

Run these commands from the repository root after [GPU setup](../TRAINING.md#setup).
Each starts a seed-2 Llama-3-8B-Instruct run. Add `--dry-run` to preview
the settings or use `--model qwen3` for Qwen. To try a
[CPU demo](../TRAINING.md#cpu-demo), run `python train.py onpo --demo`.

```bash
python train.py iterative_dpo --model llama --gpus 8
python train.py onpo --model llama --gpus 8
python train.py sppo --model llama --gpus 8
```

Each round starts with 20,000 fresh UltraFeedback prompts. The policy generates
eight responses per prompt at temperature 0.7 and top-p 0.9. Skywork scores all
eight. We pair the highest and lowest scores, omit ties and keep the 70% of
pairs with the largest margins. Each update uses one epoch at learning rate
`1e-6`, with global batch size 128 on eight GPUs. ONPO makes two updates per
round on the same pairs.

| Recipe | Parameter | Frozen anchor for each update | Final checkpoint |
| --- | --- | --- | --- |
| `iterative_dpo` | β = 0.05 | Initial model throughout training | `outputs/llama/iterative_dpo/seed2/iter3/` |
| `onpo` | η = 1066.6667 | Previous auxiliary policy, then the updated auxiliary policy | `outputs/llama/onpo/seed2/iter3/policy/` |
| `sppo` | η = 1000 | Current sampling policy | `outputs/llama/sppo/seed2/iter3/` |

The [runner](../runners/baseline.py) caches generations, pairs, anchor log
probabilities and checkpoints. Repeat the same command with `--resume` to
reuse completed stages. Use a fresh `--output` when changing any settings.
For longer runs, `--prompt-wrap-period 3` cycles through the first three
prompt slices with fresh responses each time.

## Update rules

Write $d(y)=\log\pi(y\mid x)-\log\pi_{\mathrm{anchor}}(y\mid x)$ for the
trainable policy's log ratio. Let $w$ and $l$ denote the chosen and rejected
responses.

- **Iterative DPO** minimizes $-\log\sigma(\beta(d(w)-d(l)))$ on the
  current round's pairs only. The policy starts each round at the previous
  checkpoint, and the reference stays fixed.
- **ONPO** minimizes $(d(w)-d(l)-\eta/2)^2$ twice, each time starting from
  its anchor. The next round samples from the second update and retains the
  first update as the next auxiliary policy.
- **SPPO** minimizes $\sum_{y\in\{w,l\}}(d(y)-\eta(\hat p(y)-1/2))^2$.
  Each win rate $\hat p(y)$ averages $\sigma(s(y)-s(y_j))$ over all
  candidates $j$, including the self-comparison with probability 0.5.

See [per-pair calculations](../workers/baseline_losses.py) and
[training code](../workers/train_baseline.py). ONPO takes the step size
directly. DENPO and INPO take its reciprocal in the `--eta` argument. The
default ONPO recipe matches DENPO at `--eta 9.375e-4`. To sweep matched step
sizes and also run ONPO at its original setting of 100, use separate outputs.

```bash
for step in 133.3333 266.6667 533.3333 1066.6667 100; do
    python train.py onpo --model llama --gpus 8 --eta "$step" --output "outputs/onpo_$step"
done
```

## Optional SPPO comparison with PairRM

The optional `sppo --oracle pairrm` recipe follows the [SPPO reference implementation](https://github.com/uclaml/SPPO)
more closely. It uses `llm-blender/PairRM`, five samples, no margin filter,
RMSprop at `5e-7`, linear decay with 10% warmup and global batch size 64.
The training prompts, trainer and sum of the two squared residuals remain
shared with the experiments above. Changes in the oracle, sampling and
optimizer all affect this comparison.

PairRM requires CUDA. Install the [PairRM dependencies](../requirements/requirements-llm_pairrm.txt)
in their own environment and keep `llm_train` active.

```bash
conda create -n llm_pairrm python=3.11 -y
conda run -n llm_pairrm python -m pip install -r requirements/requirements-llm_pairrm.txt
export LLM_PAIRRM_PYTHON="$(conda run -n llm_pairrm python -c 'import sys; print(sys.executable)')"
python train.py sppo --model llama --gpus 8 --oracle pairrm
```

For Llama this recipe generates up to 2,048 tokens and trains on sequences
of length at most 1,024. On long pairs, it first retains the last 512
prompt tokens and then shortens the responses if necessary. As with the
other Qwen3-8B runs, the Qwen variant uses generation and training limits
of 1,024 and 2,048 tokens, respectively.

```bash
python train.py sppo --model qwen3 --gpus 8 --oracle pairrm
```
