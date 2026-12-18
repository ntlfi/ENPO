# Exploratory Preference Optimization (XPO)

The batch XPO implementation draws responses from the current policy and
a frozen reference. It retains one response from each source per selected
prompt and trains on the accumulated pairs from all iterations.

## Run

From the repository root, choose a [CPU demo](../TRAINING.md#cpu-demo)
or a [GPU run](../TRAINING.md#setup).

```bash
python train.py xpo --demo
python train.py xpo --model llama --gpus 8
python train.py xpo --model qwen3 --gpus 8
```

## One iteration

1. For each of 20,000 fresh prompts in a GPU round, the [runner](../runners/xpo.py)
   draws eight responses from $\pi_t$ and eight from $\pi_{\mathrm{ref}}$.
   The pools use separate seeds, even in round one when the models coincide.
2. The [scorer](../workers/score_xpo.py) evaluates all 16 responses. Among
   pairs containing one response from each pool, select the largest absolute
   reward gap. Drop zero gaps and retain the top 70% by gap.
3. Store the higher-scoring response $w$ and lower-scoring response $l$.
   The flag `ref_is_chosen` identifies which one came from the reference
   pool. Call that response $\tilde y$.
4. Cache both reference log probabilities. Append this round's pairs to
   the buffer and train from $\pi_t$ on the entire buffer using this
   round's coefficient $\alpha_t$.

## Objective

Write $\Delta_q=\log q(w\mid x)-\log q(l\mid x)$ for prompt $x$. The
[trainer](../workers/train_xpo.py) minimizes the mean of the per-pair loss

$$
\ell_t(\pi)=-\log\sigma\left(\beta
(\Delta_\pi-\Delta_{\pi_{\mathrm{ref}}})\right)
-\alpha_t\log\pi(\tilde y\mid x).
$$

The GPU presets use `--beta 0.05` and `--alpha-schedule 1e-5,5e-6,0`.
Shorter runs use the corresponding prefix. For longer runs, supply one
coefficient per iteration. When $\alpha_t=0$, the sampling rule and the
accumulated buffer stay in effect.

**Reproduction note.** The recorded experiments use the minus sign shown
above. Xie et al. use $+\alpha_t\log\pi(\tilde y\mid x)$ in the minimized
loss. With positive $\alpha_t$, the released term encourages higher
likelihood for the reference response, even when it lost the comparison.

## Checkpoints

Each `iterN/` is a policy checkpoint. The runner reports the last iterate
without selecting a checkpoint on validation data. The default Llama run
ends at `outputs/llama/xpo/seed2/iter3/`.

**Reference** — Xie et al., [Exploratory Preference Optimization: Harnessing Implicit Q\*-Approximation for Sample-Efficient RLHF](https://arxiv.org/abs/2405.21046) (2024).
