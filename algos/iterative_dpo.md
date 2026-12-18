# Iterative Direct Preference Optimization (Iterative DPO)

Each round generates new preference pairs with the latest policy. Training
continues from that policy, while the initial model remains the reference
for every update.

## Run

From the repository root, choose a [CPU demo](../TRAINING.md#cpu-demo)
or a [GPU run](../TRAINING.md#setup).

```bash
python train.py iterative_dpo --demo
python train.py iterative_dpo --model llama --gpus 8
python train.py iterative_dpo --model qwen3 --gpus 8
```

## One iteration

1. The [runner](../runners/baseline.py) draws eight responses per prompt
   from the current policy $\pi_t$ on 20,000 fresh prompts in each GPU round.
2. [Skywork scoring](../workers/score.py) pairs the highest-scoring response
   $w$ with the lowest-scoring response $l$. Discard all-tied prompts and
   retain the 70% of pairs with the largest score gaps.
3. Cache the log probabilities of both responses under the initial model
   $\pi_{\mathrm{ref}}$. Train a copy of $\pi_t$ for one epoch on this
   round's pairs, then use the resulting checkpoint for generation in
   the next round.

## Objective

For a prompt $x$, define the log probability gap under policy $q$ as
$\Delta_q=\log q(w\mid x)-\log q(l\mid x)$. The
[trainer](../workers/train_baseline.py) minimizes the mean of the
[per-pair loss](../workers/baseline_losses.py)

$$
\ell(\pi)=-\log\sigma\left(\beta
(\Delta_\pi-\Delta_{\pi_{\mathrm{ref}}})\right).
$$

Here $\sigma$ is the logistic sigmoid and `--beta` defaults to `0.05`.
Increasing the winner's log odds relative to the frozen reference reduces
the loss. Only the selected responses and their ordering enter the update.

## Checkpoints

Each `iterN/` is a policy checkpoint. The default three-round Llama run
ends at `outputs/llama/iterative_dpo/seed2/iter3/`.

**DPO objective** — Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (2023).
