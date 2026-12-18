# Iterative Nash Policy Optimization (INPO)

INPO trains by self-play. The policy generates both sides of each
comparison. Its update uses the initial model as a fixed reference and
the policy at the start of the round as a second anchor.

## Run

From the repository root, choose a [CPU demo](../TRAINING.md#cpu-demo)
or a [GPU run](../TRAINING.md#setup).

```bash
python train.py inpo --demo
python train.py inpo --model llama --gpus 8
python train.py inpo --model qwen3 --gpus 8
```

## One iteration

1. The [runner](../runners/inpo.py) draws eight responses per prompt from
   $\pi_t$ on 20,000 fresh prompts in each GPU round.
2. [Skywork scoring](../workers/score.py) pairs the highest-scoring response
   $w$ with the lowest-scoring response $l$. Discard all-tied prompts and
   retain the 70% of pairs with the largest score gaps.
3. [Cache](../workers/precompute_logp.py) the log probabilities of $w$ and $l$
   under both $\pi_{\mathrm{ref}}$ and $\pi_t$. In round one these models
   coincide, so the runner computes the values once.
4. Train a copy of $\pi_t$ on this round's pairs. The cached probabilities
   stay fixed throughout the update.

## Objective

For prompt $x$, write $\Delta_q=\log q(w\mid x)-\log q(l\mid x)$. Let $a$
be the inverse step size (`--eta`) and $\tau$ the KL coefficient (`--tau`),
with $0<\tau<a$. The [trainer](../workers/train_inpo.py) minimizes the
mean squared error

$$
L_t(\pi)=\mathbb E\left[
\left(\Delta_\pi-\frac{\tau}{a}\Delta_{\pi_{\mathrm{ref}}}
-\left(1-\frac{\tau}{a}\right)\Delta_{\pi_t}
-\frac{1}{2a}\right)^2\right].
$$

This is a sampled online mirror descent update for the regularized
preference game. The target increases the winner's log odds by $1/(2a)$
relative to a weighted average of the two anchors' log odds. The reward
gap determines which pairs survive filtering. The update uses only the
ordering within each retained pair.

The GPU presets use `--eta 9.375e-4 --tau 6.25e-4` for the matched comparison.
For the best reported Llama setting in the [step-size sweep](../results/README.md#llama-step-sizes-at-iteration-3),
run

```bash
python train.py inpo --model llama --gpus 8 --eta 7.5e-3 --tau 2.5e-3 --output outputs/inpo_1x
```

## Checkpoints

Each `iterN/` is a policy checkpoint. The default three-round Llama run
ends at `outputs/llama/inpo/seed2/iter3/`.

**Reference** — Zhang et al., [Iterative Nash Policy Optimization: Aligning LLMs with General Preferences via No-Regret Learning](https://arxiv.org/abs/2407.00617) (2024).
