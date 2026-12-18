# Direct ENPO (DENPO)

DENPO trains a **learner** and an **explorer**. Each round,
the learner trains on one response from each policy per prompt. The
explorer then learns to favor responses whose probability increased
during the learner's update. It supplies the second response in the
next round. Both policies start from the same frozen reference model.

## Run

From the repository root, choose a [CPU demo](../TRAINING.md#cpu-demo)
or a [GPU run](../TRAINING.md#setup).

```bash
python train.py denpo --demo
python train.py denpo --model llama --gpus 8
python train.py denpo --model qwen3 --gpus 8
```

The GPU presets use three iterations of 20,000 fresh prompts. Each prompt
contributes one pair. The [runner](../runners/enpo.py) selects one response
uniformly from each pool before scoring. `enpo` is an alias for `denpo`.

| Preset | Candidates per policy (`--n-pair`) | Explorer initialization (`--stepb-init`) |
| --- | ---: | --- |
| Llama | 2 | Previous explorer (`adversary`) |
| Qwen3 | 1 | Pre-update learner (`policy`) |

## Step A. Update the learner

For prompt $x$, draw $y$ from the learner $\pi_t$ and $y'$ from the explorer
$\hat\pi_t$. The columns `chosen` and `rejected` record these sources in
that order. Either response can score higher.

Draw four additional responses $z_1,\ldots,z_4$ from $\pi_t$ (`--n-z 4`).
The [judge](../workers/score_enpo.py) scores all six responses. For each
$u\in\{y,y'\}$, its label is the fraction of those same four responses
that it strictly beats. Ties contribute zero.

$$
I(u)=\frac{1}{4}\sum_{j=1}^4 \mathbf{1}\{R(x,u)>R(x,z_j)\}.
$$

Write $\Delta_q=\log q(y\mid x)-\log q(y'\mid x)$. Let $a$ be the inverse
step size (`--eta 9.375e-4`) and $\tau$ the KL coefficient (`--tau 6.25e-4`).
For each response, the [log probability](../workers/precompute_logp.py)
sums over response tokens, including EOS when present after truncation.
Define the adjusted log probability gap

$$
h_t(\pi)=\Delta_\pi-\frac{\tau}{a}\Delta_{\pi_{\mathrm{ref}}}
-\left(1-\frac{\tau}{a}\right)\Delta_{\pi_t}.
$$

Starting from $\pi_t$, the [learner trainer](../workers/train_enpo_step_a.py)
minimizes the following loss.

$$
L_A(\pi)=\mathbb E\left[\left(h_t(\pi)-\frac{I(y)-I(y')}{a}\right)^2\right]
-\alpha\,\mathbb E_{(x,u)\sim D'_t}\left[\log\pi(u\mid x)\right].
$$

The supervised fine-tuning (SFT) term (`--alpha 0.001`) uses the learner's current
prompt–response pairs $D'_t$. The default uses only fresh pairs for the
squared loss. With `--buffer`, the runner samples pairs from all rounds
and recomputes their labels against the current learner. The SFT samples
still come from this round. `--m-train-per-iter` sets the number of pairs
and defaults to the prompt count. Sampling uses replacement if necessary.

## Step B. Update the explorer

Before updating the learner, draw a separate pool of two responses per
prompt from $\pi_t$ (`--n-completions 2`). Once $\pi_{t+1}$ is available,
rank those responses by the change in log probability

$$
r(x,z)=s\left[\log\pi_{t+1}(z\mid x)-\log\pi_t(z\mid x)\right].
$$

With `--s-sign 1`, the response with the largest log ratio wins. Setting the sign to $-1$
reverses the ranking. The runner pairs the highest and lowest scores,
skipping incomplete pools and all-tied scores. This step requires an even
pool size of at least two and uses no reward-model calls.

For this new pair, let $\Delta_q$ be the log probability of the winner
minus that of the loser under $q$. Only the ordering of the scores enters
the update. The [explorer trainer](../workers/train_enpo_step_b.py)
uses a sigmoid preference loss with `--beta 0.05` and the **pre-update
learner** as its reference for both initializations.

$$
L_B(\hat\pi)=-\mathbb E\left[\log\sigma\left(
\beta(\Delta_{\hat\pi}-\Delta_{\pi_t})\right)\right].
$$

## Checkpoints and ablations

Each `iterN/` directory contains the updated learner in `policy/` and the
updated explorer in `adversary/`. For the Llama command the final learner
is `outputs/llama/denpo/seed2/iter3/policy/`. The runner reports the last
learner checkpoint and saves every iteration separately.

- `--no-explorer` draws both responses independently from the learner and
  skips Step B. Only the learner checkpoint is saved.
- `--alpha 0` removes the SFT term. The two switches can be combined.

See the [ablation commands](../TRAINING.md#ablations), [measured results](../results/README.md#llama-ablations)
and [explorer diagnostics](../results/explorer_coverage.md).

**Reference** — Nan et al., [Efficient Exploration for Iterative Nash Preference Optimization](https://openreview.net/forum?id=MkGCt28yKg) (ICLR 2027).
