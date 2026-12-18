# Optimistic Nash Policy Optimization (ONPO)

[Pseudocode](#pseudocode) · [Paper comparison](#comparison-with-the-paper) · [Hyperparameters](#hyperparameters) · [Run](#run)

Optimistic Nash Policy Optimization (ONPO) performs two online mirror descent
updates using the same preference pairs. The sampling policy $\pi_t$
generates the data. The auxiliary policy $q_t$ provides the starting point
for the first update. Its successor $q_{t+1}$ provides the starting point
for the second update, which produces the next sampling policy.

## Pseudocode

**Same two updates, different pair selection.** The paper's experiments
run a pairwise tournament. The released presets rank eight responses by
Skywork score and filter pairs by reward gap.

```text
Input :  initial policy π_ref, prompt stream X, reward model R,
         iterations T, prompts per iteration n, responses per prompt K,
         retained fraction ρ, step size η
Output:  sampling policy π_{T+1}

Define Δ_p(x,w,l) = log p(w|x) − log p(l|x) for any policy p.
Write w = y_a and l = y_b for the selected winner and loser.

 1:  π_1 ← π_ref,  q_1 ← π_ref
 2:  for t = 1,…,T do
 3:      D_t ← ∅
 4:      for x in the next n prompts from X do
 5:          y_1, …, y_K ∼ π_t(·|x)
 6:          s_i ← R(x,y_i) for i = 1,…,K                 ▷ scalar ranking
 7:          a ← argmax_i s_i,  b ← argmin_i s_i
 8:          if s_a = s_b then continue
 9:          append (x, y_a, y_b, s_a − s_b) to D_t
10:      end for
11:      if D_t is empty then stop with an error
12:      if ρ < 1, keep the top max(1, round(ρ · |D_t|)) rows by gap in D_t
13:      drop the gap column                                   ▷ selection only
14:      L_t(p; q) ← mean over D_t of (Δ_p − Δ_q − η/2)²
15:      cache log q_t(w|x) and log q_t(l|x) for D_t
16:      q_{t+1} ← train a copy of q_t with L_t(p; q_t)
17:      cache log q_{t+1}(w|x) and log q_{t+1}(l|x) for the same D_t
18:      π_{t+1} ← train a copy of q_{t+1} with L_t(p; q_{t+1})
19:  end for
20:  return π_{T+1}
```

## Comparison with the paper

In [Zhang et al., Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/eab6ea376caf12d786adbb0a090fb842-Paper-Conference.pdf#page=6),
$q_t$ is written as $\pi'_t$. The two targets, frozen anchors, reuse of
pairs and final sampling policy agree. The paper indexes the final
policy by $T$ after $T-1$ updates. Here `--iterations` counts complete
rounds, so the last sampling policy is $\pi_{T+1}$. Each optimization
starts from its own anchor in this implementation.

[Section 5.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/eab6ea376caf12d786adbb0a090fb842-Paper-Conference.pdf#page=8)
compares eight candidates pairwise. Here the scorer takes the two
extreme scalar scores and keeps the 70% of non-tied pairs with the
largest gaps. [Appendix D](https://proceedings.neurips.cc/paper_files/paper/2025/file/eab6ea376caf12d786adbb0a090fb842-Paper-Conference.pdf#page=16)
sets $\eta=100$, peak learning rate `5e-7` and 3% warmup. It uses five
Llama-3-SFT rounds with two auxiliary epochs and one policy epoch, or
three Mistral rounds with one and two epochs respectively. The released
presets use $\eta=1066.6667$ and three rounds of one epoch per update.

## Objective

For each prompt $x$, the [scorer](../../workers/score.py) selects the
highest-scoring response $w$ and the lowest-scoring response $l$. For
policy $p$, define $\Delta_p=\log p(w\mid x)-\log p(l\mid x)$.
Given frozen anchor $q$, the [trainer](../../workers/train_baseline.py)
minimizes the [squared loss](../../workers/baseline_losses.py)

$$
L_t(p;q)=\mathbb E_{(x,w,l)\sim D_t}
\left[\left(\Delta_p-\Delta_q-\frac{\eta}{2}\right)^2\right].
$$

Both updates target an increase of $\eta/2$ in the winner's log odds
relative to their respective anchors. The [runner](../../runners/baseline.py)
uses a fresh trainable copy of each anchor and caches its log probabilities
before fitting that copy. The second update reuses the same pairs, so it
requires no additional generations or reward scores.

The [log probability calculation](../../workers/precompute_logp.py) sums
log probabilities over retained response tokens, including EOS when
present. It excludes prompt and padding tokens.

| Update | Initialization and frozen anchor | Output | Used for |
| --- | --- | --- | --- |
| Auxiliary | $q_t$ | $q_{t+1}$ in `aux/` | Current policy update and next auxiliary update |
| Policy | $q_{t+1}$ | $\pi_{t+1}$ in `policy/` | Next round's generation |

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$ | Policy that generates the responses in iteration $t$ |
| $R(x,y)$ | Reward assigned to response $y$ for prompt $x$ |
| $w,l$ | Highest- and lowest-scoring responses in a pool |
| $D_t$ | Pairs retained in iteration $t$ after filtering by score gap |
| $q_t$ | Auxiliary policy at the start of iteration $t$ |
| $\Delta_p$ | Log probability gap between $w$ and $l$ under policy $p$ |

## Hyperparameters

The default [GPU presets](../../train.py) use fresh UltraFeedback prompts and
the Skywork reward model. The CPU demo uses small local models and a
separate configuration.

| Parameter | Option | Llama-3-8B-Instruct | Qwen3-8B |
| --- | --- | --- | --- |
| Iterations $T$ | `--iterations` | 3 | 3 |
| Fresh prompts $n$ | `--prompts` | 20,000 | 20,000 |
| Responses per prompt $K$ | `--n-completions` | 8 | 8 |
| Retained fraction $\rho$ | `--margin-keep-pct` | 0.7 | 0.7 |
| Step size $\eta$ | `--eta` | 1066.6667 | 1066.6667 |
| Temperature | `--temperature` | 0.7 | 0.7 |
| Top-p | `--top-p` | 0.9 | 0.9 |
| Input token limit | `--max-input-tokens` | 1,024 | 1,024 |
| New token limit | `--max-new-tokens` | 512 | 1,024 |
| Training token limit | `--max-length` | 1,024 | 2,048 |
| Epochs per update | `--num-train-epochs` | 1 | 1 |
| Learning rate | `--learning-rate` | `1e-6` | `1e-6` |
| Per-GPU batch size | `--per-device-train-batch-size` | 2 | 2 |
| Gradient accumulation steps | `--gradient-accumulation-steps` | 8 | 8 |
| Seed | `--seed` | 2 | 2 |
| Learning rate schedule | `--lr-scheduler-type` | `cosine` | `cosine` |
| Warmup fraction | `--warmup-ratio` | 0.1 | 0.1 |

With eight GPUs, each optimizer step uses a global batch of 128 pairs
(2 per GPU × 8 accumulation steps × 8 GPUs).

## Run

From the repository root, choose a [CPU demo](../../TRAINING.md#cpu-demo)
or a [GPU run](../../TRAINING.md#setup).

```bash
python train.py onpo --demo
python train.py onpo --model llama --gpus 8
python train.py onpo --model qwen3 --gpus 8
```

`--eta` takes the step size directly. The default `1066.6667` corresponds
to inverse step size `9.375e-4` in the [matched comparison](../../results/README.md#step-size-sweep).
To run the sweep and the additional setting of 100, use separate outputs.

```bash
for step in 133.3333 266.6667 533.3333 1066.6667 100; do
    python train.py onpo --model llama --gpus 8 --eta "$step" --output "outputs/onpo_$step"
done
```

## Checkpoints

Keep both checkpoints to resume training. The default three-round Llama
run saves the final sampling policy in `outputs/llama/onpo/seed2/iter3/policy/`
and the auxiliary model in the adjacent `aux/` directory.

## References

- Zhang et al., [Improving LLM General Preference Alignment via Optimistic Online Mirror Descent](https://arxiv.org/abs/2502.16852) (2025).
