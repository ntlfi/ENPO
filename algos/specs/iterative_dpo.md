# Iterative Direct Preference Optimization (Iterative DPO)

[Pseudocode](#pseudocode) · [Hyperparameters](#hyperparameters) · [Run](#run)

Iterative DPO alternates between collecting preference pairs and fitting
the policy to those pairs. The sampling policy $\pi_t$ changes after each
iteration. The initial model $\pi_{\mathrm{ref}}$ remains the reference in
every loss. Each update starts from $\pi_t$ and uses only the current
iteration's data.

## Pseudocode

```text
────────────────────────────────────────────────────────────────────────
Input :  reference policy π_ref, prompt stream X, reward model R,
         iterations T, prompts per iteration n, responses per prompt K,
         retained fraction ρ, DPO coefficient β
Output:  trained policy π_{T+1}

Define Δ_q(x,w,l) = log q(w|x) − log q(l|x) for any policy q.
────────────────────────────────────────────────────────────────────────
 1:  π_1 ← π_ref
 2:  for t = 1, …, T do
 3:      D_t ← empty list
 4:      for x in the next n prompts from X do
 5:          y_1, …, y_K ∼ π_t(·|x)
 6:          s_i ← R(x,y_i) for i = 1, …, K
 7:          a ← argmax_i s_i,  b ← argmin_i s_i
 8:          if s_a = s_b then continue
 9:          append (x, y_a, y_b, s_a − s_b) to D_t
10:      end for
11:      retain the fraction ρ of D_t with the largest score gaps
12:      cache log π_ref(w|x) and log π_ref(l|x) for each pair in D_t
13:      L_t(π) ← mean over D_t of −log σ(β · (Δ_π − Δ_{π_ref}))
14:      π_{t+1} ← minimize L_t starting from a copy of π_t
15:  end for
16:  return π_{T+1}
────────────────────────────────────────────────────────────────────────
```

## Objective

For a prompt $x$, let $w$ and $l$ be the highest- and lowest-scoring
responses, respectively. Write $\sigma(z)=1/(1+e^{-z})$ and
$\Delta_q=\log q(w\mid x)-\log q(l\mid x)$ for any policy $q$.
The [trainer](../../workers/train_baseline.py) minimizes the empirical mean of
the [DPO loss](../../workers/baseline_losses.py)

$$
L_t(\pi)=-\mathbb E_{(x,w,l)\sim D_t}
\left[\log\sigma\left(\beta\bigl(\Delta_\pi
-\Delta_{\pi_{\mathrm{ref}}}\bigr)\right)\right].
$$

Increasing the winner's log odds relative to the reference reduces the
loss. The [scorer](../../workers/score.py) uses the reward gap to select pairs.
Each retained pair has equal weight. The [runner](../../runners/baseline.py)
caches the two reference log probabilities separately and computes their
difference during training.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$ | Policy that generates the responses in iteration $t$ |
| $R(x,y)$ | Reward assigned to response $y$ for prompt $x$ |
| $w,l$ | Highest- and lowest-scoring responses in a pool |
| $D_t$ | Pairs retained in iteration $t$ after filtering by score gap |
| $\pi_{\mathrm{ref}}$ | Initial policy, frozen throughout training |
| $\Delta_q$ | Log probability gap between $w$ and $l$ under policy $q$ |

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
| DPO coefficient $\beta$ | `--beta` | 0.05 | 0.05 |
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
python train.py iterative_dpo --demo
python train.py iterative_dpo --model llama --gpus 8
python train.py iterative_dpo --model qwen3 --gpus 8
```

## Checkpoints

Each `iterN/` is a policy checkpoint. The default three-round Llama run
ends at `outputs/llama/iterative_dpo/seed2/iter3/`.

## References

- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (2023).
