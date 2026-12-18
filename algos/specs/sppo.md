# Self-Play Preference Optimization (SPPO)

[Pseudocode](#pseudocode) · [Hyperparameters](#hyperparameters) · [Run](#run)

Self-Play Preference Optimization (SPPO) estimates how often each sampled
response would win against responses from the current policy $\pi_t$.
For each retained prompt, the highest- and lowest-scoring responses each
receive a training target determined by their estimated win rates against
the full pool.

## Pseudocode

```text
────────────────────────────────────────────────────────────────────────
Input :  initial policy π_ref, prompt stream X, reward model R,
         iterations T, prompts per iteration n, responses per prompt K,
         retained fraction ρ, step size η
Output:  trained policy π_{T+1}

Define d_t(π,x,y) = log π(y|x) − log π_t(y|x).
────────────────────────────────────────────────────────────────────────
 1:  π_1 ← π_ref
 2:  for t = 1, …, T do
 3:      D_t ← empty list
 4:      for x in the next n prompts from X do
 5:          y_1, …, y_K ∼ π_t(·|x)
 6:          s_i ← R(x,y_i) for i = 1, …, K
 7:          a ← argmax_i s_i,  b ← argmin_i s_i
 8:          if s_a = s_b then continue
 9:          for i in {a,b} do
10:              p̂(y_i) ← (1/K) Σ_{j=1}^K σ(s_i − s_j)
11:          end for
12:          append (x, y_a, y_b, p̂(y_a), p̂(y_b), s_a − s_b) to D_t
13:      end for
14:      retain the fraction ρ of D_t with the largest score gaps
15:      cache log π_t(y|x) for both responses of every retained pair
16:      L_t(π) ← mean over D_t of
                 Σ_{y ∈ {w,l}} (d_t(π,x,y) − η · (p̂(y) − 1/2))²
17:      π_{t+1} ← minimize L_t starting from a copy of π_t
18:  end for
19:  return π_{T+1}
────────────────────────────────────────────────────────────────────────
```

## Objective

For prompt $x$, let $s_i=R(x,y_i)$ be the [score](../../workers/score.py)
of response $y_i$, and let $\sigma(z)=1/(1+e^{-z})$. The
[win-rate estimator](../../workers/baseline_losses.py) averages the
Bradley–Terry probability of beating each of the $K$ responses, including
a self-comparison worth $1/2$.

$$
\hat p(y_i)=\frac{1}{K}\sum_{j=1}^K \sigma(s_i-s_j).
$$

Let $w$ and $l$ be the highest- and lowest-scoring responses for $x$.
The [runner](../../runners/baseline.py) freezes the current policy $\pi_t$
as the anchor. The [trainer](../../workers/train_baseline.py) minimizes

$$
L_t(\pi)=\mathbb E_{D_t}\left[\sum_{y\in\{w,l\}}
\left(\log\frac{\pi(y\mid x)}{\pi_t(y\mid x)}
-\eta\left(\hat p(y)-\frac12\right)\right)^2\right].
$$

A win rate above $1/2$ gives a positive target for the log probability
change. The trainer sums the winner's and loser's squared errors before
averaging across pairs. The [PairRM variant](#optional-pairrm-scoring)
uses the same estimator and loss with a different source of scores.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$ | Policy that generates the responses in iteration $t$ |
| $R(x,y)$ | Reward assigned to response $y$ for prompt $x$ |
| $w,l$ | Highest- and lowest-scoring responses in a pool |
| $D_t$ | Pairs retained in iteration $t$ after filtering by score gap |
| $\hat p(y)$ | Estimated win rate of $y$ against the full response pool |
| $d_t(\pi,x,y)$ | Log probability change of $y$ from $\pi_t$ to $\pi$ |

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
| Step size $\eta$ | `--eta` | 1000 | 1000 |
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
python train.py sppo --demo
python train.py sppo --model llama --gpus 8
python train.py sppo --model qwen3 --gpus 8
```

## Checkpoints

Each `iterN/` is a policy checkpoint. The default three-round Llama run
ends at `outputs/llama/sppo/seed2/iter3/`. Each round also saves
`scores.json` and the `p_hat_chosen` and `p_hat_rejected` fields in
`preference_data/`.

## Optional PairRM scoring

The optional `sppo --oracle pairrm` recipe follows the [SPPO reference implementation](https://github.com/uclaml/SPPO)
more closely. It uses `llm-blender/PairRM`, five samples, no margin filter,
RMSprop at `5e-7`, linear decay with 10% warmup and global batch size 64.
The same trainer fits the two win-rate targets. The scoring model, sampling
budget and optimizer all change in this comparison.

PairRM requires CUDA. Install the [PairRM dependencies](../../requirements/requirements-llm_pairrm.txt)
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

The PairRM preset uses its own output directory, `outputs/llama/sppo_pairrm/seed2/`
for Llama. The [reported comparison](../../README.md#results) uses Skywork.

## References

- Wu et al., [Self-Play Preference Optimization for Language Model Alignment](https://arxiv.org/abs/2405.00675) (2024).
