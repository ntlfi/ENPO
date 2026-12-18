# Self-Play Preference Optimization (SPPO)

[Pseudocode](#pseudocode) · [Paper comparison](#comparison-with-the-paper) · [Hyperparameters](#hyperparameters) · [Run](#run)

Self-Play Preference Optimization (SPPO) estimates how often each sampled
response would win against responses from the current policy $\pi_t$.
For each retained prompt, the highest- and lowest-scoring responses each
receive a training target determined by their estimated win rates against
the full pool.

## Pseudocode

**Same squared residual, different win-rate estimates.** The scorer
computes one scalar per candidate, then applies a sigmoid to each score
difference. This can change the regression targets relative to the
paper's pairwise preference probabilities.

```text
Input :  initial policy π_ref, prompt stream X, pool scorer R,
         iterations T, prompts per iteration n, responses per prompt K,
         retained fraction ρ, step size η
Output:  trained policy π_{T+1}

Define d_t(π,x,y) = log π(y|x) − log π_t(y|x).
Write w = y_a and l = y_b for the selected winner and loser.

 1:  π_1 ← π_ref
 2:  for t = 1,…,T do
 3:      D_t ← ∅
 4:      for x in the next n prompts from X do
 5:          y_1, …, y_K ∼ π_t(·|x)
 6:          s_1, …, s_K ← R(x, y_1,…,y_K)            ▷ Skywork or PairRM scores
 7:          a ← argmax_i s_i,  b ← argmin_i s_i
 8:          if s_a = s_b then continue
 9:          for i = 1,…,K do
10:              p̂(y_i) ← (1/K) Σ_{j=1}^K σ(s_i − s_j)   ▷ scalar-score estimate
11:          end for
12:          append (x, y_a, y_b, p̂(y_a), p̂(y_b), s_a − s_b) to D_t
13:      end for
14:      if D_t is empty then stop with an error
15:      if ρ < 1, keep the top max(1, round(ρ · |D_t|)) rows by gap in D_t
16:      drop the gap column                                   ▷ selection only
17:      apply the PairRM preset's truncation if enabled
18:      cache log π_t(y|x) for both responses of every retained pair
19:      L_t(π) ← mean over D_t of
               Σ_{y ∈ {w,l}} (d_t(π,x,y) − η · (p̂(y) − 1/2))²
20:      π_{t+1} ← train a copy of π_t on D_t with L_t for the configured epochs
21:  end for
22:  return π_{T+1}
```

## Comparison with the paper

[Wu et al., Algorithm 1 and Eq. (3.7)](https://proceedings.iclr.cc/paper_files/paper/2025/file/e48fa1c4f08fd1ae35d5df8352c3106d-Paper-Conference.pdf#page=5)
regress the change in log probability against a centered win rate.
[Appendix C](https://proceedings.iclr.cc/paper_files/paper/2025/file/e48fa1c4f08fd1ae35d5df8352c3106d-Paper-Conference.pdf#page=17)
averages pairwise win probabilities. Here both scorers use
$\sigma(s_i-s_j)$, as in the authors'
[score conversion](https://github.com/uclaml/SPPO/blob/5e61c4e90822fe526d8bbe1a50a6e85a85c30911/scripts/compute_prob.py#L83-L97).
Even the optional [PairRM scorer](../../workers/score_pairrm.py) uses one
rank score per candidate. A score difference need not equal the logit
for that particular pair.

The code adds the two squared residuals for each prompt, as in [Eq. (B.1)](https://proceedings.iclr.cc/paper_files/paper/2025/file/e48fa1c4f08fd1ae35d5df8352c3106d-Paper-Conference.pdf#page=16).
With two responses this is twice the per-response mean in Eq. (3.7).
The minimizer is the same, but the gradient scale changes. The runner
saves the last policy. The paper's convergence guarantee concerns an
average policy.

The paper uses five PairRM candidates, temperature and top-p of 1,
global batch 64 and learning rate `5e-7`. It selects the first epoch of
an 18-epoch linear schedule. The default here uses eight candidates scored
by Skywork, temperature 0.7, top-p 0.9, the top 70% of positive gaps
and one scheduled epoch. Both use $\eta=1000$ and three rounds.

## Objective

For prompt $x$, let $s_i$ be the [score](../../workers/score.py)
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

The [log probability calculation](../../workers/precompute_logp.py) sums
log probabilities over retained response tokens, including EOS when
present. It excludes prompt and padding tokens.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$ | Policy that generates the responses in iteration $t$ |
| $R$, $s_i$ | Pool scorer and score assigned to candidate $i$ |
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
more closely. It uses `llm-blender/PairRM`, five samples, all non-tied pairs,
RMSprop at `5e-7`, linear decay over one epoch with 10% warmup and global
batch size 64 on eight GPUs.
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
