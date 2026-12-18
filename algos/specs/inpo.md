# Iterative Nash Policy Optimization (INPO)

[Pseudocode](#pseudocode) · [Paper comparison](#comparison-with-the-paper) · [Hyperparameters](#hyperparameters) · [Run](#run)

INPO models preference alignment as a symmetric two-player game. At each
iteration the policy plays against itself. The next policy fits a
pairwise regression target derived from online mirror descent (OMD).
The update uses both the frozen reference and the current iterate.

## Game objective

For a prompt $x\sim d_0$, let
$D_x(q)=\mathrm{KL}(q(\cdot\mid x)\Vert\pi_{\mathrm{ref}}(\cdot\mid x))$.
Draw $y_1$ and $y_2$ independently under $\pi_1$ and $\pi_2$ given $x$.
The payoff to the first policy is

$$
J(\pi_1,\pi_2)=\mathbb E_{x,y_1,y_2}\left[
\mathcal P(y_1\succ y_2\mid x)-\tau D_x(\pi_1)+\tau D_x(\pi_2)
\right].
$$

Here $\mathcal P$ is a general preference oracle. The regularized Nash
policy solves $\max_{\pi_1}\min_{\pi_2}J(\pi_1,\pi_2)$. For a symmetric
game with complementary preferences the value is $1/2$ for the
regularized payoff $J$.

## Pseudocode

**Same regression loss, different sampling.** The [runner](../../runners/inpo.py)
uses the best and worst of eight Skywork scores, then filters across
prompts. The paper's Algorithm 1 draws a pair directly.

```text
Input   π_ref, prompt stream X, judge R, iterations T, prompts per round n,
        responses per prompt K, retained fraction ρ, inverse step η, KL coefficient τ
Output  final policy π_{T+1}

Define Δ_q = log q(w|x) − log q(l|x) for the winner w = y_a and loser l = y_b.

 1:  π_1 ← π_ref
 2:  for t = 1,…,T do
 3:      D_t ← ∅
 4:      for x in the next n prompts from X do
 5:          y_1, …, y_K ∼ π_t(·|x)
 6:          s_i ← R(x,y_i) for i = 1,…,K                ▷ best and worst of K
 7:          a ← argmax_i s_i,  b ← argmin_i s_i
 8:          if s_a = s_b then continue
 9:          append (x, y_a, y_b, s_a − s_b) to D_t
10:      end for
11:      if D_t is empty then stop with an error
12:      if ρ < 1, keep the top max(1, round(ρ · |D_t|)) rows by gap in D_t
13:      drop the gap column                                   ▷ selection only
14:      cache log probabilities of w and l under π_ref and π_t on D_t
15:      h_t(π) ← Δ_π − (τ/η) Δ_{π_ref} − (1 − τ/η) Δ_{π_t}
16:      L_t(π) ← mean over D_t of (h_t(π) − 1/(2η))²
17:      π_{t+1} ← train a copy of π_t on D_t with L_t for the configured epochs
18:  end for
19:  return π_{T+1}
```

## Comparison with the paper

The target, both frozen anchors and the returned iterate match
[Zhang et al., Algorithm 1 and Eqs. (4)–(8)](https://arxiv.org/pdf/2407.00617#page=6).
The [scalar-reward experiments in Section 4](https://arxiv.org/pdf/2407.00617#page=9)
also take the best and worst of eight. This [scorer](../../workers/score.py)
drops all-tied pools and keeps the 70% of surviving prompts with the
largest reward gaps. That changes the training distribution. The
population self-play derivation below assumes unfiltered draws.

[Appendix B](https://arxiv.org/pdf/2407.00617#page=19) selects
$\eta=0.005$ and $\tau=\eta/3$, a peak learning rate of `5e-7` and 3%
warmup. The [presets below](#hyperparameters) use ENPO's matched
comparison settings.

## Objective

Write $\Delta_q=\log q(y_w\mid x)-\log q(y_l\mid x)$ for the log
probability gap between the winner and loser. The
[trainer](../../workers/train_inpo.py) minimizes

$$
L_t(\pi)=\mathbb E_{D_t}\left[
\left(\Delta_\pi-\frac{\tau}{\eta}\Delta_{\pi_{\mathrm{ref}}}
-\left(1-\frac{\tau}{\eta}\right)\Delta_{\pi_t}
-\frac{1}{2\eta}\right)^2\right].
$$

### Why this loss

Under the population self-play model the unrestricted OMD update has
the form

$$
\pi_{t+1}(y\mid x) \;\propto\;
\exp\!\left(\tfrac{1}{\eta}\,\mathcal{P}(y \succ \pi_t \mid x)\right)\,
\pi_{\mathrm{ref}}(y\mid x)^{\tau/\eta}\,
\pi_t(y\mid x)^{\,1-\tau/\eta}.
$$

Here $\mathcal P(y\succ\pi_t\mid x)$ averages over an opponent response
drawn from $\pi_t$. Taking log odds between two responses cancels the
normalizing constant. The squared loss fits the resulting change in log
odds using pairwise labels. The practical trainer uses a finite sample
of selected pairs and one epoch of gradient updates.

### Training pairs

The [log probability calculation](../../workers/precompute_logp.py) sums
log probabilities over retained response tokens, including EOS when
present. It excludes prompt and padding tokens.

The [cached probabilities](../../workers/precompute_logp.py) stay fixed
during each update. In round one both anchors coincide, so the runner
computes their values once. The score gap is used for selection. The
loss uses the ordering within each pair.

## Symbols

| Symbol | Meaning |
|---|---|
| $\pi_t$ | policy at iteration $t$ ($\pi_1 = \pi_{\mathrm{ref}}$) |
| $\pi_{\mathrm{ref}}$ | frozen reference policy (typically the SFT checkpoint) |
| $\mathcal{P}$ | general preference oracle, $\mathcal{P}(y \succ y' \mid x) \in [0,1]$ |
| $\mathcal{D}_t$ | pairs retained at round $t$ after filtering |
| $T$ | number of outer iterations |
| $\tau$ | KL regularisation strength in the game objective |
| $\eta$ | inverse step size used by the OMD update |
| $R$, $K$, $\rho$ | reward model, responses per prompt and fraction of non-tied pairs retained |

## Hyperparameters

The [GPU presets](../../train.py) use UltraFeedback prompts and the Skywork
reward model. In the loss above, $\eta$ is the inverse step size supplied as
`--eta`, with $0<\tau<\eta$. It is distinct from the optimizer learning rate.

| Parameter | Option | Llama-3-8B-Instruct | Qwen3-8B |
| --- | --- | --- | --- |
| Iterations $T$ | `--iterations` | 3 | 3 |
| Fresh prompts $n$ | `--prompts` | 20,000 | 20,000 |
| Responses per prompt $K$ | `--n-completions` | 8 | 8 |
| Retained fraction $\rho$ | `--margin-keep-pct` | 0.7 | 0.7 |
| Inverse step size $\eta$ | `--eta` | `9.375e-4` | `9.375e-4` |
| KL coefficient $\tau$ | `--tau` | `6.25e-4` | `6.25e-4` |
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

With eight GPUs, each optimizer step uses a global batch of 128 pairs
(2 per GPU × 8 accumulation steps × 8 GPUs). The trainer uses a cosine
learning rate schedule with 10% warmup.

The best INPO setting in the [ENPO Llama sweep](../../results/README.md#llama-step-sizes-at-iteration-3)
was $\eta=7.5\times10^{-3}$ and $\tau=2.5\times10^{-3}$. Zhang et al.
included this inverse step size in their search grid.

## Run

From the repository root, choose a [CPU demo](../../TRAINING.md#cpu-demo)
or a [GPU run](../../TRAINING.md#setup).

```bash
python train.py inpo --demo
python train.py inpo --model llama --gpus 8
python train.py inpo --model qwen3 --gpus 8
```

To run the best INPO setting from the ENPO Llama sweep, use

```bash
python train.py inpo --model llama --gpus 8 --eta 7.5e-3 --tau 2.5e-3 --output outputs/inpo_1x
```

## Checkpoints

Each `iterN/` is a policy checkpoint. The default three-round Llama run
ends at `outputs/llama/inpo/seed2/iter3/`.

<details>
<summary>Historical repository pseudocode — two-draw self-play and exact minimization</summary>

This archived block preserves the [previous specification](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/inpo.md).
Use the [implementation above](#pseudocode) for training.

```text
─────────────────────────────────────────────────────────────────────
Input :  reference policy π_ref,  prompt distribution d_0,
         preference oracle P,     KL parameter τ,
         OMD parameter η,         iterations T,
         pairs per iteration n
Output:  trained policy π_{T+1}
─────────────────────────────────────────────────────────────────────

Define, for any policy π and tokens y, y' under prompt x :

    h_t(π, x, y, y') = log [ π(y|x) / π(y'|x) ]
                     − (τ / η)       · log [ π_ref(y|x) / π_ref(y'|x) ]
                     − ((η − τ) / η) · log [ π_t(y|x)   / π_t(y'|x)   ]

─────────────────────────────────────────────────────────────────────
 1:  π_1 ← π_ref
 2:  for  t = 1, 2, …, T  do
 3:      ▷ ── Self-play data collection from π_t ──
 4:      D_t ← ∅
 5:      for  i = 1, …, n  do
 6:          x_i  ~  d_0
 7:          y_1^(i), y_2^(i)  ~  π_t(· | x_i)
 8:          (y_w^(i), y_l^(i))  ←  P(x_i, y_1^(i), y_2^(i))
 9:          D_t ← D_t ∪ { (x_i, y_w^(i), y_l^(i)) }
10:      end for
11:      ▷ ── OMD update via squared-error loss ──
12:      L_t(π) ←  E_{(x, y_w, y_l) ∼ D_t} [ ( h_t(π, x, y_w, y_l) − 1/(2η) )^2 ]
13:      π_{t+1} ← argmin_{π ∈ Π}  L_t(π)
14:  end for
15:  return π_{T+1}
─────────────────────────────────────────────────────────────────────
```

</details>

## References

- Zhang et al., [Iterative Nash Policy Optimization: Aligning LLMs with General Preferences via No-Regret Learning](https://arxiv.org/abs/2407.00617) (2024).
- Munos et al., *Nash Learning from Human Feedback*, 2023.
- Calandriello et al., *Human Alignment of LLMs through Online Preference Optimisation*, 2024.
- Rafailov et al., *Direct Preference Optimization*, NeurIPS 2023.
- [Original INPO specification](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/inpo.md).
