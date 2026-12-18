# Batch Exploratory Preference Optimization (XPO)

[Pseudocode](#pseudocode) · [Paper comparison](#comparison-with-the-paper) · [Hyperparameters](#hyperparameters) · [Run](#run)

Batch XPO draws responses from the current policy and a frozen reference.
Each retained pair contains one response from each source. The learner
trains on all retained pairs so far, with a separate term for the
reference response regardless of its preference label.

## Pseudocode

**Objective differs from Xie et al.** The [trainer](../../workers/train_xpo.py)
**subtracts** $\alpha_t\log\pi(v\mid x)$ from the DPO loss. The paper
**adds** it. For positive $\alpha_t$ this reverses the gradient of the
extra term. Here $v$ is always the sample from the frozen reference.

```text
Input   π_ref, prompt batches X₁,…,X_T, judge R, pool size K,
        retained fraction f, DPO coefficient β, schedule α₁,…,α_T
Output  final policy π_{T+1}

Define Δ_q = log q(w|x) − log q(l|x) for a winner w and loser l.

 1:  π_1 ← π_ref,  D ← ∅
 2:  for t = 1,…,T do
 3:      B_t ← ∅
 4:      for each x in X_t do
 5:          U ← K draws from π_t(·|x),  V ← K independent draws from π_ref(·|x)
 6:          (u,v) ← argmax over U × V of |R(x,u) − R(x,v)|   ▷ cross-pool selection
 7:          g ← |R(x,u) − R(x,v)|
 8:          if g = 0 then continue
 9:          (w,l) ← order (u,v) by decreasing reward
10:          append (x,w,l,ref_is_chosen = [R(x,v) > R(x,u)],g) to B_t
11:      end for
12:      if B_t is empty then stop with an error
13:      if f < 1, keep the top max(1, round(f · |B_t|)) rows by gap in B_t
14:      drop g and cache log π_ref(w|x) and log π_ref(l|x) on B_t
15:      D ← concatenate(D,B_t)
16:      π ← copy of π_t
17:      for each minibatch from D over the configured epochs do
18:          for each row, set v ← w if ref_is_chosen else l
19:          ℓ ← −log σ(β · (Δ_π − Δ_{π_ref})) − α_t · log π(v|x)   ▷ paper uses +
20:          backpropagate mean(ℓ) and apply the optimizer with gradient accumulation
21:      end for
22:      π_{t+1} ← π
23:  end for
24:  return π_{T+1}                                          ▷ final checkpoint
```

## Comparison with the paper

[Algorithm 1 and Eq. (4)](https://proceedings.iclr.cc/paper_files/paper/2025/file/6c71ddecdefd911d2f993461972d8b39-Paper-Conference.pdf#page=5)
use one current-policy draw and one reference draw, accumulate pairs and
select a policy by validation. The [batch update in Algorithm 4, line 8](https://proceedings.iclr.cc/paper_files/paper/2025/file/6c71ddecdefd911d2f993461972d8b39-Paper-Conference.pdf#page=31)
also uses the positive sign. The [runner](../../runners/xpo.py) keeps
the two sources and replay from Algorithm 1. The [scorer](../../workers/score_xpo.py)
compares all $8\times8$ cross-pool pairs per prompt, then retains the top
70% of non-tied prompts by gap. The runner returns the last policy.

The [experiments in arXiv Appendix E](https://arxiv.org/pdf/2405.21046#page=35) use
the more general Algorithm 2 with two current-policy samples. They clip
both exploration log ratios to $[-500,500]$. This implementation applies
one **unclipped** term to the reference draw. Subtracting a frozen
reference log probability would only add a constant to the loss. It
would leave the sign discrepancy intact.

## Objective

For prompt $x$, write $\Delta_q=\log q(w\mid x)-\log q(l\mid x)$ and
let $\tilde y$ denote the response reconstructed from `ref_is_chosen`.
The released trainer minimizes the mean over all accumulated pairs of

$$
\ell_t(\pi)=-\log\sigma\left(\beta
(\Delta_\pi-\Delta_{\pi_{\mathrm{ref}}})\right)
-\alpha_t\log\pi(\tilde y\mid x).
$$

The corresponding term in [ICLR Eq. (4)](https://proceedings.iclr.cc/paper_files/paper/2025/file/6c71ddecdefd911d2f993461972d8b39-Paper-Conference.pdf#page=5)
([arXiv Eq. (6)](https://arxiv.org/pdf/2405.21046#page=6)) is

$$
\ell^{\mathrm{paper}}_t(\pi)=-\log\sigma\left(\beta
(\Delta_\pi-\Delta_{\pi_{\mathrm{ref}}})\right)
+\alpha_t\log\pi(\tilde y\mid x).
$$

For $\alpha_t>0$, the extra term in the code favors **higher** likelihood
for the reference response even when it lost. The current $\alpha_t$
applies to every pair, including earlier rounds. The default third round
has $\alpha_3=0$, so its loss is DPO on the accumulated data. It starts
from the checkpoint produced by the first two updates.

The [log probability calculation](../../workers/precompute_logp.py) sums
log probabilities over retained response tokens, including EOS when
present. It excludes prompt and padding tokens.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$, $\pi_{\mathrm{ref}}$ | Policy at the start of round $t$ and the frozen initial policy |
| $R$, $U$, $V$ | Reward model, current-policy pool and reference pool |
| $w,l,\tilde y$ | Winner, loser and reference draw |
| $B_t$, $D$ | Pairs retained this round and pairs accumulated across rounds |
| $N$, $K$, $f$ | Prompts per round, samples per policy and retained fraction of non-tied pairs |
| $\sigma$ | Logistic sigmoid |

## Hyperparameters

The [GPU presets](../../train.py) use UltraFeedback prompts and the Skywork
reward model. The schedule for $\alpha_t$ matches arXiv Appendix E. The paper
uses $\beta=0.1$, two epochs, batch size 16, learning rate `5e-7` and
3% warmup. The table gives the settings for this implementation.

| Parameter | Option | Llama-3-8B-Instruct | Qwen3-8B |
| --- | --- | --- | --- |
| Iterations $T$ | `--iterations` | 3 | 3 |
| Fresh prompts $N$ | `--prompts` | 20,000 | 20,000 |
| Responses per policy $K$ | `--n-completions` | 8 | 8 |
| Retained fraction $f$ | `--margin-keep-pct` | 0.7 | 0.7 |
| DPO coefficient $\beta$ | `--beta` | 0.05 | 0.05 |
| Schedule $\alpha_t$ | `--alpha-schedule` | `1e-5,5e-6,0` | `1e-5,5e-6,0` |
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

Shorter runs use the corresponding prefix of the schedule. For longer
runs, supply one coefficient per iteration.

## Run

From the repository root, choose a [CPU demo](../../TRAINING.md#cpu-demo)
or a [GPU run](../../TRAINING.md#setup).

```bash
python train.py xpo --demo
python train.py xpo --model llama --gpus 8
python train.py xpo --model qwen3 --gpus 8
```

## Checkpoints

Each `iterN/` is a policy checkpoint. The runner reports the last iterate
without selecting a checkpoint on validation data. The default Llama run
ends at `outputs/llama/xpo/seed2/iter3/`.

<details>
<summary>Historical repository pseudocode — positive sign and validation selection</summary>

This archived block preserves the [previous specification](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/xpo.md).
Use the [implementation above](#pseudocode) for training.

```text
─────────────────────────────────────────────────────────────────────
Input :  reference policy π_ref,    prompt distribution ρ,
         preference oracle P,       KL parameter β,
         optimism coefficient α,    iterations T,
         pairs per iteration N,     inner epochs E,    batch size B
Output:  best policy π̂ from {π^(1), …, π^(T+1)} on validation
─────────────────────────────────────────────────────────────────────

Define, per training example (τ_+, τ_-, τ̃) under reference π_ref :

    ℓ_XPO(π; τ_+, τ_-, τ̃)  =  α · log π(τ̃)                       ◀ optimism
                              − log σ ( β log π(τ_+) / π_ref(τ_+)
                                      − β log π(τ_-) / π_ref(τ_-) )  ◀ DPO

─────────────────────────────────────────────────────────────────────
 1:  π^(1) ← π_ref ;   D^(0) ← ∅
 2:  for  t = 1, 2, …, T  do
 3:      ▷ ── Asymmetric batch sampling ──
 4:      B_t ← ∅
 5:      for  i = 1, …, N  do
 6:          s_i^(t)   ~  ρ
 7:          τ_i^(t)   ~  π^(t)   | s_i^(t)
 8:          τ̃_i^(t)  ~  π_ref   | s_i^(t)              ◀ second from π_ref
 9:          (τ_+, τ_-)  ←  P( s_i^(t), τ_i^(t), τ̃_i^(t) )
10:          B_t ← B_t ∪ { (τ_+, τ_-, τ̃_i^(t)) }       ◀ tag the π_ref-sample
11:      end for
12:      D^(t) ← D^(t-1) ∪ B_t                          ◀ accumulate buffer
13:      ▷ ── Inner training: argmin of the XPO objective ──
14:      π^(t+1) ← π^(t)                                ◀ warm-start
15:      for  e = 1, …, E  do
16:          for each minibatch  M ⊂ D^(t)  of size B  do
17:              L(θ)  ←  (1/|M|) Σ_{(τ_+, τ_-, τ̃) ∈ M}  ℓ_XPO(π_θ; τ_+, τ_-, τ̃)
18:              θ  ←  θ − η ∇_θ L(θ)
19:          end for
20:      end for
21:  end for
22:  return  π̂  ∈  argmax_{π ∈ {π^(1),…,π^(T+1)}}  J_β(π)    ◀ via validation
─────────────────────────────────────────────────────────────────────
```

</details>

## References

- Xie et al., [Exploratory Preference Optimization: Harnessing Implicit Q\*-Approximation for Sample-Efficient RLHF](https://proceedings.iclr.cc/paper_files/paper/2025/file/6c71ddecdefd911d2f993461972d8b39-Paper-Conference.pdf) (ICLR 2025).
- Rafailov et al., *Direct Preference Optimization*, NeurIPS 2023.
- Guo et al., *Direct Language Model Alignment from Online AI Feedback*, 2024.
- Dong et al., *RLHF Workflow: From Reward Modeling to Online RLHF*, 2024.
- [Original batch XPO specification](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/xpo.md).
