# Batch Exploratory Preference Optimization (XPO)

[Pseudocode](#pseudocode) · [Hyperparameters](#hyperparameters) · [Run](#run)

Batch XPO draws responses from the current policy and a frozen reference.
Each retained pair contains one response from each source. The learner
trains on all retained pairs so far, with a separate term for the
reference response regardless of its preference label.

## Pseudocode

### Algorithm 1 — Batch XPO

This is the original reference specification. Its exploration term has
a positive sign in the minimized loss, and line 22 selects a policy by
validation. The [released XPO loop](#released-xpo-loop) uses the sign
and checkpoint rule of the recorded experiments.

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

### Released XPO loop

The [runner](../../runners/xpo.py) uses two independently sampled pools,
including in the first round when $\pi_1=\pi_{\mathrm{ref}}$. For each
prompt, the [scorer](../../workers/score_xpo.py) selects the pair with the
largest absolute reward gap across the two pools. The flag `ref_is_chosen`
records whether the reference produced the winner.

```text
Input   π_ref, prompt batches X₁,…,X_T, judge R, pool size K,
        retained fraction f, coefficient β, schedule α₁,…,α_T
Output  final policy π_{T+1}

 1:  π_1 ← π_ref,  D ← ∅
 2:  for t = 1,…,T do
 3:      B_t ← ∅
 4:      for each x in X_t do
 5:          U ← K draws from π_t(·|x)
 6:          V ← K independent draws from π_ref(·|x)
 7:          (u,v) ← argmax over U × V of |R(x,u) − R(x,v)|
 8:          g ← |R(x,u) − R(x,v)|
 9:          if g = 0 then continue
10:          (w,l) ← order (u,v) by decreasing reward
11:          append (x,w,l,v,g) to B_t             ▷ v always came from π_ref
12:      end for
13:      retain the fraction f of B_t with the largest gaps g
14:      cache log π_ref(w|x) and log π_ref(l|x) for each retained pair
15:      D ← concatenate(D,B_t)
16:      π_{t+1} ← train from π_t on all of D using ℓ_t with α_t
17:      save π_{t+1}
18:  end for
19:  return π_{T+1}
```

## Objective

For prompt $x$, write $\Delta_q=\log q(w\mid x)-\log q(l\mid x)$ and
let $\tilde y$ denote the reference sample $v$. The reference objective
averages the following loss over the accumulated dataset.

$$
\ell^{\mathrm{ref}}_t(\pi)=-\log\sigma\left(\beta
(\Delta_\pi-\Delta_{\pi_{\mathrm{ref}}})\right)
+\alpha_t\log\pi(\tilde y\mid x).
$$

**Reproduction note.** The [released trainer](../../workers/train_xpo.py)
minimizes the mean of

$$
\ell_t(\pi)=-\log\sigma\left(\beta
(\Delta_\pi-\Delta_{\pi_{\mathrm{ref}}})\right)
-\alpha_t\log\pi(\tilde y\mid x).
$$

For positive $\alpha_t$, the second term in the released loss favors
higher likelihood for the reference response, even when it lost the
comparison. The same $\alpha_t$ applies to all rounds' pairs. At
$\alpha_t=0$, the asymmetric sampling and the accumulated buffer remain
in effect.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$, $\pi_{\mathrm{ref}}$ | Policy at the start of round $t$ and the frozen initial policy |
| $\mathcal P$, $R$ | Preference oracle in Algorithm 1 and scalar reward model in the implementation |
| $\tau_+,\tau_-,\tilde\tau$ | Winner, loser and reference response, written as $w,l,\tilde y$ above |
| $B_t$, $D$ | Pairs retained this round and pairs accumulated across rounds |
| $N$, $K$, $f$ | Prompts per round, samples per policy and retained fraction of non-tied pairs |
| $E$, $B$ | Training epochs and batch size in Algorithm 1 |
| $\sigma$ | Logistic sigmoid |

## Hyperparameters

The [GPU presets](../../train.py) use UltraFeedback prompts and the Skywork
reward model. The original reference settings use $\beta=0.1$ and clip the
exploration log ratio to $[-500,500]$. The released trainer uses
$\beta=0.05$ and leaves the exploration term unclipped.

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

## References

- Xie et al., [Exploratory Preference Optimization: Harnessing Implicit Q\*-Approximation for Sample-Efficient RLHF](https://arxiv.org/abs/2405.21046) (2024).
- Rafailov et al., *Direct Preference Optimization*, NeurIPS 2023.
- Guo et al., *Direct Language Model Alignment from Online AI Feedback*, 2024.
- Dong et al., *RLHF Workflow: From Reward Modeling to Online RLHF*, 2024.
- [Original batch XPO specification](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/xpo.md).
