# Direct ENPO (DENPO)

[Pseudocode](#pseudocode) · [Paper comparison](#comparison-with-the-paper) · [Hyperparameters](#hyperparameters) · [Run](#run)

Direct ENPO trains a learner $\pi_t$ and an explorer $\hat\pi_t$. For each
prompt, the learner compares a response of its own with a response from
the explorer. After the learner updates, the explorer learns to favor
responses that gained probability in that update. Both policies start at
$\pi_{\mathrm{ref}}$, so the first round uses two independent draws from
the same model.

## Pseudocode

**Learner sampling differs from Algorithm 2.** The [runner](../../runners/enpo.py)
uses the same pre-update learner for the fresh pair, the SFT sample and
the comparators. The ICLR revision draws the learner side of the pair
from one checkpoint earlier. Below, $\pi_t$ and $\hat\pi_t$ are the
checkpoints **entering** round $t$.

```text
Input   π_ref, prompt batches X₁,…,X_T, judge R, pool sizes K_pair, J, K_B,
        inverse step η, coefficients τ, α, β, sign s, pair count m,
        replay flag and explorer initialization
Output  final learner π_{T+1} and saved explorer checkpoints

Define sample(A,m) as m uniform draws without replacement if |A| ≥ m,
with replacement otherwise. An empty source is an error.

 1:  π_1 ← π_ref,  π̂_1 ← π_ref,  B ← ∅
 2:  for t = 1,…,T do
 3:      A_t ← ∅,  C_t ← ∅
 4:      for each x in X_t do
 5:          y  ← uniform pick from K_pair draws from π_t(·|x)    ▷ paper uses older learner
 6:          y′ ← uniform pick from K_pair draws from π̂_t(·|x)
 7:          append (x,y,y′) to A_t
 8:          append (x, K_B fresh draws from π_t(·|x)) to C_t
 9:      end for
10:      cache log π_ref for both responses of each pair in A_t
11:      B ← concatenate(B,A_t) if replay is enabled, else A_t
12:      D_t ← ∅
13:      for each (x,y,y′) in sample(B,m) do
14:          draw z₁,…,z_J from π_t(·|x)
15:          I(u) ← mean_j 1[R(x,u) > R(x,z_j)] for u in (y,y′)
16:          append (x,y,y′,I(y),I(y′)) to D_t
17:      end for
18:      cache log π_t on D_t, reusing log π_ref in round one
19:      D′_t ← sample(nonempty learner responses with prompts in A_t,m) if α > 0
20:      π_{t+1} ← train from π_t with L_A on D_t and, if α > 0, D′_t
21:      S_t ← ∅
22:      for each (x,C) in C_t with K_B nonempty responses do
23:          r(z) ← s · (log π_{t+1}(z|x) − log π_t(z|x)) for z in C
24:          if max r > min r, append (x,argmax r,argmin r) to S_t
25:      end for
26:      if S_t is empty then stop with an error
27:      q ← π̂_t if initialization is adversary, else π_t
28:      π̂_{t+1} ← train from q on S_t with L_B using frozen π_t
29:      save both updated checkpoints
30:  end for
31:  return π_{T+1}
```

## Comparison with the paper

The comparison below uses Algorithm 2 and Eqs. (7)–(9) of the
November 17, 2026 ICLR revision of [Nan et al.](https://openreview.net/forum?id=MkGCt28yKg)
(Section 5.1). It covers the default presets with the explorer enabled
and replay off.

- **Pair source.** In the paper's indexing, the learner entering round
  $t$ is $\pi_{t-1}$. The code draws $y$ from that learner. Algorithm 2
  draws $y$ from $\pi_{t-2}$. Both start from the reference, so this
  first matters in round two. The explorer and comparators use the same
  checkpoints in both descriptions.
- **Learner objective.** The CLI option `--eta` stores the reciprocal
  of the paper's step size. The paper's KL coefficient $\beta$ maps to
  `--tau` and the explorer coefficient $b$ maps to `--beta`.
  Eq. (8) sums the SFT log probabilities. The trainer averages them.
  For $m$ attached SFT rows, the equivalent paper coefficient is
  $\alpha_t^{\mathrm{paper}}=\alpha_{\mathrm{code}}/m$.
- **Explorer and output.** Both rank fresh responses by the learner's
  log probability change when $s=+1$. The code draws the pool before
  Step A and ranks it afterward. It averages the terms in Eq. (9) and
  reports the last learner, $\pi_T$ in the paper's indexing.

## Objective

### Step A. Update the learner

For a learner response $y$ and an explorer response $y'$, define
$\Delta_q=\log q(y\mid x)-\log q(y'\mid x)$. The two columns `chosen`
and `rejected` record the sample sources in that order. The
[judge](../../workers/score_enpo.py) scores both responses against the
same learner samples $z_1,\ldots,z_J$. A tie contributes zero to the
strict win fraction

$$
I(u)=\frac{1}{J}\sum_{j=1}^J \mathbf{1}\{R(x,u)>R(x,z_j)\}.
$$

For each pair, the adjusted log probability gap is

$$
h_t(\pi)=\Delta_\pi-\frac{\tau}{\eta}\Delta_{\pi_{\mathrm{ref}}}
-\left(1-\frac{\tau}{\eta}\right)\Delta_{\pi_t}.
$$

The [learner trainer](../../workers/train_enpo_step_a.py) starts from
$\pi_t$ and minimizes

$$
L_A(\pi)=
\mathbb E_{D_t}\left[\left(h_t(\pi)-\frac{I(y)-I(y')}{\eta}\right)^2\right]
-\alpha\,\mathbb E_{(x,u)\sim D'_t}\left[\log\pi(u\mid x)\right].
$$

The signed target can favor either response. With `--buffer`, the runner
samples $m$ pairs across rounds and recomputes their labels against
$\pi_t$. It samples with replacement only if the buffer contains fewer
than $m$ rows. For supervised fine-tuning
(SFT) it separately samples $m$ nonempty responses from this round's
learner side, with replacement only if needed. The SFT pool always
comes from $A_t$, even under replay. When $\alpha=0$ the trainer skips
that term.

The [log probability calculation](../../workers/precompute_logp.py) sums
log probabilities over retained response tokens, including EOS when
present. It excludes prompt and padding tokens.

### Step B. Update the explorer

Fixing the inner policy in the exploration oracle at $\pi_t$ gives a
score based on the change in log probability. Define

$$
r_t(x,z)=s\log\frac{\pi_{t+1}(z\mid x)}{\pi_t(z\mid x)}.
$$

For a fixed prompt, the unrestricted KL-regularized maximizer of
$\mathbb E_{z\sim q}[r_t(x,z)]-\beta\,\mathrm{KL}(q\Vert\pi_t)$ is

$$
q^*(z\mid x)\propto\pi_t(z\mid x)
\left(\frac{\pi_{t+1}(z\mid x)}{\pi_t(z\mid x)}\right)^{s/\beta}.
$$

The [explorer trainer](../../workers/train_enpo_step_b.py) approximates
this update with a sigmoid preference loss. It pairs the highest- and
lowest-scoring responses from each complete pool and skips all-tied
groups. Writing $\Delta_q$ for the winner's log probability minus the
loser's on these synthetic pairs, the loss is

$$
L_B(q)=-\mathbb E_{S_t}\left[\log\sigma\left(
\beta(\Delta_q-\Delta_{\pi_t})\right)\right].
$$

The pre-update learner $\pi_t$ is the frozen reference for either
initialization. Step B uses only the ranking of the log ratios. It
requires no additional reward-model calls.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\pi_t$, $\hat\pi_t$ | Learner and explorer at the start of iteration $t$ |
| $\pi_{\mathrm{ref}}$ | Frozen initial model |
| $A_t$, $B$ | Fresh pairs and the buffer used for the learner update |
| $D_t$, $D'_t$ | Labeled learner pairs and current learner responses used for SFT |
| $C_t$, $S_t$ | Fresh learner draws for Step B and the resulting synthetic pairs |
| $R$, $I$, $r_t$ | Reward-model score, strict win fraction and signed log ratio |

## Hyperparameters

The [training presets](../../train.py) use UltraFeedback prompts and the
Skywork reward model. The inverse step size and KL coefficient satisfy
$0<\tau<\eta$. Each of Steps A and B takes one epoch.

| Parameter | Option | Llama-3-8B-Instruct | Qwen3-8B |
| --- | --- | --- | --- |
| Iterations $T$ | `--iterations` | 3 | 3 |
| Fresh prompts $n$ | `--prompts` | 20,000 | 20,000 |
| Learner pairs $m$ | `--m-train-per-iter` | 20,000 | 20,000 |
| Replay | `--buffer` | Off | Off |
| Candidates per policy $K_{\mathrm{pair}}$ | `--n-pair` | 2 | 1 |
| Comparators $J$ | `--n-z` | 4 | 4 |
| Explorer candidates $K_B$ | `--n-completions` | 2 | 2 |
| Inverse step size $\eta$ | `--eta` | `9.375e-4` | `9.375e-4` |
| KL coefficient $\tau$ | `--tau` | `6.25e-4` | `6.25e-4` |
| SFT coefficient $\alpha$ | `--alpha` | 0.001 | 0.001 |
| Explorer coefficient $\beta$ | `--beta` | 0.05 | 0.05 |
| Direction $s$ | `--s-sign` | +1 | +1 |
| Explorer initialization | `--stepb-init` | `adversary` | `policy` |
| Pair selection seed | `--sample-seed` | 0 | 0 |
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

`adversary` starts Step B from the previous explorer, and `policy` starts
it from the pre-update learner.

The number of fitted pairs $m$ defaults to the prompt count. Under
these defaults the [runner](../../runners/enpo.py) generates
$2K_{\mathrm{pair}}+J+K_B$ responses per prompt, 10 for Llama and 8 for
Qwen. Only one response from each pair pool enters Step A. Six scalar
reward scores yield eight binary comparisons against the four shared
comparators. Step B requires
an even $K_B\ge 2$. Setting $s=-1$ reverses the ranking. See the
[step-size sweep](../../results/README.md#step-size-sweep) for the other
reported values of $\eta$ and $\tau$.

## Run

From the repository root, choose a [CPU demo](../../TRAINING.md#cpu-demo)
or a [GPU run](../../TRAINING.md#setup).

```bash
python train.py denpo --demo
python train.py denpo --model llama --gpus 8
python train.py denpo --model qwen3 --gpus 8
```

`enpo` is an alias for `denpo`. Add `--dry-run` to print the resolved
settings. The CPU demo uses small local models and a separate configuration.

## Checkpoints and ablations

Each `iterN/` directory contains the updated learner in `policy/` and the
updated explorer in `adversary/`. For the Llama command the final learner
is `outputs/llama/denpo/seed2/iter3/policy/`. The runner reports the last
learner checkpoint and saves every iteration separately.

- `--no-explorer` draws both responses independently from the learner and
  skips Step B. Only the learner checkpoint is saved.
- `--alpha 0` removes the SFT term. The two switches can be combined.

See the [ablation commands](../../TRAINING.md#ablations), [measured results](../../results/README.md#llama-ablations)
and [explorer diagnostics](../../results/explorer_coverage.md).

<details>
<summary>Historical repository pseudocode — buffered oracle update and averaged output</summary>

This archived block preserves the [previous specification](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/enpo.md).
Use the [implementation above](#pseudocode) for training.

```text
─────────────────────────────────────────────────────────────────────
Input :  reference policy π_ref,  prompt distribution d_0,
         preference oracle P,     KL parameter τ,
         OMD parameter η,         iterations T,
         pairs per iteration n,   training batch size m,
         proximal strength α ≥ 0,
         adversarial KL strength β > 0,  adversary sign s ∈ {+1, −1}
Output:  trained policy π̄_T  (average iterate)
─────────────────────────────────────────────────────────────────────
 1:  π_1 ← π_ref ;   π̂_1 ← π_ref ;   B ← ∅           ▷ two checkpoints, one buffer
 2:  for  t = 1, 2, …, T  do
 3:      ▷ ── Augment buffer with on-policy pairs ;
 4:        ── y_i from current policy, y'_i from adversary ──
 5:      D_t' ← ∅
 6:      for  i = 1, …, n  do
 7:          x_i  ~  d_0
 8:          y_i   ~  π_t(· | x_i)                    ▷ from current policy
 9:          y'_i  ~  π̂_t(· | x_i)                    ▷ from adversary
10:          B    ← B    ∪ { (x_i, y_i, y'_i) }
11:          D_t' ← D_t' ∪ { (x_i, y_i) }              ▷ only y_i ~ π_t goes here
12:      end for
13:      ▷ ── Build D_t : pairs from B, refs from π_t (unchanged) ──
14:      D_t ← ∅
15:      for  j = 1, …, m  do
16:          (x_j, y_j, y'_j)  ~  Uniform(B)
17:          z_j  ~  π_t(· | x_j)
18:          I^(y)_j   ←  P(y_j ≻ z_j | x_j)
19:          I^(y')_j  ←  P(y'_j ≻ z_j | x_j)
20:          D_t ← D_t ∪ { (x_j, y_j, y'_j, I^(y)_j, I^(y')_j) }
21:      end for
22:      ▷ ── Step A : OMD update + on-policy proximal regularizer ──
23:      π_{t+1} ← argmin_{π ∈ Π}
                     E_{(x, y, y', I^(y), I^(y')) ∼ D_t}
                       [ ( h_t(π, x, y, y') − η⁻¹(I^(y) − I^(y')) )² ]
                   − α · E_{(x̃, z̃) ∼ D_t'} [ log π(z̃ | x̃) ]
24:      ▷ ── Step B : single-max exploration oracle for adversary ──
25:      π̂_{t+1} ← argmax_{π̃ ∈ Π}
                     s · E_{x ∼ d_0,  z ∼ π̃(· | x)}
                          [ log π_{t+1}(z | x) − log π_t(z | x) ]
                   − β · E_{x ∼ d_0} [ KL( π̃(· | x) ‖ π_t(· | x) ) ]
26:  end for
27:  return  π̄_T = (1/T) Σ_{s=1}^T π_s
─────────────────────────────────────────────────────────────────────
```

</details>

## References

- Nan et al., [Efficient Exploration for Iterative Nash Preference Optimization](https://openreview.net/forum?id=MkGCt28yKg) (ICLR 2027).
- [Original ENPO specification and derivation](https://github.com/ntlfi/ENPO/blob/83728a4ecddb384d2141e6388a8eb64e72cb9b91/algos/specs/enpo.md).
