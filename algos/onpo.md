# Optimistic Nash Policy Optimization (ONPO)

ONPO makes **two updates on the same preference pairs**. One updates an
auxiliary policy. The second starts from that updated auxiliary policy and
produces the model that generates responses in the next round.

## Run

From the repository root, choose a [CPU demo](../TRAINING.md#cpu-demo)
or a [GPU run](../TRAINING.md#setup).

```bash
python train.py onpo --demo
python train.py onpo --model llama --gpus 8
python train.py onpo --model qwen3 --gpus 8
```

## One iteration

The [runner](../runners/baseline.py) initializes the sampling policy $\pi_1$
and the auxiliary policy $q_1$ from the same base model. In each GPU round,
$\pi_t$ generates eight responses for each of 20,000 fresh prompts.
[Skywork scoring](../workers/score.py) pairs the highest-scoring response
$w$ with the lowest-scoring response $l$, skips all-tied prompts and
retains the 70% of pairs with the largest score gaps.

The [trainer](../workers/train_baseline.py) takes one epoch per update.
Each update starts from a copy of its anchor and uses the anchor's cached
log probabilities.

| Update | Initialization and frozen anchor | Output | Used for |
| --- | --- | --- | --- |
| Auxiliary | $q_t$ | $q_{t+1}$ in `aux/` | Current policy update and next auxiliary update |
| Policy | $q_{t+1}$ | $\pi_{t+1}$ in `policy/` | Next round's generation |

## Objective

Write $\Delta_p=\log p(w\mid x)-\log p(l\mid x)$ for prompt $x$. Both
updates minimize the mean of the same [per-pair loss](../workers/baseline_losses.py).
For trainable policy $p$ and frozen anchor $q$, it is

$$
\ell(p;q)=\left(\Delta_p-\Delta_q-\frac{\eta}{2}\right)^2.
$$

`--eta` takes the step size directly. The default `1066.6667` corresponds
to inverse step size `9.375e-4` in the [matched comparison](../results/README.md#step-size-sweep).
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

**Reference** — Zhang et al., [Improving LLM General Preference Alignment via Optimistic Online Mirror Descent](https://arxiv.org/abs/2502.16852) (2025).
