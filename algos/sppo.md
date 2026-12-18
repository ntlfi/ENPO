# Self-Play Preference Optimization (SPPO)

SPPO estimates how often each response would win against other samples
from the same policy. It uses those win rates to set a separate training
target for each response in the selected pair.

## Run

From the repository root, choose a [CPU demo](../TRAINING.md#cpu-demo)
or a [GPU run](../TRAINING.md#setup).

```bash
python train.py sppo --demo
python train.py sppo --model llama --gpus 8
python train.py sppo --model qwen3 --gpus 8
```

## One iteration

1. The [runner](../runners/baseline.py) draws $K=8$ responses per prompt
   from the current policy $\pi_t$ on 20,000 fresh prompts in each GPU round.
2. [Skywork scoring](../workers/score.py) assigns a score $s(y)$ to each
   response. For each candidate, average its predicted win probability
   against all $K$ responses, including a self-comparison worth $1/2$.
3. Keep the highest- and lowest-scoring responses $w$ and $l$ with their
   estimated win rates. Skip all-tied prompts and retain the 70% of pairs
   with the largest score gaps.
4. Cache the log probabilities under $\pi_t$ and train a copy of $\pi_t$
   for one epoch on this round's pairs.

## Objective

For a prompt $x$, let $\sigma$ be the logistic sigmoid. The
[win-rate estimator](../workers/baseline_losses.py) is

$$
\hat p(y)=\frac{1}{K}\sum_{j=1}^K\sigma\left(s(y)-s(y_j)\right).
$$

The [trainer](../workers/train_baseline.py) minimizes the mean of the
following per-pair loss, using the step size `--eta 1000`.

$$
\ell_t(\pi)=\sum_{y\in\{w,l\}}
\left(\log\frac{\pi(y\mid x)}{\pi_t(y\mid x)}
-\eta\left(\hat p(y)-\frac12\right)\right)^2.
$$

Both targets depend on the full response pool. The trainer adds the
winner's and loser's squared errors before averaging across pairs.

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

PairRM requires CUDA. Install the [PairRM dependencies](../requirements/requirements-llm_pairrm.txt)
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
for Llama. The [reported comparison](../README.md#results) uses Skywork.

**Reference** — Wu et al., [Self-Play Preference Optimization for Language Model Alignment](https://arxiv.org/abs/2405.00675) (2024).
