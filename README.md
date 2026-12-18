<p align="center">
  <img src="assets/enpo.svg" width="100%" alt="ENPO · ICLR 2027 · Learner and explorer">
</p>

<h2 align="center">Efficient Exploration for Iterative Nash Preference Optimization</h2>

<p align="center">
  Tianlong Nan · Xiaopeng Li · Christian Kroer · Tianyi Lin
</p>

<p align="center">
  <strong><a href="https://openreview.net/pdf?id=MkGCt28yKg">Paper</a></strong> &nbsp;·&nbsp;
  <a href="https://openreview.net/forum?id=MkGCt28yKg">OpenReview</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2606.01382">arXiv version</a><br>
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#explore-the-results">Interactive&nbsp;report</a> &nbsp;·&nbsp;
  <strong><a href="#training">Start&nbsp;training</a></strong> &nbsp;·&nbsp;
  <a href="#citation">Cite</a> &nbsp;·&nbsp;
  <a href="assets/enpo-share.png">Share&nbsp;graphic</a>
</p>

## Introduction

Preference alignment is central to improving large language models, but standard
reward-based formulations can be restrictive when human preferences are cyclic
or non-transitive. Nash Learning from Human Feedback (NLHF) addresses this
limitation by modeling alignment as a preference game and targeting a Nash
equilibrium. However, the learning-theoretic foundations of scalable NLHF remain
limited. Existing regret guarantees require training a general preference model
and solving minimax oracles, while iterative NLHF methods are easier to
implement but lack regret guarantees.

In this paper, we study online iterative NLHF and identify **exploration** as
the key obstacle. First, we show that standard iterative NLHF can suffer an
exponential dependence on the KL-regularization parameter, revealing that
implicit exploration through policy updates is insufficient for efficient
exploration. Second, we propose **Exploratory Nash Policy Optimization (ENPO)**,
which combines SFT-based regularization with adversarial policy exploration.
ENPO eliminates the *exponential dependency* without using minimax oracles or
explicit preference model estimation.

Additionally, we present another theoretical algorithm, **Bonus-explorer ENPO
(BENPO)**, with an explicit exploration mechanism. It uses additional oracles
but can guarantee an $O(\log T)$ regret bound. A practical algorithm, **Direct
ENPO (DENPO)**, was implemented for LLM fine-tuning.

## Results

On Llama-3-8B-Instruct, DENPO reaches **58.33%** on AlpacaEval 2,
**4.64 percentage points** above INPO at their respective best tested
settings. On Qwen3-8B, the **explorer** reaches **82.90%**, beating the
learner by **4.03 points** in the same run.

![AlpacaEval 2 length-controlled win rates. Llama base 34.83%, INPO 53.69%, DENPO learner 58.33%. Qwen base 71.21%, DENPO learner 78.87%, explorer 82.90%.](results/ae2-comparison.svg)

Length-controlled win rates at iteration 3, judged by GPT-4o mini. The
[Llama sweep](results/README.md#step-size-sweep) compares four settings.
On both Llama runs with paired checkpoints, the learner outscored the explorer.

<details>
<summary><strong>Compare all six methods on AlpacaEval 2, MT-Bench and Arena-Hard</strong></summary>

These tables compare iteration 3 with the base model. DENPO, INPO and ONPO
use the same inverse step size, `9.375e-4`. At this setting INPO scores
30.24% on Llama, compared with 53.69% at its best setting. SPPO uses
`1e-3`. Entries with ± give the mean and sample standard deviation over
three runs. Other entries are single observations. All three metrics use
GPT-4o mini as judge. Higher is better.

### Llama-3-8B-Instruct

| Method | AE2-mini LC (%) | MT-Bench | Arena-Hard (%) |
| --- | ---: | ---: | ---: |
| Base | 34.83 | 6.64 | 36.40 |
| DENPO learner | 58.33 ± 1.00 | 7.04 ± 0.09 | 55.10 ± 2.17 |
| INPO | 30.24 ± 2.40 | 5.38 ± 0.35 | 17.67 ± 5.39 |
| ONPO | 57.80 | 7.13 | 45.60 |
| SPPO | 47.46 | 7.13 | 48.60 |
| Iterative DPO | 53.12 | 6.76 | 54.50 |
| XPO | 47.06 ± 1.46 | 6.91 ± 0.06 | 45.33 ± 2.57 |

### Qwen3-8B

| Method | AE2-mini LC (%) | MT-Bench | Arena-Hard (%) |
| --- | ---: | ---: | ---: |
| Base | 71.21 | 7.86 | 90.00 |
| DENPO learner | 78.87 | 8.38 | 91.50 |
| DENPO explorer | 82.90 | 8.52 | 93.50 |
| INPO | 78.44 | 8.13 | 92.70 |
| ONPO | 77.76 | 8.00 | 92.10 |
| SPPO | 78.12 | 8.19 | 92.50 |
| Iterative DPO | 76.81 | 8.02 | 92.50 |
| XPO | 74.89 | 8.18 | 93.20 |

</details>

<details>
<summary><strong>What changes when we turn off the explorer?</strong></summary>

On Llama at iteration 2, the learner reached **56.22%** with the explorer
and **49.44%** without it, with SFT enabled in both cases. In the first
round using a trained explorer, its response beat all five learner samples
on 22.7% of prompts in the measured full run. A separate learner draw did
so on 15.8% in the SFT-only run.

[Four ablations](results/README.md#llama-ablations) · [Explorer diagnostics](results/explorer_coverage.md)

</details>

[Benchmark CSV](results/benchmarks.csv) · [Evaluation settings](results/README.md) · [Sampling and compute costs](results/README.md#sampling-budgets)

## Explore the results

Build an **interactive report** with Python 3 from the repository root.
Open `enpo.html` in a browser to switch models and benchmarks, explore the
Llama step sizes or save a comparison as a PDF. The file works offline
and includes the data and graphics.

```bash
python scripts/report_results.py --html enpo.html
```

## Training

Use [train.py](train.py) for all six methods. Each [algorithm specification](algos/specs/)
includes pseudocode, the training objective and hyperparameters for both models.

[DENPO](algos/specs/enpo.md) · [INPO](algos/specs/inpo.md) · [XPO](algos/specs/xpo.md) · [Iterative DPO](algos/specs/iterative_dpo.md) · [ONPO](algos/specs/onpo.md) · [SPPO](algos/specs/sppo.md)

Try a complete training iteration in a fresh Python 3.11 environment.
The demo trains a tiny random policy on eight local prompts using a tiny
reward model. It saves checkpoints and needs no GPU or model downloads.

```bash
python -m pip install -r requirements/requirements-cpu.txt
python train.py denpo --demo
```

After [GPU setup](TRAINING.md#setup), choose a method and a model.
Add `--dry-run` to inspect any configuration before installing dependencies.

```bash
python train.py denpo --model qwen3 --gpus 8
python train.py inpo --model qwen3 --gpus 8
```

[Training guide](TRAINING.md) · [Custom models and data](TRAINING.md#custom-runs) · [Ablations](TRAINING.md#ablations)

## Citation

```bibtex
@inproceedings{nan2027efficient,
  title={Efficient Exploration for Iterative Nash Preference Optimization},
  author={Nan, Tianlong and Li, Xiaopeng and Kroer, Christian and Lin, Tianyi},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=MkGCt28yKg}
}
```

[Citation metadata](CITATION.cff)
