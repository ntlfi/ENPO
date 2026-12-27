# ENPO · Game-theoretic LLM post-training

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-00746B)](https://openreview.net/forum?id=MkGCt28yKg) &nbsp; [**Paper (PDF)**](https://arxiv.org/pdf/2606.01382) · [**NashBench · Interactive results**](https://ntlfi.github.io/ENPO/)

**ENPO** is a unified framework for implementing and comparing preference
optimization algorithms. All five methods share a [training interface](train.py),
so you can switch algorithms while keeping the base model, prompt dataset,
and preference judge fixed.

[Methods](#methods) · [Start training](#training) · [Add a method](#add-a-method) · [Results](#results)

## Methods

Nash learning from human feedback (NLHF) treats alignment as a game.
Two policies answer the same prompt, and a judge compares their responses.
Nash learning methods differ in how they choose an opponent and turn
that feedback into a policy update. We include iterative DPO for comparison.

| Method | Argument to `train.py` | How the policy learns |
| --- | --- | --- |
| [DENPO](algos/specs/enpo.md) | `denpo` | Trains a learner against an explorer that adapts to the learner’s updates. |
| [INPO](algos/specs/inpo.md) | `inpo` | Uses self-play and a mirror descent update anchored to the current and initial policies. |
| [Iterative DPO](algos/specs/iterative_dpo.md) | `iterative_dpo` | Fits fresh preference pairs each iteration while keeping the initial model as the reference. |
| [ONPO](algos/specs/onpo.md) | `onpo` | Updates an auxiliary policy and then the sampling policy using the same preference pairs. |
| [SPPO](algos/specs/sppo.md) | `sppo` | Learns from estimated win rates against the full pool of sampled responses. |

Select a method to see its pseudocode, objective, hyperparameters, and
any differences from the original paper.

## Training

### Try a method on CPU

From the repository root, use a fresh Python 3.11 environment. The demo
trains a tiny model for one iteration on eight local prompts and saves a
checkpoint. It requires no GPU or model downloads.

```bash
python -m pip install -r requirements/requirements-cpu.txt
python train.py inpo --demo
```

Replace `inpo` with any method in the table. Use `python train.py inpo --help`
to see the options for that method.

### Train on GPUs

After [GPU setup](TRAINING.md#setup), choose a method and a base model.
For example, change just the method name to compare INPO and ONPO
on Qwen3-8B. Each command saves its checkpoints in a separate directory.

```bash
python train.py inpo --model qwen3 --gpus 8
python train.py onpo --model qwen3 --gpus 8
```

Use `--model llama` for Llama-3-8B-Instruct or supply a
[custom model and dataset](TRAINING.md#custom-runs). Append `--dry-run`
to inspect the settings with Python alone.

The GPU presets use 20,000 fresh UltraFeedback prompts per iteration
for three iterations. Check [sampling budgets](results/README.md#sampling-budgets)
when comparing compute costs. DENPO and INPO take the inverse step size
as `--eta`, while ONPO and SPPO take the step size directly.

## Add a method

- **Change the objective.** For a method that uses fresh preference pairs,
  start with the [pairwise losses](workers/baseline_losses.py) and see how
  the [trainer](workers/train_baseline.py) applies them.
- **Change the opponent or sampling procedure.** The [training loops](runners/)
  coordinate response generation, scoring, and policy updates. Compare
  [self-play](runners/inpo.py) with the [learner and explorer](runners/enpo.py).
- **Expose the method through the shared interface.** Register the method and
  its defaults in [train.py](train.py), update the [option parser](src/options.py)
  and [trainer options](src/train_baseline.py) as needed, and add a
  [specification](algos/specs/) and [tests](tests/).

## Results

The tables compare the base model with checkpoints after three iterations.
GPT-4o mini judges all three benchmarks. **AE2-mini LC** is the
length-controlled win rate on AlpacaEval 2. Higher scores are better.
Values with ± show the mean and sample standard deviation across three
trials. Other values are single observations.

DENPO, INPO, and ONPO use the same inverse step size, `9.375e-4`, and SPPO
uses `1e-3`. In the [Llama step-size sweep](results/README.md#step-size-sweep),
INPO scores 30.24% on AlpacaEval 2 at the shared setting and 53.69% at
its best tested setting.

### Llama-3-8B-Instruct

| Method | AE2-mini LC (%) | MT-Bench | Arena-Hard (%) |
| --- | ---: | ---: | ---: |
| Base | 34.83 | 6.64 | 36.40 |
| DENPO learner | 58.33 ± 1.00 | 7.04 ± 0.09 | 55.10 ± 2.17 |
| INPO | 30.24 ± 2.40 | 5.38 ± 0.35 | 17.67 ± 5.39 |
| ONPO | 57.80 | 7.13 | 45.60 |
| SPPO | 47.46 | 7.13 | 48.60 |
| Iterative DPO | 53.12 | 6.76 | 54.50 |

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

[Benchmark CSV](results/benchmarks.csv) · [Evaluation settings](results/README.md) · [Sampling budgets](results/README.md#sampling-budgets)

<details>
<summary><strong>DENPO learner and explorer comparisons</strong></summary>

![AlpacaEval 2 length-controlled win rates. Llama base 34.83%, INPO 53.69%, DENPO learner 58.33%. Qwen base 71.21%, DENPO learner 78.87%, explorer 82.90%.](results/ae2-comparison.svg)

At the best tested Llama settings, the DENPO learner scores 58.33% on
AlpacaEval 2, 4.64 percentage points above INPO. On both Llama trials with
paired checkpoints, the learner outscored the explorer. On Qwen3-8B, the
explorer scores 82.90%, 4.03 points above the learner.

On Llama at iteration 2, the learner reached 56.22% with the explorer and
49.44% without it, with SFT enabled in both cases. In the first round using
a trained explorer, its response beat all five learner samples on 22.7% of
prompts. An extra learner sample did so on 15.8% of prompts with SFT alone.

[Four ablations](results/README.md#llama-ablations) · [Explorer diagnostics](results/explorer_coverage.md)

</details>

## Explore the results

[Open NashBench](https://ntlfi.github.io/ENPO/) to rank checkpoints by
benchmark, compare two methods, view training curves, and export results.
The leaderboard shows the best observed score for each method and inverse
step size. The curves show the mean across trials. You can also generate
training commands and compare your own scores locally in the browser.

For a standalone offline summary, run this command with Python 3 from the
repository root, then open `enpo.html` in a browser.

```bash
python scripts/report_results.py --html enpo.html
```

## Citation

Please cite the original papers for the methods you use. Each
[algorithm specification](algos/specs/) links to the relevant work.

**ENPO and DENPO** · [Paper](https://openreview.net/pdf?id=MkGCt28yKg) · [OpenReview](https://openreview.net/forum?id=MkGCt28yKg) · [arXiv version](https://arxiv.org/abs/2606.01382) · [Citation metadata](CITATION.cff)
