# Experiment results and settings

The [main tables](../README.md#results) follow the authors’ OpenReview
[iteration-3 comparison](https://openreview.net/forum?id=MkGCt28yKg&noteId=PhuJrO7HGr)
and [four-way ablation](https://openreview.net/forum?id=MkGCt28yKg&noteId=psk486ESYu).

Run the reporting script from the repository root to rebuild the tables
and figures from [benchmarks.csv](benchmarks.csv). The first command adds
a standalone interactive report and uses only the Python standard library.
The second also requires Matplotlib.

```bash
python scripts/report_results.py --html enpo.html --overview results/ae2-comparison.svg
python scripts/report_results.py --plot results/llama.png
```

The script reads recorded evaluations and makes no model or API calls.
This release excludes weights, generated text and benchmark judge pipelines.

## Reading the CSV

Each row records a model, method or output, inverse step size, KL coefficient
`tau` when applicable, run, iteration and evaluation scores. Blank cells mean
that the parameter does not apply or that the score is unavailable in this
release. The base model is iteration 0.

- **Llama-3-8B-Instruct.** DENPO, INPO and XPO combine one original run
  without a fixed seed and two runs with seeds 1 and 2. The three other
  ablation variants use seeds 1, 2 and 3. ONPO, SPPO and iterative DPO use
  seed 2. The new baselines and ablations ran on a second eight-H100 machine.
- **Qwen3-8B.** Each method uses seed 2. DENPO learner and explorer rows
  share a training run. Generation uses `enable_thinking=False`. The Qwen
  limits are 1,024 new tokens and 2,048 training tokens, compared with
  512 and 1,024 for the main Llama runs.
- **Aggregation.** We compute arithmetic means and sample standard deviations
  across runs from the released scores. Single-run results have no error
  bars. Small differences in these results do not establish a ranking.

### Metrics

| Field | Evaluation |
| --- | --- |
| `ae2_mini_lc` | AlpacaEval 2 length-controlled win rate (%), 805 prompts, GPT-4o mini |
| `ae2_turbo_lc` | Historical AlpacaEval 2 length-controlled win rate (%), GPT-4 Turbo |
| `mt_bench` | Mean single-answer score over 80 two-turn questions, GPT-4o mini, 0–10 |
| `arena_hard` | Arena-Hard v0.1 win rate (%) against GPT-4-0314, 500 prompts, GPT-4o mini judge, Bradley–Terry fit without length or style controls |

For the three new Llama baselines, the main comparison uses the separate
iteration-3 MT-Bench grading. For Qwen, the comparison uses the Arena-Hard
fit reported for each method. Refitting with an expanded model pool can shift
scores by a few tenths of a point. The Qwen explorer produced longer answers,
so its small Arena-Hard lead should be interpreted with care. On Llama,
the iteration-3 explorer scored 54.61 and 57.43 on AE2-mini LC for seeds 1
and 2, compared with 57.88 and 59.47 for the corresponding learners.

## Step-size sweep

![Llama AE2-mini LC across four step sizes at iteration 3 and across three iterations at the largest step size.](llama.png)

The left panel compares settings at iteration 3. The right panel tracks the
largest step size through training. Error bars show one sample standard
deviation over three runs. ONPO has one run per setting. Larger steps
correspond to smaller values of 1/η. The two largest steps also use
smaller KL coefficients.

### Llama step sizes at iteration 3

| 1/η | DENPO learner | INPO | ONPO |
| --- | ---: | ---: | ---: |
| 7.5e-3 | 52.03 ± 1.34 | 53.69 ± 0.38 | 56.11 |
| 3.75e-3 | 52.56 ± 3.14 | 52.09 ± 2.59 | 57.41 |
| 1.875e-3 | 57.57 ± 2.86 | 46.25 ± 2.89 | 56.03 |
| 9.375e-4 | 58.33 ± 1.00 | 30.24 ± 2.40 | 57.80 |

DENPO and INPO take the inverse step size as `--eta`. ONPO and SPPO take
the step size directly. Each row pairs the numeric arguments for the same
step size.

| Step relative to default | DENPO and INPO `--eta` | DENPO and INPO `--tau` | ONPO `--eta` |
| ---: | ---: | ---: | ---: |
| 1× | 7.5e-3 | 2.5e-3 | 133.3333 |
| 2× | 3.75e-3 | 2.5e-3 | 266.6667 |
| 4× | 1.875e-3 | 1.25e-3 | 533.3333 |
| 8× | 9.375e-4 | 6.25e-4 | 1066.6667 |

For example, the following commands select the 4× row. Give each configuration
its own output directory. The [SPPO comparison with PairRM](../algos/specs/sppo.md#optional-pairrm-scoring)
uses a separate scoring model. The main tables use Skywork.

```bash
bash scripts/run_enpo.sh --eta 1.875e-3 --tau 1.25e-3 --n_pair 2 --seed 2 --output_dir outputs/denpo_4x
bash scripts/run_inpo.sh --eta 1.875e-3 --tau 1.25e-3 --seed 2 --output_dir outputs/inpo_4x
bash scripts/run_baseline.sh onpo --eta 533.3333 --output_dir outputs/onpo_4x
```

### Llama ablations

| Variant | Iteration 1 | Iteration 2 | Iteration 3 |
| --- | ---: | ---: | ---: |
| DENPO learner | 42.88 ± 3.54 | 56.22 ± 3.56 | 58.33 ± 1.00 |
| SFT only | 42.55 ± 0.61 | 49.44 ± 0.29 | 55.57 ± 3.11 |
| Explorer only | 42.68 ± 0.27 | 57.53 ± 2.70 | 55.57 ± 4.81 |
| Neither | 42.91 ± 1.64 | 49.35 ± 1.55 | 52.75 ± 1.59 |

The table reports AE2-mini LC in percent. All four variants use
1/η = 9.375e-4 and τ = 6.25e-4. The learner update
uses a single pair per prompt. SFT adds an on-policy log-likelihood term.
Turning off exploration draws both sides independently from the learner
and skips Step B. The four comparator responses still come from the learner.

| `bash scripts/run_ablation.sh` argument | SFT α | Second draw | Step B starts from | `--n_pair` |
| --- | ---: | --- | --- | ---: |
| `full` | 0.001 | Explorer | Previous explorer | 2 |
| `sft-only` | 0.001 | Learner | Skipped | 1 |
| `explorer-only` | 0 | Explorer | Current learner | 1 |
| `neither` | 0 | Learner | Skipped | 1 |

The two explorer rows use different initializations and candidate pool sizes
in the recorded runs. To isolate the SFT change in a new experiment, run
`full` with `--stepb_init policy --n_pair 1` and a fresh `--output_dir`
alongside `explorer-only`. The Step B reference stays fixed at the learner
from the start of the iteration for either initialization.

## Sampling budgets

Counts below cover training at 20,000 prompts per iteration for three
iterations. A score is one response evaluated by the Skywork reward model.
A batch can contain many scores. DENPO scores the two selected responses
and four comparators once each and reuses those scores for eight pairwise
comparisons. It ranks the two fresh Step B candidates using log probabilities.

| Training configuration | Generated responses | Reward-model scores |
| --- | ---: | ---: |
| Original Llama DENPO sampling, two candidates per side | 600,000 | 360,000 |
| DENPO with one candidate per side, including Qwen | 480,000 | 360,000 |
| DENPO without explorer, one candidate per side | 360,000 | 360,000 |
| INPO, ONPO, SPPO or iterative DPO, eight candidates | 480,000 | 480,000 |
| XPO, eight candidates from each of two policies | 960,000 | 960,000 |

The original seeded Llama DENPO runs selected one random response from
each pool of two. The smaller pools in `run_enpo.sh` remove the unused draws.
This can change the sampled text even with the same seed. The two settings
use the same number of reward scores. Training the explorer still takes
compute. On the same eight-H100 machine, three Llama iterations including
evaluation took 49.4 GPU-hours for a DENPO rerun and 21.5 for INPO.

## Explorer diagnostics on Qwen

The main Qwen recipe starts Step B from the current learner at β = 0.05.
To check how the explorer changes the training data, compare this run with
β = 0.2 and with a second learner draw. The
[diagnostic table](explorer_coverage.md) reports all three.

```bash
bash scripts/run_qwen3.sh enpo
bash scripts/run_qwen3.sh enpo-weak
bash scripts/run_qwen3.sh enpo-no-explorer
for method in enpo enpo-weak enpo-no-explorer; do
  python scripts/explorer_coverage_stats.py "outputs/qwen3/$method/iter2/d_t_full"
done
```
