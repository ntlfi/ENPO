# What does the explorer sample?

Iteration 2 is the first round in which DENPO samples from a trained explorer.
For each prompt, the learner generates a response `y` and four more responses
`z`. The explorer generates `y′`. With `--no_explorer`, the learner also generates
`y′` in a separate draw. The training reward model scores all six responses.

## Iteration 2 results

Each row is one run on 20,000 UltraFeedback prompts. A strict win requires a
higher Skywork score. Ties stay in the denominator. The last column averages
the Jaccard similarity of the two responses' sets of whitespace-delimited word
bigrams. Two empty sets have similarity one.

| Model | SFT | Explorer | Seed | y′ beats y | y′ beats all five | Bigram overlap |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Llama-3-8B-Instruct | On | Off | 2 | 49.2% | 15.8% | 21.3% |
| Llama-3-8B-Instruct | On | β = 0.05 | 1 | 55.3% | 22.7% | 19.8% |
| Llama-3-8B-Instruct | Off | Off | 2 | 48.9% | 16.1% | 20.9% |
| Llama-3-8B-Instruct | Off | β = 0.05 | 2 | 55.7% | 23.0% | 19.5% |
| Qwen3-8B | On | Off | 2 | 47.1% | 15.0% | 26.3% |
| Qwen3-8B | On | β = 0.2 | 2 | 52.4% | 20.5% | 24.3% |
| Qwen3-8B | On | β = 0.05 | 2 | 58.4% | 27.0% | 21.9% |

These comparisons measure the training signal at one iteration. By iteration 3,
the fraction beating all five fell to 15.5% for full DENPO on Llama and 17.0%
for Qwen with β = 0.05. Benchmark scores evaluate the trained checkpoints
separately.

## Recompute the statistics

The runs used `--eta 9.375e-4 --tau 6.25e-4 --no_buffer --n_z 4`. The SFT
coefficient `--alpha` is 0.001 when enabled and zero otherwise. The full Llama
run started Step B from the previous explorer. The Llama run without SFT and
both Qwen explorer runs used `--stepb_init policy`.

For example, run the full Llama configuration and analyze the saved second
iteration in the training environment.

```bash
bash scripts/run_enpo.sh --eta 9.375e-4 --tau 6.25e-4 --seed 1 --n_pair 2 \
  --output_dir outputs/llama_full_seed1
python scripts/explorer_coverage_stats.py outputs/llama_full_seed1/iter2/d_t_full
```

The analysis runs on CPU and reads a local Hugging Face dataset from
[`runners/enpo.py`](../runners/enpo.py). It makes no new judge calls. The
`chosen` and `rejected` columns store `y` and `y′`, respectively, regardless of
their scores. The script uses `r_chosen`, `r_rejected`, and `r_z` for strict
wins and the two `label_*` columns for the fraction of unequal labels. The JSON
fields `y_prime_beats_y`, `y_prime_beats_all`, and `mean_bigram_jaccard` give the
last three columns as fractions. For other values of `--n_z`, the second field
compares against `1 + n_z` learner responses.

Add `--tokenizer meta-llama/Meta-Llama-3-8B-Instruct`, `--tokenizer Qwen/Qwen3-8B`,
or the matching local tokenizer path for likelihood diagnostics. The tokenizer
must already be available locally. The script divides the negative cached
learner log probability (`logp_t_*`, including EOS when appended) by the number
of response tokens before appending EOS, with a minimum denominator of one.
It flags `y′` as low coverage if this value exceeds the 90th percentile for `y`
in the same dataset. The joint rate counts rows where `y′` both passes that
threshold and beats all learner samples, divided by all rows.
