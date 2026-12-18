#!/usr/bin/env python3
"""Measure DENPO explorer wins and overlap from a saved Step A dataset."""
import argparse
import json
import math
from statistics import fmean, quantiles


def bigrams(text):
    words = text.split()
    return set(zip(words, words[1:]))


def jaccard(y, y_prime):
    left, right = bigrams(y), bigrams(y_prime)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def summarize(rows, tokenizer=None):
    """Return rates over all rows. Ties count as zero for both strict wins."""
    wins = losses = signal = 0
    characters = characters_prime = 0
    overlap = reward_gap = 0.0
    best, nll, nll_prime = [], [], []
    n_z = None
    for i, row in enumerate(rows):
        y, y_prime = row["chosen"], row["rejected"]
        r, r_prime = row["r_chosen"], row["r_rejected"]
        z = row["r_z"]
        if isinstance(z, str):  # Legacy datasets stored the reward list as text.
            z = json.loads(z)
        if n_z is None:
            n_z = len(z)
        if not n_z or len(z) != n_z:
            raise ValueError(f"row {i} has an empty or inconsistent r_z")
        if not all(math.isfinite(v) for v in (r, r_prime, *z)):
            raise ValueError(f"row {i} has a non-finite reward")

        wins += r_prime > r
        losses += r_prime < r
        best.append(r_prime > r and r_prime > max(z))
        reward_gap += r_prime - r
        overlap += jaccard(y, y_prime)
        characters += len(y)
        characters_prime += len(y_prime)
        signal += row["label_chosen"] != row["label_rejected"]

        if tokenizer is not None:
            ids = tokenizer([y, y_prime], add_special_tokens=False)["input_ids"]
            nll.append(-row["logp_t_chosen"] / max(1, len(ids[0])))
            nll_prime.append(-row["logp_t_rejected"] / max(1, len(ids[1])))
            if not (math.isfinite(nll[-1]) and math.isfinite(nll_prime[-1])):
                raise ValueError(f"row {i} has a non-finite log probability")

    n = len(best)
    if not n:
        raise ValueError("empty Step A dataset")
    result = {
        "rows": n,
        "n_z": n_z,
        "y_prime_beats_y": wins / n,
        "y_beats_y_prime": losses / n,
        "y_prime_beats_all": fmean(best),
        "mean_bigram_jaccard": overlap / n,
        "mean_reward_gap": reward_gap / n,
        "mean_characters_y": characters / n,
        "mean_characters_y_prime": characters_prime / n,
        "distinct_label_rate": signal / n,
    }
    if tokenizer is not None:
        # Linear interpolation between order statistics, as in np.percentile.
        p90 = quantiles(nll, n=10, method="inclusive")[8] if n > 1 else nll[0]
        low = [v > p90 for v in nll_prime]
        result.update(
            mean_nll_per_token_y=fmean(nll),
            mean_nll_per_token_y_prime=fmean(nll_prime),
            p90_nll_per_token_y=p90,
            low_coverage_rate=fmean(low),
            best_and_low_coverage_rate=fmean(a and b for a, b in zip(best, low)),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Path to one saved iterN/d_t_full directory")
    parser.add_argument("--tokenizer", help="Local or cached base tokenizer for NLL metrics")
    args = parser.parse_args()

    from datasets import load_from_disk

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    try:
        result = summarize(load_from_disk(args.dataset), tokenizer)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(f"Cannot analyze {args.dataset}: {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
