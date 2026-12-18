#!/usr/bin/env python3
"""
Scalar-reward judge worker. Run via:

    accelerate launch --num_processes 8 workers/score.py \
        --judge_model Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M \
        --prompts_file iter_dir/prompts.json \
        --completions_file iter_dir/completions.json \
        --output_dir iter_dir \
        --margin_keep_pct 0.7

Produces:
    iter_dir/preference_data/   HF dataset with {prompt, chosen, rejected}
    iter_dir/judge_stats.json   counts + margin distribution

With --save_win_rates (SPPO), each row also gets p_hat_chosen and p_hat_rejected, the
response's win rate over the K samples, and all K scores are saved to iter_dir/scores.json.
"""
import argparse
import json
import math
import os
import sys
from datetime import timedelta

import numpy as np
import torch
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.utils import gather_object
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workers.baseline_losses import win_rates_from_scores


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--judge_model",        required=True)
    p.add_argument("--prompts_file",       required=True)
    p.add_argument("--completions_file",   required=True)
    p.add_argument("--output_dir",         required=True)
    p.add_argument("--judge_batch_size",   type=int,   default=8)
    p.add_argument("--judge_max_length",   type=int,   default=4096)
    p.add_argument("--margin_keep_pct",    type=float, default=0.7)
    p.add_argument("--save_win_rates",     action="store_true",
                   help="Add p_hat_chosen/p_hat_rejected columns and write scores.json")
    return p.parse_args()


def score_rows(args, accelerator, num_rows, get_row):
    """Score each (messages, candidates) row on one rank and restore row order.

    Only materialize one minibatch of rendered conversations at a time. Keep
    the boundaries of each row, including those split across minibatches.
    """
    if num_rows < 1 or args.judge_batch_size < 1:
        raise ValueError("Reward scoring requires nonempty data and a positive batch size")
    if accelerator.is_main_process:
        print(f"\n[Judge] Loading {args.judge_model} on {accelerator.num_processes} ranks")

    judge_tokenizer = AutoTokenizer.from_pretrained(args.judge_model)
    if judge_tokenizer.pad_token is None:
        judge_tokenizer.pad_token = judge_tokenizer.eos_token
    # Keep the assistant response when long inputs exceed the judge window.
    judge_tokenizer.truncation_side = "left"

    judge_model = AutoModelForSequenceClassification.from_pretrained(
        args.judge_model,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        num_labels=1,
        attn_implementation="sdpa",
    ).to(accelerator.device)
    judge_model.config.pad_token_id = judge_tokenizer.pad_token_id
    judge_model.eval()

    def score_batch(texts):
        # apply_chat_template already inserts the judge's special tokens.
        enc = judge_tokenizer(
            texts, add_special_tokens=False, return_tensors="pt", padding=True,
            truncation=True, max_length=args.judge_max_length,
        ).to(accelerator.device)
        with torch.no_grad():
            logits = judge_model(**enc).logits.squeeze(-1)
        scores = logits.float().cpu().tolist()
        if len(scores) != len(texts) or not all(map(math.isfinite, scores)):
            raise ValueError("Expected one finite reward per completion")
        return scores

    batch, flat_scores, boundaries = [], [], []
    for i in range(accelerator.process_index, num_rows, accelerator.num_processes):
        messages, candidates = get_row(i)
        if not candidates:
            raise ValueError(f"No completions for prompt {i}")
        boundaries.append((i, len(candidates)))
        for response in candidates:
            full = messages + [{"role": "assistant", "content": response}]
            batch.append(judge_tokenizer.apply_chat_template(full, tokenize=False))
            if len(batch) == args.judge_batch_size:
                flat_scores.extend(score_batch(batch))
                batch.clear()
    if batch:
        flat_scores.extend(score_batch(batch))

    local, start = [], 0
    for i, width in boundaries:
        local.append((i, flat_scores[start:start + width]))
        start += width
    all_paired = sorted(gather_object(local), key=lambda x: x[0])
    return [s for _, s in all_paired]


def score_with_reward_model(message_lists, completions, args, accelerator):
    if len(completions) != len(message_lists):
        raise ValueError("Expected one completion pool per prompt")
    return score_rows(args, accelerator, len(message_lists), lambda i: (message_lists[i], completions[i]))


def build_dataset_from_scores(prompts, completions, scores, keep_pct, save_win_rates=False):
    """Build (prompt, chosen, rejected) pairs from K-score lists.
    Drop bottom (1 - keep_pct) by margin."""
    pairs = []
    skipped_tied = 0
    for prompt, comps, scs in zip(prompts, completions, scores, strict=True):
        if len(comps) != len(scs):
            raise ValueError("Expected one reward per completion")
        if not scs or len(set(scs)) < 2:
            skipped_tied += 1
            continue
        ci = int(np.argmax(scs))
        ri = int(np.argmin(scs))
        if ci == ri:
            skipped_tied += 1
            continue
        margin = float(scs[ci] - scs[ri])
        pair = {
            "prompt":   prompt,
            "chosen":   comps[ci],
            "rejected": comps[ri],
            "margin":   margin,
        }
        if save_win_rates:
            p_hat = win_rates_from_scores(scs)
            pair["p_hat_chosen"]   = float(p_hat[ci])
            pair["p_hat_rejected"] = float(p_hat[ri])
        pairs.append(pair)

    n_before = len(pairs)
    if not n_before:
        raise ValueError("No preference pairs survived. All scores tied. Try more prompts or completions.")
    if 0.0 < keep_pct < 1.0 and pairs:
        pairs.sort(key=lambda x: x["margin"], reverse=True)
        pairs = pairs[:max(1, int(round(len(pairs) * keep_pct)))]
    n_after = len(pairs)

    margins = [p["margin"] for p in pairs]
    stats = {
        "n_input":          len(prompts),
        "n_skipped_tied":   skipped_tied,
        "n_before_filter":  n_before,
        "n_after_filter":   n_after,
        "margin_min":       float(min(margins)) if margins else 0.0,
        "margin_max":       float(max(margins)) if margins else 0.0,
        "margin_mean":      float(np.mean(margins)) if margins else 0.0,
        "margin_threshold": float(min(margins)) if margins else 0.0,
    }
    columns = ["prompt", "chosen", "rejected"]
    if save_win_rates:
        columns += ["p_hat_chosen", "p_hat_rejected"]
    records = [{c: p[c] for c in columns} for p in pairs]
    return Dataset.from_list(records), stats


def main():
    args = parse_args()
    init_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=2))
    accelerator = Accelerator(kwargs_handlers=[init_kwargs])

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    with open(args.prompts_file) as f:
        pdata = json.load(f)
    prompts       = pdata["prompts"]
    message_lists = pdata["message_lists"]
    with open(args.completions_file) as f:
        completions = json.load(f)

    K = len(completions[0]) if completions else 0
    if accelerator.is_main_process:
        print(f"[Loaded] {len(prompts)} prompts × K={K} completions")

    scores = score_with_reward_model(message_lists, completions, args, accelerator)
    dataset, stats = build_dataset_from_scores(
        prompts, completions, scores, args.margin_keep_pct,
        save_win_rates=args.save_win_rates)

    if accelerator.is_main_process:
        print(f"[Dataset] {stats['n_input']} prompts → "
              f"{stats['n_before_filter']} pairs after dedup ({stats['n_skipped_tied']} tied) → "
              f"{stats['n_after_filter']} pairs after margin filter "
              f"(keep top {args.margin_keep_pct:.0%})")
        print(f"[Margin]  min={stats['margin_min']:.3f}  "
              f"mean={stats['margin_mean']:.3f}  "
              f"max={stats['margin_max']:.3f}  "
              f"kept-threshold={stats['margin_threshold']:.3f}")
        dataset.save_to_disk(os.path.join(args.output_dir, "preference_data"))
        if args.save_win_rates:
            with open(os.path.join(args.output_dir, "scores.json"), "w") as f:
                json.dump(scores, f)
        with open(os.path.join(args.output_dir, "judge_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
