"""Iterative DPO, ONPO and SPPO on fresh preference pairs from the current policy."""
import argparse
from pathlib import Path
import random

from src.generation import run_vllm_generate
from src.precompute import run_precompute_logp
from src.score import run_score
from src.train_baseline import add_training_options, run_train_baseline, validate_training_options


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_training_options(p)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--base_model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--dataset_name", default="HuggingFaceH4/ultrafeedback_binarized")
    p.add_argument("--num_iterations", type=int, default=3)
    p.add_argument("--num_prompts", type=int, default=20000)
    p.add_argument("--prompt_wrap_period", type=int,
                   help="Cycle through this many prompt slices, with fresh responses each round")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_input_tokens", type=int, default=1024)
    p.add_argument("--n_completions", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--vllm_tp_size", type=int, default=8)
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.90)
    p.add_argument("--judge_model", default="Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M")
    p.add_argument("--judge_batch_size", type=int, default=8)
    p.add_argument("--judge_max_length", type=int, default=4096)
    p.add_argument("--margin_keep_pct", type=float, default=0.7)
    p.add_argument("--oracle", choices=("skywork", "pairrm"), default="skywork")
    p.add_argument("--pairrm_batch_size", type=int, default=16)
    p.add_argument("--trl_max_prompt_length", type=int,
                   help="Apply the SPPO reference recipe's pair truncation before caching log-probs")
    args = p.parse_args(argv)
    validate_training_options(p, args)
    if args.n_completions < 2 or not 0 < args.margin_keep_pct <= 1:
        p.error("require at least two completions and 0 < margin_keep_pct <= 1")
    if args.num_iterations < 1 or args.num_prompts < 1:
        p.error("num_iterations and num_prompts must be positive")
    if args.prompt_wrap_period is not None and args.prompt_wrap_period < 1:
        p.error("prompt_wrap_period must be positive")
    if args.method != "sppo" and (args.oracle == "pairrm" or args.trl_max_prompt_length is not None):
        p.error("PairRM and TRL truncation are specific to SPPO")
    if args.trl_max_prompt_length is not None and not 0 < args.trl_max_prompt_length < args.max_length:
        p.error("require 0 < trl_max_prompt_length < max_length")
    return args


def truncate_pair(example, tok, max_length, max_prompt_length):
    """Apply the reference SPPO recipe's TRL-style shortening before log-prob caching."""
    def ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    prompt = ids(example["prompt"])
    responses = {k: ids(example[k]) + [tok.eos_token_id] for k in ("chosen", "rejected")}
    longer = max(map(len, responses.values()))
    changes = {}
    if len(prompt) + longer > max_length and len(prompt) > max_prompt_length:
        prompt = prompt[-max_prompt_length:]
        changes["prompt"] = tok.decode(prompt, skip_special_tokens=False)
    if len(prompt) + longer > max_length:
        keep = max_length - max_prompt_length
        for field, tokens in responses.items():
            if len(tokens) > keep:
                cut = tokens[:keep]
                if cut[-1] == tok.eos_token_id:
                    cut = cut[:-1]
                changes[field] = tok.decode(cut, skip_special_tokens=False)
    return {**example, **changes}


def collect_pairs(args, tok, policy, iteration, directory):
    from src.prompts import load_prompts, truncate_prompts

    pairs = directory / "preference_data"
    if not (pairs / "state.json").is_file():
        index = iteration - 1
        if args.prompt_wrap_period:
            index %= args.prompt_wrap_period
        prompts, instructions, messages = load_prompts(
            args.dataset_name, args.num_prompts, tok, index * args.num_prompts)
        completions = directory / "completions.json"
        if not completions.is_file():
            truncated, _ = truncate_prompts(prompts, tok, args.max_input_tokens)
            run_vllm_generate(
                model=policy, prompts=truncated, iter_dir=str(directory),
                n=args.n_completions, temperature=args.temperature, top_p=args.top_p,
                max_new_tokens=args.max_new_tokens, max_input_tokens=args.max_input_tokens,
                tp_size=args.vllm_tp_size, gpu_mem_util=args.vllm_gpu_mem_util,
                tokenizer=args.base_model, seed=args.seed + 100 * iteration,
            )
        if args.oracle == "pairrm":
            from src.score_pairrm import run_score_pairrm

            run_score_pairrm(prompts, instructions, messages, str(completions), str(directory),
                             keep_pct=args.margin_keep_pct, batch_size=args.pairrm_batch_size)
        else:
            run_score(prompts, instructions, messages, str(completions), str(directory),
                      judge_model=args.judge_model, margin_keep_pct=args.margin_keep_pct,
                      judge_batch_size=args.judge_batch_size, judge_max_length=args.judge_max_length,
                      save_win_rates=args.method == "sppo")

    if args.trl_max_prompt_length is None:
        return pairs
    from datasets import load_from_disk

    shortened = directory / "preference_data_trl_trunc"
    if not (shortened / "state.json").is_file():
        dataset = load_from_disk(str(pairs)).map(truncate_pair, fn_kwargs={
            "tok": tok, "max_length": args.max_length, "max_prompt_length": args.trl_max_prompt_length,
        })
        dataset.save_to_disk(str(shortened))
    return shortened


def update(args, pairs, *, anchor, start, output, phase):
    """Cache the anchor on this round's pairs, then fit one model starting from start."""
    if any((output / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
        return str(output)
    data = pairs.parent / f"preference_data_anchor_{phase}"
    if not (data / "state.json").is_file():
        run_precompute_logp(
            model_path=anchor, dataset_dir=str(pairs), output_dataset_dir=str(data),
            logp_chosen_field="logp_anchor_chosen", logp_rejected_field="logp_anchor_rejected",
            max_length=args.max_length,
        )
    run_train_baseline(
        args, policy_path=start, preference_data_dir=str(data), output_dir=str(output),
        wandb_run_name=f"{Path(args.output_dir).name}-{pairs.parent.name}-{phase}",
    )
    return str(output)


def run(args, tok):
    policy = auxiliary = args.base_model
    for iteration in range(1, args.num_iterations + 1):
        directory = Path(args.output_dir) / f"iter{iteration}"
        directory.mkdir(parents=True, exist_ok=True)
        print(f"[{args.method}] iteration {iteration}, sampling from {policy}", flush=True)
        pairs = collect_pairs(args, tok, policy, iteration, directory)
        if args.method == "onpo":
            # Both updates use the same pairs. Each starts at its own anchor.
            auxiliary = update(args, pairs, anchor=auxiliary, start=auxiliary,
                               output=directory / "aux", phase="aux")
            policy = update(args, pairs, anchor=auxiliary, start=auxiliary,
                            output=directory / "policy", phase="policy")
        else:
            anchor = args.base_model if args.method == "iterative_dpo" else policy
            policy = update(args, pairs, anchor=anchor, start=policy,
                            output=directory, phase="policy")
    return policy


def main():
    args = parse_args()
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = run(args, AutoTokenizer.from_pretrained(args.base_model))
    print(f"Final policy saved in {policy}")


if __name__ == "__main__":
    main()
