"""Dependency-free argument definitions shared by train.py and the four runners."""
import argparse
import math
from pathlib import Path

from src.train_baseline import add_training_options, validate_training_options

LLAMA = "meta-llama/Meta-Llama-3-8B-Instruct"
QWEN = "Qwen/Qwen3-8B"
MODELS = {"llama": LLAMA, "qwen3": QWEN}


def runner_parser(runner, *, recipe=False):
    p = argparse.ArgumentParser(allow_abbrev=False,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    baseline = runner == "baseline"
    enpo = runner == "enpo"
    if baseline:
        add_training_options(p, include_method=not recipe)
    else:
        p.add_argument("--per_device_train_batch_size", type=int, default=2)
        p.add_argument("--gradient_accumulation_steps", type=int, default=8)
        p.add_argument("--learning_rate", type=float, default=1e-6)
        p.add_argument("--num_train_epochs", type=int, default=1)
        p.add_argument("--max_length", type=int, default=1024)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--post_iter_hook", help="Shell command after each update, with {iter_dir} and {iter}")
    p.add_argument("--base_model", "--model", default=LLAMA, help="Initial chat model")
    p.add_argument("--output_dir", "--output", required=not recipe, help="Run directory")
    p.add_argument("--dataset_name", default="HuggingFaceH4/ultrafeedback_binarized", help="Preference dataset")
    p.add_argument("--num_iterations", "--iterations", type=int, default=3, help="Number of updates")
    p.add_argument("--num_prompts", "--prompts", type=int, default=20000, help="Prompts per iteration")
    p.add_argument("--prompt_wrap_period", type=int, help="Reuse slices after this many iterations")

    gen = p.add_argument_group("generation and scoring")
    gen.add_argument("--max_new_tokens", type=int, default=512)
    gen.add_argument("--max_input_tokens", type=int, default=1024)
    gen.add_argument("--n_completions", type=int, default=8,
                     help="Fresh Step B candidates" if enpo else "Samples per prompt per policy")
    gen.add_argument("--temperature", type=float, default=0.7)
    gen.add_argument("--top_p", type=float, default=0.9)
    gen.add_argument("--vllm_tp_size", type=int, default=8, help="Generation tensor parallelism")
    gen.add_argument("--vllm_gpu_mem_util", type=float, default=0.90)
    gen.add_argument("--judge_model", default="Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M")
    gen.add_argument("--judge_batch_size", type=int, default=8)
    gen.add_argument("--judge_max_length", type=int, default=4096)
    if not enpo:
        gen.add_argument("--margin_keep_pct", type=float, default=0.7)
    if runner in ("enpo", "inpo"):
        p.add_argument("--eta", type=float, default=3.75e-3 if enpo else 7.5e-3, help="Inverse step size")
        p.add_argument("--tau", type=float, default=2.5e-3, help="KL coefficient, smaller than eta")
    if enpo:
        p.add_argument("--m_train_per_iter", type=int, help="Pairs for Step A, defaults to prompt count")
        p.add_argument("--n_pair", type=int, default=1, help="Candidates per side, one is sampled")
        p.add_argument("--n_z", type=int, default=1, help="Comparator responses")
        p.add_argument("--alpha", type=float, default=0.001, help="Set to 0 to remove on-policy SFT")
        p.add_argument("--stepb_init", choices=["adversary", "policy"], default="adversary")
        p.add_argument("--no_explorer", action="store_true", help="Sample twice from the learner, skip Step B")
        p.add_argument("--beta", type=float, default=0.05, help="Step B DPO coefficient")
        p.add_argument("--s_sign", type=float, choices=(-1, 1), default=1.0)
        p.add_argument("--sample_seed", type=int, default=0)
        p.add_argument("--no_buffer", action="store_true", help="Use only fresh pairs")
        p.add_argument("--buffer", dest="no_buffer", action="store_false", help="Replay past pairs")
    elif runner == "xpo":
        p.add_argument("--beta", type=float, default=0.05)
        p.add_argument("--alpha_schedule", help="One alpha per iteration, defaults to the prefix of 1e-5,5e-6,0")
    elif baseline:
        gen.add_argument("--oracle", choices=("skywork", "pairrm"), default="skywork")
        gen.add_argument("--pairrm_batch_size", type=int, default=16)
        gen.add_argument("--trl_max_prompt_length", type=int, help="SPPO pair truncation before caching")
    return p


def validated(p, runner, args):
    """Fail before generation, including on a dry run."""
    for name, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            p.error(f"--{name} must be finite")
    for name in ("num_iterations", "num_prompts", "prompt_wrap_period", "max_input_tokens",
                 "max_new_tokens", "max_length", "vllm_tp_size", "n_completions", "n_pair", "n_z",
                 "judge_batch_size", "judge_max_length", "m_train_per_iter", "pairrm_batch_size",
                 "per_device_train_batch_size", "gradient_accumulation_steps", "num_train_epochs",
                 "learning_rate", "logging_steps", "temperature", "beta"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            p.error(f"--{name} must be positive")
    if not args.base_model.strip() or not args.output_dir.strip() or not args.dataset_name.strip():
        p.error("model, dataset and output directory must be nonempty")
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be between 0 and 4294967295")
    if args.max_length < 2:
        p.error("--max_length must allow at least one prompt token and one response token")
    for name in ("vllm_gpu_mem_util", "top_p", "margin_keep_pct"):
        if not 0 < getattr(args, name, 1) <= 1:
            p.error(f"--{name} must be in (0, 1]")
    if runner in ("inpo", "baseline") and args.n_completions < 2:
        p.error("at least two completions are required to form a pair")
    if runner in ("enpo", "inpo") and not 0 < args.tau < args.eta:
        p.error("require 0 < tau < eta")
    if runner == "enpo":
        if args.n_completions % 2 and not args.no_explorer:
            p.error("--n_completions must be even for the explorer")
        if args.alpha < 0 or args.sample_seed < 0:
            p.error("--alpha and --sample_seed must be nonnegative")
        if args.m_train_per_iter is None:
            args.m_train_per_iter = args.num_prompts
    if runner == "xpo":
        if args.alpha_schedule is None:
            args.alpha_schedule = ",".join(("1e-5", "5e-6", "0")[:args.num_iterations])
        try:
            alphas = list(map(float, args.alpha_schedule.split(",")))
        except ValueError:
            p.error("--alpha_schedule must contain comma-separated numbers")
        if len(alphas) != args.num_iterations or not all(math.isfinite(a) and a >= 0 for a in alphas):
            p.error("provide one nonnegative --alpha_schedule value per iteration, e.g. 1e-5,5e-6,0")
    if runner == "baseline":
        validate_training_options(p, args)
        if args.method != "sppo" and (args.oracle == "pairrm" or args.trl_max_prompt_length is not None):
            p.error("PairRM and TRL truncation are specific to SPPO")
        if args.trl_max_prompt_length is not None and not 0 < args.trl_max_prompt_length < args.max_length:
            p.error("require 0 < trl_max_prompt_length < max_length")
        if not 0 <= args.warmup_ratio <= 1:
            p.error("--warmup_ratio must be in [0, 1]")
    return args


def parse_runner(runner, argv=None):
    parser = runner_parser(runner)
    return validated(parser, runner, parser.parse_args(argv))


def dataset_saved(directory):
    return (Path(directory) / "state.json").is_file()


def checkpoint_saved(directory):
    return any((Path(directory) / name).is_file() for name in
               ("model.safetensors", "model.safetensors.index.json"))
