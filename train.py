#!/usr/bin/env python3
"""Train a chat model with Direct ENPO or one of its five baselines."""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from src.env import LLM_TRAIN_ACCEL, LLM_VLLM_PYTHON, resolve_num_processes, validate_cuda_visibility
from src.options import LLAMA, MODELS, QWEN, runner_parser, validated

METHODS = {
    "denpo": "enpo", "inpo": "inpo", "xpo": "xpo",
    "iterative_dpo": "baseline", "onpo": "baseline", "sppo": "baseline",
}
ALIASES = {"enpo": "denpo", "dpo": "iterative_dpo", "iterative-dpo": "iterative_dpo"}
HELP = """Examples
  python train.py denpo --demo
  python train.py inpo --model qwen3 --dry-run
  python train.py sppo --model llama --gpus 8
  python train.py onpo --model /path/to/chat-model --output runs/onpo
  python train.py xpo --help

Methods: denpo (enpo), inpo, xpo, iterative_dpo (dpo), onpo, sppo.
Run METHOD --help for its training options. Both hyphens and underscores work.
See TRAINING.md for the environment and model requirements."""


def recipe(method, model, oracle):
    """Reported comparison settings. Explicit CLI arguments take precedence."""
    defaults = dict(seed=2, base_model=model)
    if method in ("denpo", "inpo"):
        defaults.update(eta=9.375e-4, tau=6.25e-4)
    if method == "denpo":
        defaults.update(n_completions=2, n_z=4, no_buffer=True,
                        n_pair=2 if model == LLAMA else 1,
                        stepb_init="policy" if model == QWEN else "adversary")
    if METHODS[method] == "baseline":
        defaults["method"] = method
        if method == "iterative_dpo":
            defaults.update(beta=0.05)
        else:
            defaults.update(eta=1066.6667 if method == "onpo" else 1000.0)
        if method == "sppo" and oracle == "pairrm":
            defaults.update(n_completions=5, margin_keep_pct=1.0, max_new_tokens=2048,
                            gradient_accumulation_steps=4, learning_rate=5e-7,
                            lr_scheduler_type="linear", optim="rmsprop", trl_max_prompt_length=512)
    if model == QWEN:
        defaults.update(max_new_tokens=1024, max_length=2048)
    return defaults


def parse(argv):
    top = argparse.ArgumentParser(description=__doc__, epilog=HELP, formatter_class=argparse.RawTextHelpFormatter)
    top.add_argument("method", choices=METHODS, help="training method")
    if not argv or argv[0] in ("--help", "-h"):
        top.print_help()
        raise SystemExit(0)
    method = top.parse_args([ALIASES.get(argv[0], argv[0])]).method
    runner = METHODS[method]
    # Determine defaults before parsing the overrides with the real runner parser.
    flags = []
    for arg in argv[1:]:
        key, sep, val = arg.partition("=")
        flags.append("--" + key[2:].replace("-", "_") + sep + val if key.startswith("--") else arg)
    preset = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    preset.add_argument("--model", "--base_model", default="llama")
    preset.add_argument("--oracle", default="skywork")
    preset.add_argument("--demo", action="store_true")
    profile, _ = preset.parse_known_args(flags)
    model = MODELS.get(profile.model, profile.model)
    p = runner_parser(runner, recipe=True)
    p.prog = f"train.py {method}"
    p.usage = "%(prog)s [--demo] [--model MODEL] [--gpus N] [--output DIR] [options]"
    p.description = "Choose llama, qwen3, a Hugging Face model ID or a local checkpoint. Hyphens and underscores both work."
    launch = p.add_argument_group("launch")
    launch.add_argument("--demo", action="store_true", help="Run a tiny offline CPU training example")
    launch.add_argument("--gpus", type=int, help="Number of GPUs for training and generation, 0 for CPU")
    launch.add_argument("--backend", choices=("transformers", "vllm"), help="Generation engine")
    launch.add_argument("--dry_run", action="store_true", help="Show resolved settings without loading ML packages")
    launch.add_argument("--resume", action="store_true", help="Reuse completed stages of an identical run")
    p.set_defaults(**recipe(method, model, profile.oracle), vllm_tp_size=None)
    if profile.demo:
        p.set_defaults(num_iterations=1, num_prompts=8, max_input_tokens=32, max_new_tokens=8,
                       max_length=64, judge_max_length=64, gradient_accumulation_steps=1,
                       learning_rate=0.001, n_completions=4, gpus=0)
    args = p.parse_args(flags)
    args.base_model = MODELS.get(args.base_model, args.base_model)
    if args.gpus is None:
        try:
            args.gpus = resolve_num_processes()
        except ValueError as exc:
            p.error(str(exc))
    if args.gpus < 0:
        p.error("--gpus must be nonnegative")
    args.backend = args.backend or ("vllm" if args.gpus else "transformers")
    if not args.gpus and args.backend == "vllm":
        p.error("use --backend transformers for CPU generation")
    if args.vllm_tp_size is None:
        args.vllm_tp_size = args.gpus if args.backend == "vllm" else 1
    if args.vllm_tp_size > max(1, args.gpus) or (args.backend == "transformers" and args.vllm_tp_size != 1):
        p.error("tensor parallelism requires vLLM and cannot exceed --gpus")
    pairrm = getattr(args, "oracle", None) == "pairrm"
    if pairrm and not args.gpus:
        p.error("the optional PairRM scorer requires CUDA")
    tag = "demo" if args.demo else {LLAMA: "llama", QWEN: "qwen3"}.get(model, Path(model).name)
    run = "sppo_pairrm" if pairrm else method
    if args.output_dir is None:
        args.output_dir = f"outputs/{tag}/{run}/seed{args.seed}"
    if args.demo:
        root = Path(args.output_dir) / "fixture"
        if args.gpus or any(a.split("=")[0] in ("--model", "--base_model", "--judge_model", "--dataset_name") for a in flags):
            p.error("--demo uses its own CPU model, judge and dataset")
        args.base_model, args.judge_model, args.dataset_name = (str(root / x) for x in ("policy", "judge", "data"))
        if args.num_prompts * min(args.num_iterations, args.prompt_wrap_period or args.num_iterations) > 32:
            p.error("the demo has 32 prompts, reduce --prompts or use --prompt-wrap-period 1")
    return runner, validated(p, runner, args)


def prepare_output(config, resume):
    """Keep cached generations, labels and checkpoints tied to one configuration."""
    root = Path(config["output_dir"])
    manifest = root / "run.json"
    if resume:
        if not manifest.is_file() or json.loads(manifest.read_text()) != config:
            raise ValueError(f"No matching run.json in {root}. Use the original settings or a fresh --output.")
        return
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"{root} is not empty. Use a fresh --output or --resume for the same run.")
    root.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")


def configure(args):
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["LLM_NUM_PROCESSES"] = str(max(1, args.gpus))
    os.environ["ENPO_BACKEND"] = args.backend
    if not args.gpus:
        os.environ.update(CUDA_VISIBLE_DEVICES="", ACCELERATE_USE_CPU="true")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    else:
        validate_cuda_visibility(args.gpus, name="gpus")
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.gpus))))
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices.split(",")[:args.gpus])
        os.environ["ACCELERATE_USE_CPU"] = "false"
    if args.demo:
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    required = ["torch", "transformers", "accelerate", "datasets", "numpy"]
    if args.gpus > 1:
        required.append("deepspeed")
    missing = [name for name in required if not importlib.util.find_spec(name)]
    if missing:
        raise ValueError(f"Missing {', '.join(missing)} in {sys.executable}. See TRAINING.md for setup.")
    if args.gpus:
        import torch
        if torch.cuda.device_count() < args.gpus:
            raise ValueError(f"Requested {args.gpus} GPUs but PyTorch sees {torch.cuda.device_count()}. Check --gpus.")
        if not shutil.which(LLM_TRAIN_ACCEL):
            raise ValueError("Accelerate executable missing. Set LLM_TRAIN_ACCEL or check TRAINING.md.")
    if args.backend == "vllm":
        subprocess.run([LLM_VLLM_PYTHON, "-c", "import vllm"], check=True)
    if getattr(args, "oracle", None) == "pairrm":
        subprocess.run([os.getenv("LLM_PAIRRM_PYTHON", sys.executable), "-c", "import llm_blender"], check=True)


def main(argv=None):
    runner, args = parse(sys.argv[1:] if argv is None else argv)
    config = {"runner": runner, **vars(args)}
    dry_run, resume = config.pop("dry_run"), config.pop("resume")
    if dry_run:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    try:
        configure(args)
        prepare_output(config, resume)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Cannot start training. {exc}") from exc
    if args.demo:
        from src.tiny_demo import prepare
        prepare(Path(args.output_dir) / "fixture")
    importlib.import_module(f"runners.{runner}").main(args)


if __name__ == "__main__":
    main()
