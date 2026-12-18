"""Shared options and Accelerate launcher for iterative DPO, ONPO and SPPO."""
import math
import os
import subprocess

from src.env import LLM_TRAIN_ACCEL, REPO_ROOT, hf_offline_env, resolve_num_processes


def add_training_options(parser):
    """The runner and worker accept the same training options."""
    parser.add_argument("--method", choices=("iterative_dpo", "onpo", "sppo"), required=True)
    parser.add_argument("--beta", type=float, help="Iterative DPO coefficient")
    parser.add_argument("--eta", type=float, help="ONPO or SPPO step size")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--optim", help="Override the default Transformers optimizer")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2)


def validate_training_options(parser, args):
    if args.method == "iterative_dpo":
        if args.beta is None or not math.isfinite(args.beta) or args.beta <= 0 or args.eta is not None:
            parser.error("iterative_dpo requires positive --beta and no --eta")
    elif args.eta is None or not math.isfinite(args.eta) or args.eta <= 0 or args.beta is not None:
        parser.error(f"{args.method} requires positive --eta and no --beta")


def run_train_baseline(args, *, policy_path, preference_data_dir, output_dir, wandb_run_name):
    env = hf_offline_env()
    cmd = [
        LLM_TRAIN_ACCEL, "launch",
        "--num_processes", str(resolve_num_processes(env=env)),
        "--num_machines", "1", "--mixed_precision", "bf16",
        os.path.join(REPO_ROOT, "workers", "train_baseline.py"),
        "--policy_path", policy_path,
        "--preference_data_dir", preference_data_dir,
        "--output_dir", output_dir,
        "--wandb_run_name", wandb_run_name,
    ]
    for name in ("method", "eta", "beta", "per_device_train_batch_size",
                 "gradient_accumulation_steps", "learning_rate", "num_train_epochs",
                 "max_length", "warmup_ratio", "lr_scheduler_type", "optim",
                 "logging_steps", "seed"):
        value = getattr(args, name)
        if value is not None:
            cmd.extend([f"--{name}", str(value)])
    subprocess.run(cmd, env=env, check=True)
