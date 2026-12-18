"""Subprocess wrapper around workers/train_xpo.py (accelerate launch)."""
import os
import subprocess

from src.env import REPO_ROOT, accelerate_prefix, hf_offline_env


WORKER_TRAIN_XPO = os.path.join(REPO_ROOT, "workers", "train_xpo.py")


def run_train_xpo(
    *,
    policy_path: str,
    preference_data_dirs,
    output_dir: str,
    beta: float,
    alpha: float,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 1e-6,
    num_train_epochs: int = 1,
    max_length: int = 1024,
    wandb_run_name: str | None = None,
    num_processes: int | None = None,
    seed: int = 42,
):
    """Train one XPO iteration on the cumulative preference buffer."""
    env = hf_offline_env()

    print(f"\n[Train XPO] policy={policy_path}, β={beta}, α={alpha}, "
          f"buffer dirs={len(list(preference_data_dirs))}", flush=True)

    cmd = [
        *accelerate_prefix(num_processes, env),
        WORKER_TRAIN_XPO,
        "--policy_path",                 policy_path,
        "--output_dir",                  output_dir,
        "--beta",                        str(beta),
        "--alpha",                       str(alpha),
        "--per_device_train_batch_size", str(per_device_train_batch_size),
        "--gradient_accumulation_steps", str(gradient_accumulation_steps),
        "--learning_rate",               str(learning_rate),
        "--num_train_epochs",            str(num_train_epochs),
        "--max_length",                  str(max_length),
        "--seed",                        str(seed),
    ]
    if wandb_run_name:
        cmd += ["--wandb_run_name", wandb_run_name]
    cmd += ["--preference_data_dirs"] + list(preference_data_dirs)

    subprocess.run(cmd, env=env, check=True)
