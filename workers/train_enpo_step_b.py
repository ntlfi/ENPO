#!/usr/bin/env python3
"""
ENPO Step B trainer. Runs a sigmoid-DPO surrogate update on a synthetic
preference dataset where the synthetic preferences are derived by ranking K
on-policy candidates from π_t under the scalar reward

    r(x, z) = s · ( log π_{t+1}(z|x) − log π_t(z|x) )

with chosen = argmax_k r and rejected = argmin_k r per prompt. The DPO loss
uses β as the inverse-temperature coefficient and π_t as the reference policy
(its logp's are cached in the dataset's logp_t_chosen / logp_t_rejected
columns). The trainable policy starts from π̂_t or π_t according to the
runner's --stepb_init setting. The trained checkpoint becomes π̂_{t+1}.

This hard-ranked pair objective is a practical surrogate for the KL-regularized
Step B update; it does not establish the exact Gibbs optimum of that objective.

Loss (per row):
    Δ_π   = log π̃(chosen|x) − log π̃(rejected|x)        ← trainable
    Δ_ref = log π_t(chosen|x) − log π_t(rejected|x)      ← cached
    z     = β · (Δ_π − Δ_ref)
    L     = softplus(−z)   (= −log σ(z))

Run via:

    accelerate launch --num_processes 8 workers/train_enpo_step_b.py \\
        --policy_path  /path/to/pi_hat_t              \\
        --output_dir   iter_dir/adversary             \\
        --preference_data_dir  iter_dir/stepb_synth_pref  \\
        --beta 0.05 --num_train_epochs 1
"""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.precompute_logp import response_logp as _sum_logp
from workers.train_common import PairCollator, PairTrainer, train_pairs


class StepBCollator(PairCollator):
    def __init__(self, tokenizer, max_length=1024):
        columns = (
            "logp_t_chosen", "logp_t_rejected",
        )
        super().__init__(tokenizer, columns, max_length)


class StepBTrainer(PairTrainer):
    """Sigmoid-DPO loss with reference π_t (cached logps in dataset). β is the
    spec's KL coefficient — same role as DPO's β: π̃*(z|x) ∝ π_t(z|x)·exp(r/β)."""

    def __init__(self, *, beta: float, **kwargs):
        super().__init__(**kwargs)
        if beta <= 0:
            raise ValueError(f"beta must be > 0; got {beta}")
        self.beta = float(beta)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        logp_pi_c = _sum_logp(
            model,
            inputs["chosen_input_ids"],
            inputs["chosen_attention_mask"],
            inputs["chosen_response_mask"],
        )
        logp_pi_r = _sum_logp(
            model,
            inputs["rejected_input_ids"],
            inputs["rejected_attention_mask"],
            inputs["rejected_response_mask"],
        )

        delta_pi  = logp_pi_c - logp_pi_r                                     # (B,)
        delta_t   = (inputs["logp_t_chosen"] - inputs["logp_t_rejected"]).to(delta_pi)
        z = self.beta * (delta_pi - delta_t)                                  # (B,)
        loss = F.softplus(-z).mean()

        with torch.no_grad():
            self.log_metrics_buffer = {
                "delta_pi_mean":   delta_pi.mean().item(),
                "delta_t_mean":    delta_t.mean().item(),
                "z_mean":          z.mean().item(),
                "beta":            self.beta,
                "logp_pi_chosen":  logp_pi_c.mean().item(),
                "logp_pi_rejected": logp_pi_r.mean().item(),
            }

        if return_outputs:
            return loss, {"delta_pi": delta_pi, "z": z}
        return loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path",         required=True,
                   help="Starting checkpoint for the explorer (π̂_t or π_t).")
    p.add_argument("--output_dir",          required=True)
    p.add_argument("--preference_data_dir", required=True,
                   help="HF dataset with prompt, chosen, rejected, logp_t_chosen, logp_t_rejected.")
    p.add_argument("--beta",                type=float, required=True)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate",       type=float, default=1e-6)
    p.add_argument("--num_train_epochs",    type=int,   default=1)
    p.add_argument("--max_length",          type=int,   default=1024)
    p.add_argument("--warmup_ratio",        type=float, default=0.1)
    p.add_argument("--lr_scheduler_type",   default="cosine")
    p.add_argument("--logging_steps",       type=int,   default=10)
    p.add_argument("--wandb_run_name",      default=None)
    p.add_argument("--seed",                type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()
    train_pairs(
        args, StepBTrainer, StepBCollator,
        beta=args.beta,
    )


if __name__ == "__main__":
    main()
