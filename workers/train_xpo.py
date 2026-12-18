#!/usr/bin/env python3
"""
XPO training worker — Exploratory Preference Optimization (algos/specs/xpo.md).

Run via:

    accelerate launch --num_processes 8 workers/train_xpo.py \
        --policy_path  /path/to/pi_t              \
        --output_dir   iter_dir                   \
        --preference_data_dirs  D1 [D2 D3 ...]    \
        --beta 0.05  --alpha 1e-5                 \
        --num_train_epochs 1

Per-pair loss:
    Δ_π   = log π(chosen) − log π(rejected)        # trainable
    Δ_ref = log π_ref(chosen) − log π_ref(rejected) # PRE-COMPUTED
    L_DPO = softplus( −β · (Δ_π − Δ_ref) )         # = −log σ(...)
    L_OPT = −α · log π(τ̃)                          # τ̃ = chosen if ref_is_chosen else rejected
    L     = L_DPO + L_OPT

The source experiment implementation uses −α·log π(τ̃), while the paper and
reference specification minimize a loss containing +α·log π(τ̃). This is a
sign discrepancy, not a change between ascent and descent conventions.
The source loss is preserved here; see the implementation note in the spec.

The dataset MUST contain (added by upstream score + precompute_logp passes):
  - prompt, chosen, rejected      (strings)
  - ref_is_chosen                 (bool — True iff τ̃ == chosen, else τ̃ == rejected)
  - logp_ref_chosen, logp_ref_rejected   (frozen π_ref log-probs, float)

π_ref is NOT loaded here; it appears only via cached log-probs.
"""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.precompute_logp import response_logp as _sum_logp
from workers.train_common import PairCollator, PairTrainer, train_pairs


class XPOCollator(PairCollator):
    def __init__(self, tokenizer, max_length=1024):
        columns = (
            "logp_ref_chosen", "logp_ref_rejected",
            "ref_is_chosen",
        )
        super().__init__(tokenizer, columns, max_length)


class XPOTrainer(PairTrainer):
    """HF Trainer with loss = DPO sigmoid (β-anchored to π_ref) + optimism bonus on τ̃."""

    def __init__(self, *, beta: float, alpha: float, **kwargs):
        super().__init__(**kwargs)
        self.beta  = float(beta)
        self.alpha = float(alpha)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Live forwards on the trainable policy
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

        delta_pi  = logp_pi_c - logp_pi_r                                       # (B,)
        delta_ref = (inputs["logp_ref_chosen"] - inputs["logp_ref_rejected"]).to(delta_pi)
        z = self.beta * (delta_pi - delta_ref)                                  # (B,)
        # softplus(-z) is the numerically stable form of -log sigmoid(z).
        loss_dpo = F.softplus(-z)                                               # (B,)

        # τ̃ = chosen if ref_is_chosen else rejected → log π(τ̃)
        ric = inputs["ref_is_chosen"].to(delta_pi)                              # (B,) 0/1
        logp_pi_ref_sample = ric * logp_pi_c + (1.0 - ric) * logp_pi_r          # (B,)

        # Preserve the source experiment term; its sign differs from the paper.
        loss_opt = -self.alpha * logp_pi_ref_sample                             # (B,)

        loss = (loss_dpo + loss_opt).mean()

        with torch.no_grad():
            self.log_metrics_buffer = {
                "loss_dpo":         loss_dpo.mean().item(),
                "loss_opt":         loss_opt.mean().item(),
                "delta_pi_mean":    delta_pi.mean().item(),
                "delta_ref_mean":   delta_ref.mean().item(),
                "z_mean":           z.mean().item(),
                "logp_pi_chosen":   logp_pi_c.mean().item(),
                "logp_pi_rejected": logp_pi_r.mean().item(),
                "ric_frac":         ric.mean().item(),  # fraction of pairs where τ̃ is chosen
            }

        if return_outputs:
            return loss, {"delta_pi": delta_pi, "z": z}
        return loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path",          required=True)
    p.add_argument("--output_dir",           required=True)
    p.add_argument("--preference_data_dirs", required=True, nargs="+",
                   help="Cumulative buffer; pass list of HF dataset dirs to concatenate")
    p.add_argument("--beta",                 type=float, required=True)
    p.add_argument("--alpha",                type=float, required=True,
                   help="Optimism coefficient for this iter (α=0 reduces XPO to vanilla DPO + asymmetric sampling)")
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate",        type=float, default=1e-6)
    p.add_argument("--num_train_epochs",     type=int,   default=1)
    p.add_argument("--max_length",           type=int,   default=1024)
    p.add_argument("--warmup_ratio",         type=float, default=0.1)
    p.add_argument("--lr_scheduler_type",    default="cosine")
    p.add_argument("--logging_steps",        type=int,   default=10)
    p.add_argument("--wandb_run_name",       default=None)
    p.add_argument("--seed",                 type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()
    train_pairs(
        args, XPOTrainer, XPOCollator,
        beta=args.beta, alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
