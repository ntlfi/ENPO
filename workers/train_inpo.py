#!/usr/bin/env python3
"""
INPO training worker — Iterative Nash Policy Optimization (algos/specs/inpo.md).

Run via:

    accelerate launch --num_processes 8 workers/train_inpo.py \
        --policy_path  /path/to/pi_t                  \
        --output_dir   iter_dir                       \
        --preference_data_dir iter_dir/preference_data_inpo   \
        --eta 7.5e-3 --tau 2.5e-3 --num_train_epochs 1

The preference dataset on disk MUST contain these columns (added by the runner
via workers/precompute_logp.py):
  - prompt, chosen, rejected      (strings, from scoring)
  - logp_ref_chosen, logp_ref_rejected   (frozen π_ref log-probs, float)
  - logp_t_chosen,   logp_t_rejected     (frozen π_t   log-probs, float)

Loss (per pair):
    Δ_π   = logp_pi_chosen − logp_pi_rejected         # trainable; this iter's policy
    Δ_ref = logp_ref_chosen − logp_ref_rejected        # FROZEN base
    Δ_t   = logp_t_chosen   − logp_t_rejected          # FROZEN previous iterate
    h     = Δ_π − (τ/η)·Δ_ref − ((η−τ)/η)·Δ_t
    L     = (h − 1/(2η))²    averaged over the batch

π_t is NOT loaded here — it appears only through the precomputed log-probs.
Training is a single forward+backward through π (the trainable copy starting
from policy_path). The runner is responsible for setting policy_path == π_t
and for pre-computing the four logp_* columns BEFORE training starts.
"""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.precompute_logp import response_logp as _sum_logp
from workers.train_common import PairCollator, PairTrainer, train_pairs


class INPOCollator(PairCollator):
    def __init__(self, tokenizer, max_length=1024):
        columns = (
            "logp_ref_chosen", "logp_ref_rejected",
            "logp_t_chosen", "logp_t_rejected",
        )
        super().__init__(tokenizer, columns, max_length)


class INPOTrainer(PairTrainer):
    """HF Trainer with INPO MSE loss against (Δ_ref, Δ_t) anchors."""

    def __init__(self, *, eta: float, tau: float, **kwargs):
        super().__init__(**kwargs)
        if not (0 < tau < eta):
            raise ValueError(f"INPO requires 0 < tau < eta; got tau={tau}, eta={eta}")
        self.eta = float(eta)
        self.tau = float(tau)
        self._target = 1.0 / (2.0 * self.eta)
        self._w_ref  = self.tau / self.eta
        self._w_t    = (self.eta - self.tau) / self.eta

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # logp under the trainable policy π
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
        delta_ref = (inputs["logp_ref_chosen"] - inputs["logp_ref_rejected"]).to(delta_pi)
        delta_t   = (inputs["logp_t_chosen"]   - inputs["logp_t_rejected"]  ).to(delta_pi)

        h = delta_pi - self._w_ref * delta_ref - self._w_t * delta_t
        loss = (h - self._target).pow(2).mean()

        # Per-step diagnostics; HF Trainer aggregates these into the trainer state.
        with torch.no_grad():
            self.log_metrics_buffer = {
                "delta_pi_mean":   delta_pi.mean().item(),
                "delta_ref_mean":  delta_ref.mean().item(),
                "delta_t_mean":    delta_t.mean().item(),
                "h_mean":          h.mean().item(),
                "h_minus_target":  (h - self._target).mean().item(),
            }

        if return_outputs:
            return loss, {"delta_pi": delta_pi, "h": h}
        return loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path",          required=True,
                   help="Initial policy checkpoint (= π_t at iter t). Training starts here.")
    p.add_argument("--output_dir",           required=True)
    p.add_argument("--preference_data_dir",  required=True,
                   help="HF dataset dir with logp_{ref,t}_{chosen,rejected} columns")
    p.add_argument("--eta",                  type=float, required=True,
                   help="OMD inverse-LR (paper default 7.5e-3)")
    p.add_argument("--tau",                  type=float, required=True,
                   help="KL strength (paper default eta/3 = 2.5e-3); must satisfy 0 < tau < eta")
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
        args, INPOTrainer, INPOCollator,
        eta=args.eta, tau=args.tau,
    )


if __name__ == "__main__":
    main()
