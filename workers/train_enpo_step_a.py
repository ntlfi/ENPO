#!/usr/bin/env python3
"""
ENPO Step A training worker: OMD loss with on-policy proximal regularization.

The on-policy proximal term

    L_prox(π) = -α · E_{(x̃, z̃) ∼ D_t'}[ log π(z̃ | x̃) ]

is added to the OMD squared loss. Up to a π-independent constant, L_prox =
α · KL(π_t || π) (forward KL anchor toward π_t). Total:

    L = mean( (h_t − target)² )   −   α · mean( log π(z̃ | x̃) )

where (x̃, z̃) ~ D_t' are fresh on-policy samples from THIS iteration's
generations. Each row of the input dataset carries the pair, cached reference
and current-policy log-probabilities, preference labels, and these columns:

    prox_prompt    (str)  — chat-templated x̃ ~ d_0 (this iter's prompts)
    prox_response  (str)  — z̃ ~ π_t(·|x̃)        (this iter's on-policy gen)

The runner is responsible for sampling these into D_t (one prox singleton per
preference row, drawn from this iteration's policy samples).

When α = 0 the proximal forward pass is SKIPPED (zero compute overhead) and
only the OMD squared loss remains.

Run via:

    accelerate launch --num_processes 8 workers/train_enpo_step_a.py \\
        --policy_path  /path/to/pi_t                       \\
        --output_dir   iter_dir/policy                            \\
        --preference_data_dir  iter_dir/d_t_full_prox      \\
        --eta 7.5e-3 --tau 2.5e-3 --alpha 1e-5             \\
        --num_train_epochs 1
"""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.precompute_logp import response_logp as _sum_logp
from workers.train_common import PairCollator, PairTrainer, train_pairs


class ENPOStepACollator(PairCollator):
    def __init__(self, tokenizer, max_length=1024, include_prox=True):
        columns = (
            "logp_ref_chosen", "logp_ref_rejected",
            "logp_t_chosen", "logp_t_rejected",
            "label_chosen", "label_rejected",
        )
        super().__init__(tokenizer, columns, max_length, include_prox=include_prox)


class ENPOStepATrainer(PairTrainer):
    """OMD squared loss + on-policy forward-KL proximal term."""

    def __init__(self, *, eta: float, tau: float, alpha: float, **kwargs):
        super().__init__(**kwargs)
        if not (0 < tau < eta):
            raise ValueError(f"ENPO Step A requires 0 < tau < eta; got tau={tau}, eta={eta}")
        if alpha < 0:
            raise ValueError(f"alpha must be ≥ 0; got {alpha}")
        self.eta = float(eta)
        self.tau = float(tau)
        self.alpha = float(alpha)
        self._w_ref = self.tau / self.eta
        self._w_t   = (self.eta - self.tau) / self.eta
        self._inv_eta = 1.0 / self.eta

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # ── OMD squared term ──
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

        h = delta_pi - self._w_ref * delta_ref - self._w_t * delta_t           # (B,)

        label_c = inputs["label_chosen"].to(delta_pi)
        label_r = inputs["label_rejected"].to(delta_pi)
        target  = (label_c - label_r) * self._inv_eta                          # (B,)

        loss_pref = (h - target).pow(2).mean()

        # ── Proximal term (skipped when α=0 or prox columns absent) ──
        if self.alpha > 0 and "prox_input_ids" in inputs:
            logp_pi_prox = _sum_logp(
                model,
                inputs["prox_input_ids"],
                inputs["prox_attention_mask"],
                inputs["prox_response_mask"],
            )                                                                  # (B,)
            loss_prox = -self.alpha * logp_pi_prox.mean()
            logp_pi_prox_mean = logp_pi_prox.mean().item()
        else:
            loss_prox = torch.zeros((), device=loss_pref.device, dtype=loss_pref.dtype)
            logp_pi_prox_mean = 0.0

        loss = loss_pref + loss_prox

        with torch.no_grad():
            self.log_metrics_buffer = {
                "loss_pref":              loss_pref.item(),
                "loss_prox":              loss_prox.item(),
                "logp_pi_prox_mean":      logp_pi_prox_mean,
                "alpha":                  self.alpha,
                "delta_pi_mean":          delta_pi.mean().item(),
                "delta_ref_mean":         delta_ref.mean().item(),
                "delta_t_mean":           delta_t.mean().item(),
                "h_mean":                 h.mean().item(),
                "target_mean":            target.mean().item(),
                "signed_target_pos_frac":  ((label_c - label_r) >  0).float().mean().item(),
                "signed_target_neg_frac":  ((label_c - label_r) <  0).float().mean().item(),
                "signed_target_zero_frac": ((label_c - label_r) == 0).float().mean().item(),
                "h_minus_target_mean":     (h - target).mean().item(),
            }

        if return_outputs:
            return loss, {"delta_pi": delta_pi, "h": h, "target": target}
        return loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path",          required=True)
    p.add_argument("--output_dir",           required=True)
    p.add_argument("--preference_data_dir",  required=True,
                   help="HF dataset with pair/log-probability/label columns plus prox_prompt, prox_response.")
    p.add_argument("--eta",                  type=float, required=True)
    p.add_argument("--tau",                  type=float, required=True)
    p.add_argument("--alpha",                type=float, required=True,
                   help="Proximal regularization strength for THIS iter. α=0 disables.")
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
        args, ENPOStepATrainer, ENPOStepACollator,
        collator_kwargs={"include_prox": args.alpha > 0},
        eta=args.eta, tau=args.tau, alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
