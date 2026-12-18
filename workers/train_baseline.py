#!/usr/bin/env python3
"""Train one baseline policy against log-probabilities cached for a frozen anchor."""
import argparse
from pathlib import Path
import sys

import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train_baseline import add_training_options, validate_training_options
from workers.baseline_losses import dpo_logit, onpo_loss, sppo_loss
from workers.precompute_logp import response_logp as _sum_logp
from workers.train_common import PairCollator, PairTrainer, train_pairs


class BaselineTrainer(PairTrainer):
    def __init__(self, *, method, beta, eta, **kwargs):
        super().__init__(**kwargs)
        self.method = method
        self.beta = beta
        self.eta = eta

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        def logp(side):
            return _sum_logp(model, inputs[f"{side}_input_ids"],
                             inputs[f"{side}_attention_mask"], inputs[f"{side}_response_mask"])

        chosen, rejected = logp("chosen"), logp("rejected")
        pair = (chosen, rejected, inputs["logp_anchor_chosen"], inputs["logp_anchor_rejected"])
        if self.method == "iterative_dpo":
            losses = F.softplus(-dpo_logit(*pair, self.beta))
        elif self.method == "onpo":
            losses = onpo_loss(*pair, self.eta)
        else:
            losses = sppo_loss(*pair, inputs["p_hat_chosen"], inputs["p_hat_rejected"], self.eta)
        loss = losses.mean()
        if return_outputs:
            return loss, {"logp_chosen": chosen, "logp_rejected": rejected}
        return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(parser)
    parser.add_argument("--policy_path", required=True)
    parser.add_argument("--preference_data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--wandb_run_name")
    args = parser.parse_args()
    validate_training_options(parser, args)

    columns = ("logp_anchor_chosen", "logp_anchor_rejected")
    if args.method == "sppo":
        columns += ("p_hat_chosen", "p_hat_rejected")
    train_pairs(
        args, BaselineTrainer, PairCollator,
        collator_kwargs={"float_columns": columns},
        method=args.method, beta=args.beta, eta=args.eta,
    )


if __name__ == "__main__":
    main()
