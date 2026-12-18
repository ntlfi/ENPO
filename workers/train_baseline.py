#!/usr/bin/env python3
"""Train one baseline policy against log-probabilities cached for a frozen anchor."""
import argparse
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from accelerate import Accelerator, InitProcessGroupKwargs
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env import DEEPSPEED_Z3_CONFIG
from src.train_baseline import add_training_options, validate_training_options
from workers.baseline_losses import dpo_logit, onpo_loss, sppo_loss
from workers.precompute_logp import collate, encode_pair
from workers.train_inpo import _sum_logp


@dataclass
class PairCollator:
    """Use the anchor worker's exact tokenization, masks and padding on both responses."""
    tokenizer: object
    float_columns: list[str]
    max_length: int

    def __call__(self, features):
        batch = {}
        for side in ("chosen", "rejected"):
            examples = []
            for row in features:
                ids, attention, response = encode_pair(
                    self.tokenizer, row["prompt"], row[side], self.max_length)
                examples.append({"input_ids": ids, "attention_mask": attention, "response_mask": response})
            padded = collate(examples, self.tokenizer.pad_token_id, self.max_length)
            for key, tensor in padded.items():
                batch[f"{side}_{key}"] = tensor
        for field in self.float_columns:
            batch[field] = torch.tensor([row[field] for row in features], dtype=torch.float32)
        return batch


class BaselineTrainer(Trainer):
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
    accelerator = Accelerator(kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=2))])
    if accelerator.is_main_process:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    columns = ["logp_anchor_chosen", "logp_anchor_rejected"]
    if args.method == "sppo":
        columns += ["p_hat_chosen", "p_hat_rejected"]
    dataset = load_from_disk(args.preference_data_dir)
    missing = {"prompt", "chosen", "rejected", *columns} - set(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset {args.preference_data_dir} is missing columns {sorted(missing)}")

    tokenizer = AutoTokenizer.from_pretrained(args.policy_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.policy_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="no",
        report_to="wandb",
        run_name=args.wandb_run_name,
        deepspeed=DEEPSPEED_Z3_CONFIG,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        **({"optim": args.optim} if args.optim else {}),
    )
    trainer = BaselineTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=PairCollator(tokenizer, columns, args.max_length),
        method=args.method, beta=args.beta, eta=args.eta,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(args.output_dir)
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
