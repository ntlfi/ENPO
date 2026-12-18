"""Shared pair encoding, mixed-precision handling and ZeRO-3 checkpointing."""
from dataclasses import dataclass
import os

import torch
from datasets import concatenate_datasets, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from src.env import DEEPSPEED_Z3_CONFIG
from src.options import checkpoint_saved
from workers.precompute_logp import collate, encode_pair


@dataclass
class PairCollator:
    """Encode each response exactly as its frozen anchor was encoded."""

    tokenizer: object
    float_columns: tuple[str, ...]
    max_length: int
    include_prox: bool = False

    @property
    def required_columns(self):
        fields = {"prompt", "chosen", "rejected", *self.float_columns}
        if self.include_prox:
            fields.update(("prox_prompt", "prox_response"))
        return fields

    def __call__(self, features):
        batch = {}
        sides = [("chosen", "prompt", "chosen"), ("rejected", "prompt", "rejected")]
        if self.include_prox:
            sides.append(("prox", "prox_prompt", "prox_response"))
        for side, prompt, response in sides:
            examples = []
            for row in features:
                ids, attention, mask = encode_pair(
                    self.tokenizer, row[prompt], row[response], self.max_length)
                examples.append({"input_ids": ids, "attention_mask": attention, "response_mask": mask})
            padded = collate(examples, self.tokenizer.pad_token_id, self.max_length)
            for key, tensor in padded.items():
                batch[f"{side}_{key}"] = tensor
        for field in self.float_columns:
            batch[field] = torch.tensor([row[field] for row in features], dtype=torch.float32)
        return batch


class PairTrainer(Trainer):
    """Losses average over pairs, with precomputed scalar targets held in FP32."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_accepts_loss_kwargs = False

    def _prepare_input(self, data):
        # Trainer normally casts floating inputs to the DeepSpeed model dtype.
        # Our only floats are cached log probabilities and targets. Rounding
        # them before subtraction can erase the entire preference margin.
        if isinstance(data, torch.Tensor) and data.dtype == torch.float32:
            return data.to(device=self.args.device)
        return super()._prepare_input(data)

    def log(self, logs, *args, **kwargs):
        if hasattr(self, "log_metrics_buffer"):
            logs = {**logs, **self.log_metrics_buffer}
        super().log(logs, *args, **kwargs)


def train_pairs(args, trainer_cls, collator_cls, *, collator_kwargs=None, **loss_kwargs):
    """Run one update and save a reloadable policy and tokenizer for the next round."""
    tokenizer = AutoTokenizer.from_pretrained(args.policy_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    collator = collator_cls(tokenizer=tokenizer, max_length=args.max_length, **(collator_kwargs or {}))

    # Validate every part before concatenation, since datasets fills missing
    # columns with nulls when merging tables with different schemas.
    directories = getattr(args, "preference_data_dirs", None) or [args.preference_data_dir]
    parts = []
    for directory in directories:
        part = load_from_disk(directory)
        missing = collator.required_columns - set(part.column_names)
        if missing:
            raise ValueError(f"Dataset {directory} is missing columns {sorted(missing)}")
        if not len(part):
            raise ValueError(f"No usable preference pairs in {directory}")
        parts.append(part)
    dataset = parts[0] if len(parts) == 1 else concatenate_datasets(parts)

    # TrainingArguments registers ZeRO-3 before from_pretrained. Let Trainer
    # own Accelerate so each process uses the same distributed configuration.
    # Accelerate starts a plain process on one GPU, without a process
    # group. Keep FP32 parameters for AdamW in that case and autocast the
    # forward pass. ZeRO-3 maintains its own partitioned master weights.
    cuda = torch.cuda.is_available()
    use_zero = cuda and int(os.environ.get("WORLD_SIZE", "1")) > 1
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_ratio,
        use_cpu=not cuda,
        bf16=cuda,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="no",
        report_to="none" if os.getenv("WANDB_MODE", "disabled") == "disabled" else "wandb",
        run_name=args.wandb_run_name,
        ddp_timeout=7200,
        deepspeed=DEEPSPEED_Z3_CONFIG if use_zero else None,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        **({"optim": args.optim} if getattr(args, "optim", None) else {}),
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.policy_path,
        dtype=torch.bfloat16 if use_zero else torch.float32,
        attn_implementation="sdpa",
    )
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=collator,
        **loss_kwargs,
    )
    trainer.train()
    # All ranks must participate in ZeRO-3 weight gathering. Trainer writes
    # the tokenizer (processing_class) alongside the model on rank zero.
    trainer.save_model(args.output_dir)
    trainer.accelerator.wait_for_everyone()
    if not checkpoint_saved(args.output_dir):
        raise RuntimeError(f"No consolidated policy in {args.output_dir}. Check ZeRO-3 weight gathering.")
