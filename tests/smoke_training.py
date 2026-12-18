"""Run one real CPU optimizer step per trainer with a local, randomly initialized Llama.

Run `python tests/smoke_training.py` in the training environment. This checks
collation, cached anchors, losses, weight updates and checkpoint round trips.
No external models, generation server, reward model or DeepSpeed are needed.
"""
import copy
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, TrainingArguments

from workers.precompute_logp import sum_logp
from workers.train_baseline import BaselineTrainer
from workers.train_common import PairCollator
from workers.train_enpo_step_a import ENPOStepACollator, ENPOStepATrainer
from workers.train_enpo_step_b import StepBCollator, StepBTrainer
from workers.train_inpo import INPOCollator, INPOTrainer
from workers.train_xpo import XPOCollator, XPOTrainer


def fixture():
    vocab = {word: i for i, word in enumerate("<pad> <eos> <unk> answer yes no please".split())}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                       eos_token="<eos>", unk_token="<unk>")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
        pad_token_id=0, eos_token_id=1, bos_token_id=None,
    ))
    rows = [
        dict(prompt=prompt, chosen="yes", rejected="no", prox_prompt=prompt,
             prox_response="yes", ref_is_chosen=i, p_hat_chosen=0.75, p_hat_rejected=0.25,
             label_chosen=0.75, label_rejected=0.25)
        for i, prompt in enumerate(("answer", "please answer"))
    ]
    # Iteration one has identical initial, reference and current policies.
    batch = PairCollator(tokenizer, (), 32)(rows)
    for side in ("chosen", "rejected"):
        inputs = {key: batch[f"{side}_{key}"] for key in ("input_ids", "attention_mask", "response_mask")}
        for row, logp in zip(rows, sum_logp(model, inputs, "cpu")):
            for anchor in ("ref", "t", "anchor"):
                row[f"logp_{anchor}_{side}"] = logp
    return tokenizer, model, Dataset.from_list(rows)


def cases(tokenizer):
    # With identical anchors, each squared objective has a known initial residual.
    yield "denpo-a", ENPOStepATrainer, ENPOStepACollator(tokenizer, 32), dict(eta=.5, tau=.1, alpha=.1)
    yield "denpo-b", StepBTrainer, StepBCollator(tokenizer, 32), dict(beta=.05)
    yield "inpo", INPOTrainer, INPOCollator(tokenizer, 32), dict(eta=.5, tau=.1)
    yield "xpo", XPOTrainer, XPOCollator(tokenizer, 32), dict(beta=.05, alpha=.1)
    for method in ("iterative_dpo", "onpo", "sppo"):
        columns = ("logp_anchor_chosen", "logp_anchor_rejected")
        if method == "sppo":
            columns += ("p_hat_chosen", "p_hat_rejected")
        beta, eta = (.05, None) if method == "iterative_dpo" else (None, 2.)
        yield method, BaselineTrainer, PairCollator(tokenizer, columns, 32), dict(
            method=method, beta=beta, eta=eta)


def worker_round_trip(tokenizer, initial, data):
    """Check the real INPO process, including local model and dataset loading."""
    worker = Path(__file__).resolve().parents[1] / "workers" / "train_inpo.py"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial.save_pretrained(root / "policy")
        tokenizer.save_pretrained(root / "policy")
        data.save_to_disk(str(root / "pairs"))
        subprocess.run([
            sys.executable, str(worker), "--policy_path", "policy", "--output_dir", "trained",
            "--preference_data_dir", "pairs", "--eta", "0.5", "--tau", "0.1", "--max_length", "32",
            "--learning_rate", "0.001", "--gradient_accumulation_steps", "1", "--warmup_ratio", "0",
        ], check=True, cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "ACCELERATE_USE_CPU": "true"})
        model = LlamaForCausalLM.from_pretrained(root / "trained", local_files_only=True)
        saved = AutoTokenizer.from_pretrained(root / "trained", local_files_only=True)
        if saved.get_vocab() != tokenizer.get_vocab():
            raise AssertionError("INPO worker changed the tokenizer vocabulary")
        weights = model.get_input_embeddings().weight
        if not torch.isfinite(weights).all() or torch.equal(weights, initial.get_input_embeddings().weight):
            raise AssertionError("INPO worker did not produce an updated policy")
        print("PASS INPO worker round trip")


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tokenizer, initial, data = fixture()
    expected = {
        "denpo-a": 1 - .1 * sum(data["logp_t_chosen"]) / 2,
        "denpo-b": math.log(2), "inpo": 1., "onpo": 1., "sppo": .5,
        "iterative_dpo": math.log(2),
        "xpo": math.log(2) - .1 * (data[0]["logp_ref_rejected"] + data[1]["logp_ref_chosen"]) / 2,
    }
    for name, trainer_cls, collator, kwargs in cases(tokenizer):
        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(
                output_dir=directory, use_cpu=True, max_steps=1, per_device_train_batch_size=2,
                learning_rate=1e-3, optim="adamw_torch", remove_unused_columns=False,
                save_strategy="no", report_to="none", disable_tqdm=True,
            )
            trainer = trainer_cls(model=copy.deepcopy(initial), args=args, train_dataset=data,
                                  processing_class=tokenizer, data_collator=collator, **kwargs)
            result = trainer.train()
            if result.global_step != 1 or not math.isclose(result.training_loss, expected[name], rel_tol=1e-5):
                raise AssertionError(f"{name}: expected one step with loss {expected[name]}, got {result}")
            trainer.save_model(directory)
            restored = LlamaForCausalLM.from_pretrained(directory, local_files_only=True)
            if torch.equal(initial.get_input_embeddings().weight, restored.get_input_embeddings().weight):
                raise AssertionError(f"{name}: optimizer did not update the embeddings")
            for parameter, saved in zip(trainer.model.parameters(), restored.parameters(), strict=True):
                if not torch.isfinite(saved).all() or not torch.equal(parameter, saved):
                    raise AssertionError(f"{name}: invalid or mismatched checkpoint weights")
            print(f"PASS {name}  loss={result.training_loss:.6f}")
    worker_round_trip(tokenizer, initial, data)


if __name__ == "__main__":
    main()
