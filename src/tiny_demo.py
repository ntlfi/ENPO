"""Local, randomly initialized models for exercising the full training pipeline on CPU."""
import json
from pathlib import Path


def prepare(directory):
    """Create a deterministic policy, scalar judge and 32 prompts, once per demo."""
    root = Path(directory)
    policy_dir, judge_dir = root / "policy", root / "judge"
    prompts_file = root / "data" / "train.jsonl"
    if prompts_file.is_file() and all(
        (folder / name).is_file() for folder in (policy_dir, judge_dir)
        for name in ("config.json", "model.safetensors", "tokenizer.json")
    ):
        return

    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification, PreTrainedTokenizerFast,
    )

    topics = ("river", "forest", "mountain", "garden", "castle", "village", "lake", "beach")
    requests = ("describe a", "write a poem about a", "give one fact about a", "imagine a walk near a")
    prompts = [f"{request} {topic}" for topic in topics for request in requests]
    words = "user assistant the is quiet bright warm cold green blue sky water tree bird cloud sun moon"
    specials = ["<pad>", "<eos>", "<bos>", "<unk>"]
    tokens = specials + sorted(set(" ".join([words, *prompts]).split()))
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(tokens)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
        unk_token="<unk>", model_max_length=128, model_input_names=["input_ids", "attention_mask"],
        chat_template=(
            "{{ bos_token }} "
            "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )
    config = dict(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        policy = LlamaForCausalLM(LlamaConfig(**config))
        judge = LlamaForSequenceClassification(LlamaConfig(**config, num_labels=1))

    # An untrained model can emit only special tokens. Keep every sampled reply nonempty.
    policy.generation_config.suppress_tokens = tokenizer.all_special_ids
    for model, folder in ((policy, policy_dir), (judge, judge_dir)):
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)

    prompts_file.parent.mkdir(exist_ok=True)
    prompts_file.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in prompts),
                            encoding="utf-8")
