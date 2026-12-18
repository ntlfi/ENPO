"""Load user prompts for online preference optimization."""
from datasets import load_dataset


def prompt_messages(example, row):
    """Prefer the complete chat history when the dataset provides it."""
    chosen = example.get("chosen")
    messages = example.get("prompt")
    if (isinstance(chosen, list) and len(chosen) >= 2
            and isinstance(chosen[-1], dict) and chosen[-1].get("role") == "assistant"):
        messages = chosen[:-1]
    elif isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if (not isinstance(messages, list) or not messages
            or not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                       and isinstance(m.get("content"), str) for m in messages)
            or messages[-1]["role"] == "assistant" or not messages[-1]["content"].strip()):
        raise ValueError(
            f"Invalid prompt at {row}. Expected a chosen conversation ending with an assistant "
            "reply, or a prompt containing text or chat messages without the final reply.")
    return messages


def load_prompts(dataset_name, num_prompts, tokenizer, start_idx=0, split=None):
    """Load N preference prompts and return three parallel lists.

    Returns:
        prompts:        chat-templated strings with `add_generation_prompt=True`,
                        ready for vLLM.
        instructions:   concatenated user-text only (legacy/debug).
        message_lists:  raw [{"role", "content"}, ...] lists; the judge applies
                        its own chat template to these when scoring (chosen +
                        completion). Keeping the structured form avoids
                        round-tripping through the policy's chat template.
    """
    dataset = load_dataset(dataset_name)
    if split is None:
        split = "train" if "train" in dataset and "train_prefs" not in dataset else "train_prefs"
    try:
        data = dataset[split]
    except KeyError:
        raise ValueError(f"{dataset_name} has no {split} split. Available splits: {list(dataset)}") from None
    end_idx = start_idx + num_prompts
    if end_idx > len(data):
        raise ValueError(
            f"Slice [{start_idx}, {end_idx}) exceeds {split} size {len(data)}")
    data = data.select(range(start_idx, end_idx))

    prompts, instructions, message_lists = [], [], []
    for i, ex in enumerate(data, start_idx):
        msgs = prompt_messages(ex, f"{split}[{i}]")
        # enable_thinking=False puts Qwen 3 in no-think mode; it leaves templates that
        # don't use the variable, such as Llama 3's, byte-identical.
        prompts.append(tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        instructions.append(
            "\n".join(m["content"] for m in msgs if m["role"] == "user"))
        message_lists.append(msgs)
    return prompts, instructions, message_lists


def truncate_prompts(prompts, tokenizer, max_input_tokens):
    """Left-truncate prompts that exceed max_input_tokens (keep last N tokens).
    Mirrors the implicit behavior of the original HF code path that used
    tokenizer(..., truncation=True, max_length=1024).

    Returns (truncated_prompts, n_truncated).
    """
    out, n_truncated = [], 0
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)
        if len(ids) > max_input_tokens:
            ids = ids[-max_input_tokens:]
            p = tokenizer.decode(ids, skip_special_tokens=False)
            n_truncated += 1
        out.append(p)
    return out, n_truncated
