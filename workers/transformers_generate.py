"""Generate one prompt at a time on CPU or one GPU in the training environment."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers.vllm_generate import write_completions


def generate(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cpu = os.environ.get("ACCELERATE_USE_CPU") == "true" or not torch.cuda.is_available()
    device = "cpu" if cpu else "cuda"
    if cpu:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    tokenizer = AutoTokenizer.from_pretrained(cfg.get("tokenizer") or cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.float32 if cpu else torch.bfloat16,
    ).to(device).eval()
    if cfg.get("seed") is not None:
        # Seed once per generation phase. Subsequent prompts advance the same stream.
        torch.manual_seed(cfg["seed"])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    completions = []
    with torch.inference_mode():
        for prompt in cfg["prompts"]:
            batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                              return_token_type_ids=False).to(device)
            width = batch["input_ids"].shape[1]
            sequences = model.generate(
                **batch, max_new_tokens=cfg["max_new_tokens"], num_return_sequences=cfg["n"],
                do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=0,
                num_beams=1, pad_token_id=pad, return_dict_in_generate=False,
            )
            completions.append(tokenizer.batch_decode(
                sequences[:, width:], skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return completions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.input).read_text())
    write_completions(args.output, cfg, generate(cfg))


if __name__ == "__main__":
    main()
