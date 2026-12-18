#!/usr/bin/env python3
"""
Standalone vLLM generation worker. Reads JSON config, writes JSON completions.

Designed to be invoked as a subprocess from runners/ (running under a
different conda env). All inputs/outputs are file-based to keep the env
boundary clean.

Input JSON (--input):
  {
    "model":           "<HF id or local path>",
    "prompts":         ["<chat-templated prompt>", ...],
    "n":               4,        # completions per prompt
    "temperature":     0.7,
    "top_p":           0.9,
    "max_new_tokens":  512,
    "seed":            null,     # optional
    "max_model_len":   1536,     # optional, default 1024 + max_new_tokens
    "tokenizer":       null      # optional; load tokenizer from this path/id
                                  # instead of `model` (see note below)
  }

Locally-saved iteration checkpoints carry a tokenizer_config.json written
by whichever `transformers` version the training env used; if that env's
transformers is newer than this env's, the saved tokenizer_class may not
be loadable here (e.g. transformers 5.x's "TokenizersBackend" backend
doesn't exist in transformers 4.x). The tokenizer itself never changes
across iterations for these algorithms — only the weights do — so callers
should pass `tokenizer` = the original base model id/path to sidestep the
cross-env serialization mismatch entirely.

Output JSON (--output):
  [["<completion 1a>", "<completion 1b>", ...], ["<completion 2a>", ...], ...]
"""
import argparse
import json
from pathlib import Path
import sys
import time


def sampling_params(cfg):
    """Reserve disjoint seeds for every prompt and every candidate in a run."""
    from vllm import SamplingParams

    n, size = cfg["n"], len(cfg["prompts"])
    kwargs = dict(n=n, temperature=cfg["temperature"], top_p=cfg["top_p"],
                  max_tokens=cfg["max_new_tokens"])
    seed = cfg.get("seed")
    if seed is None:
        return SamplingParams(**kwargs)

    # Runners pass seed + 100 * iteration + phase. vLLM adds 0..n-1
    # to each request's seed, so adjacent seeds would share n-1 draws.
    stride = 1_000_000_000
    if size * n > stride or seed < 0 or seed * stride + size * n > 2**63:
        raise ValueError("Requested generation exceeds the 63-bit sampling seed budget")
    return [SamplingParams(seed=seed * stride + row * n, **kwargs) for row in range(size)]


def write_completions(output, cfg, completions):
    """Publish only complete generation results, since runners resume by filename."""
    if len(completions) != len(cfg["prompts"]) or any(len(row) != cfg["n"] for row in completions):
        raise RuntimeError("Generator did not produce the requested completions for every prompt")
    partial = Path(str(output) + ".partial")
    with partial.open("w") as f:
        json.dump(completions, f)
    partial.replace(output)


def main():
    from vllm import LLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tensor_parallel_size",   type=int,   default=8)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    args = ap.parse_args()

    with open(args.input) as f:
        cfg = json.load(f)

    max_model_len = cfg.get("max_model_len", 1024 + cfg["max_new_tokens"])
    sp = sampling_params(cfg)

    print(f"[vllm_generate] loading {cfg['model']} (TP={args.tensor_parallel_size})", file=sys.stderr)
    t0 = time.time()
    llm = LLM(
        model=cfg["model"],
        tokenizer=cfg.get("tokenizer") or cfg["model"],
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="bfloat16",
        max_model_len=max_model_len,
        enforce_eager=False,
        disable_custom_all_reduce=True,
    )
    print(f"[vllm_generate] model loaded in {time.time()-t0:.1f}s", file=sys.stderr)

    print(f"[vllm_generate] generating {len(cfg['prompts'])} prompts × n={cfg['n']}", file=sys.stderr)
    t0 = time.time()
    # Chat templates already include special tokens, as in training and logp caching.
    outputs = llm.generate(cfg["prompts"], sp, tokenization_kwargs={"add_special_tokens": False})
    dt = time.time() - t0
    n_total = len(cfg["prompts"]) * cfg["n"]
    print(f"[vllm_generate] generated {n_total} completions in {dt:.1f}s "
          f"({n_total/dt:.1f} comp/s)", file=sys.stderr)

    completions = [[o.text for o in out.outputs] for out in outputs]
    write_completions(args.output, cfg, completions)
    print(f"[vllm_generate] wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
