"""Run llm-blender/PairRM on one contiguous shard of SPPO prompts."""
import argparse
import json
import math


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)
    n = len(data["prompts"])
    size = math.ceil(n / args.num_shards)
    lo, hi = min(n, args.shard * size), min(n, (args.shard + 1) * size)
    scores = []
    if lo < hi:
        import llm_blender
        import numpy as np

        blender = llm_blender.Blender()
        blender.loadranker("llm-blender/PairRM", device=args.device)
        # Request the raw rank scores used in SPPO’s win probabilities.
        scores = np.asarray(blender.rank(
            data["prompts"][lo:hi], data["completions"][lo:hi],
            return_scores=True, batch_size=args.batch_size,
        ), dtype=np.float64).tolist()
    with open(args.output, "w") as f:
        json.dump({"lo": lo, "hi": hi, "scores": scores}, f, allow_nan=False)
    print(f"[PairRM shard {args.shard}/{args.num_shards}] scored prompts [{lo}, {hi})", flush=True)


if __name__ == "__main__":
    main()
