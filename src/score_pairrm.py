"""Score SPPO responses in the separate PairRM environment, one worker per GPU."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from src.env import REPO_ROOT, hf_offline_env, resolve_num_processes, validate_cuda_visibility


def run_score_pairrm(prompts, instructions, message_lists, completions_file, iter_dir, *,
                     keep_pct=1.0, batch_size=16, num_gpus=None, device="cuda:0"):
    """Use the policy's formatted prompts as sources and save the same fields as Skywork."""
    env = hf_offline_env()
    python = env.get("LLM_PAIRRM_PYTHON", sys.executable)
    count = resolve_num_processes(num_gpus, env)
    validate_cuda_visibility(count, env)
    if "CUDA_VISIBLE_DEVICES" in env:
        devices = [item.strip() for item in env["CUDA_VISIBLE_DEVICES"].split(",")][:count]
        if len(set(devices)) != count:
            raise ValueError("PairRM requires distinct CUDA_VISIBLE_DEVICES for each worker")
    else:
        devices = [str(i) for i in range(count)]

    root = Path(iter_dir)
    completions = json.loads(Path(completions_file).read_text())
    k = len(completions[0]) if completions else 0
    if len(completions) != len(prompts) or k < 2 or any(len(row) != k for row in completions):
        raise ValueError("PairRM requires the same K >= 2 completions for each prompt")
    with (root / "prompts.json").open("w") as f:
        json.dump({"prompts": prompts, "instructions": instructions,
                   "message_lists": message_lists}, f)
    pairrm_input = root / "pairrm_input.json"
    with pairrm_input.open("w") as f:
        json.dump({"prompts": prompts, "completions": completions}, f)

    def score_shard(i):
        output = root / f"pairrm_scores_{i}.json"
        subprocess.run([
            python, os.path.join(REPO_ROOT, "workers", "score_pairrm.py"),
            "--input", str(pairrm_input), "--output", str(output),
            "--shard", str(i), "--num_shards", str(count),
            "--batch_size", str(batch_size), "--device", device,
        ], env={**env, "CUDA_VISIBLE_DEVICES": devices[i]}, check=True)
        return json.loads(output.read_text())

    print(f"[PairRM] {len(prompts)} prompts × K={k}, {count} workers", flush=True)
    scores = []
    with ThreadPoolExecutor(max_workers=count) as pool:
        # map yields shards in input order even when workers finish out of order.
        for shard in pool.map(score_shard, range(count)):
            if shard["lo"] != len(scores) or shard["hi"] != len(scores) + len(shard["scores"]):
                raise RuntimeError("PairRM returned inconsistent shard boundaries")
            scores.extend(shard["scores"])
    if len(scores) != len(prompts) or any(len(row) != k for row in scores):
        raise RuntimeError("PairRM did not score every completion")

    from workers.score import build_dataset_from_scores
    dataset, stats = build_dataset_from_scores(
        prompts, completions, scores, keep_pct, save_win_rates=True)
    stats["oracle"] = "llm-blender/PairRM"
    with (root / "scores.json").open("w") as f:
        json.dump(scores, f)
    with (root / "judge_stats.json").open("w") as f:
        json.dump(stats, f, indent=2)
    out_dir = str(root / "preference_data")
    dataset.save_to_disk(out_dir)
    return out_dir
