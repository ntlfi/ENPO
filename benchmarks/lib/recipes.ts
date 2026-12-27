import { type Form, steps, tau, commit, repository, models } from "./schema"

export const evaluators = {
  ae2_mini_lc: "https://github.com/tatsu-lab/alpaca_eval",
  mt_bench: "https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/README.md",
  arena_hard: "https://github.com/Arena-OSS/arena-hard-auto",
}
export const recipes: Record<string, { id: string; description: string; subdir: string }> = {
  "DENPO learner": {
    id: "denpo",
    description: "The learner trains on preferences between its own responses and an explorer’s responses.",
    subdir: "/policy",
  },
  "DENPO explorer": {
    id: "denpo",
    description:
      "The explorer trains alongside the learner. Both checkpoints come from the same training procedure.",
    subdir: "/adversary",
  },
  INPO: {
    id: "inpo",
    description: "Fit a log probability gap relative to the initial and current policies.",
    subdir: "",
  },
  "Iterative DPO": {
    id: "iterative_dpo",
    description: "Update the policy with fresh preference pairs and a fixed reference.",
    subdir: "",
  },
  ONPO: {
    id: "onpo",
    description: "Update an auxiliary model, then the sampling policy, using the same pairs.",
    subdir: "/policy",
  },
  SPPO: {
    id: "sppo",
    description: "Fit a win-rate target for each response in a preference pair.",
    subdir: "",
  },
}
export const baseModels = ["meta-llama/Meta-Llama-3-8B-Instruct", "Qwen/Qwen3-8B"]
export const setup = `git clone ${repository}.git nash-training
cd nash-training
git checkout --detach ${commit}`
export const install = `conda create -n llm_train python=3.11 -y
conda activate llm_train
python -m pip install 'torch==2.11.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements/requirements-llm_train.txt
conda create -n llm_vllm python=3.11 -y
conda activate llm_vllm
python -m pip install -r requirements/requirements-llm_vllm.txt
export LLM_VLLM_PYTHON="$(command -v python)"
conda activate llm_train`
const cpuInstall = `python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/requirements-cpu.txt`
export const capture = `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
git rev-parse HEAD
cat /etc/os-release
for env in llm_train llm_vllm; do
  conda activate "$env"
  echo "$env"
  python -c 'import sys,torch
from importlib.metadata import version, PackageNotFoundError
print("Python",sys.version.split()[0],"PyTorch",torch.__version__,"CUDA",torch.version.cuda)
for p in ["transformers","accelerate","deepspeed","vllm"]:
    try: print(p,version(p))
    except PackageNotFoundError: pass'
done
conda activate llm_train`

export function recipeFor(f: Form, mode: string) {
  const recipe = recipes[f.method]
  const i = steps.indexOf(f.step)
  if (
    !Object.hasOwn(recipes, f.method) ||
    !models.includes(f.model) ||
    i < 0 ||
    !["1", "2", "4", "8"].includes(f.count) ||
    !["1", "2", "3"].includes(f.iteration) ||
    !/^\d{1,10}$/.test(f.seed) ||
    +f.seed > 4294967295
  )
    return null
  const model = f.model === models[0] ? "llama" : "qwen3"
  const id = recipe.id
  const flags =
    id === "onpo"
      ? "--eta " + ["1066.6667", "533.3333", "266.6667", "133.3333"][i]
      : id === "sppo"
        ? "--eta 1000"
        : id === "iterative_dpo"
          ? "--beta 0.05"
          : "--eta " + steps[i] + " --tau " + tau[i]
  const n = mode === "pilot" ? "512" : "20000"
  const cpu = mode === "cpu"
  const step = ["sppo", "iterative_dpo"].includes(id) ? "fixed" : steps[i]
  const root = cpu
    ? "outputs/demo/" + id + "/seed" + f.seed
    : ["outputs", model, id, step, n + "p-" + f.count + "gpu", "seed" + f.seed + "-iter" + f.iteration].join(
        "/"
      )
  const command = cpu
    ? `python train.py ${id} --demo --seed ${f.seed} --output ${root}`
    : [
        `python train.py ${id} --model ${model} --gpus ${f.count}`,
        `--gradient-accumulation-steps ${64 / Number(f.count)} --seed ${f.seed}`,
        `--iterations ${f.iteration} --prompts ${n} ${flags}`,
        `--output ${root}`,
      ].join(" " + String.fromCharCode(92) + "\n  ")
  const checkpoint = root + "/iter" + (cpu ? "1" : f.iteration) + recipe.subdir
  const dependencies = cpu ? cpuInstall : install
  const script = [
    "#!/usr/bin/env bash",
    "set -e",
    "",
    setup,
    cpu ? "" : 'source "$(conda info --base)/etc/profile.d/conda.sh"',
    dependencies,
    !cpu && model === "llama" ? 'if [ -z "${HF_TOKEN:-}" ]; then hf auth login; fi' : "",
    "",
    command,
    'echo "Checkpoint: ' + checkpoint + '"',
    "",
  ].join("\n")
  return { dependencies, command, checkpoint, script, id }
}
