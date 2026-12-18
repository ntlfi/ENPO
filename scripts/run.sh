#!/usr/bin/env bash
# Portable entry point for every retained training runner.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

show_help() {
    cat <<'HELP'
Usage: bash scripts/run.sh RUNNER [runner arguments]

Available runners:
  enpo   Direct ENPO (DENPO)
  inpo   Iterative Nash policy optimization
  xpo    Exploratory preference optimization
  baseline   Iterative DPO, ONPO or SPPO (choose with --method)

Supply --output_dir for each runner. Arguments are passed through unchanged.
Use run_enpo.sh, run_inpo.sh, run_xpo.sh or run_baseline.sh for preset runs.
Use run_ablation.sh for the Llama ablations or run_qwen3.sh for Qwen3-8B.
Their final command-line options override recipe defaults.

Environment:
  LLM_TRAIN_PYTHON     Training Python executable (default: active Python)
  LLM_TRAIN_ACCEL      Training accelerate executable
  LLM_VLLM_PYTHON      Python executable in the vLLM environment
  LLM_PAIRRM_PYTHON    Optional Python executable for SPPO with PairRM
  LLM_NUM_PROCESSES    Scoring/training worker count (default: 8)
  WANDB_MODE          Weights & Biases mode (default: disabled)
  DRY_RUN=1           Print the command without starting training

Generation uses --vllm_tp_size independently of LLM_NUM_PROCESSES.
Relative paths are resolved from the repository root.
This launcher help does not import training dependencies. For the full
runner-specific parser help after installation, run:
  python -m runners.RUNNER --help

Examples:
  DRY_RUN=1 bash scripts/run_inpo.sh --output_dir ./outputs/my_inpo
  bash scripts/run.sh enpo --output_dir ./outputs/enpo_custom --n_pair 1
HELP
}

if [[ $# -eq 0 || "$1" == -h || "$1" == --help ]]; then
    show_help
    exit 0
fi
runner="$1"
shift
case "$runner" in
    enpo|inpo|xpo|baseline) ;;
    *) printf 'Unknown runner: %s\nUse --help to list available runners.\n' "$runner" >&2; exit 2 ;;
esac
for argument in "$@"; do
    if [[ "$argument" == -h || "$argument" == --help ]]; then
        show_help
        exit 0
    fi
done
run_command "$(training_python)" -m "runners.$runner" "$@"
