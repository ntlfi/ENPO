#!/usr/bin/env bash
# Llama-3-8B-Instruct, 1/eta = 9.375e-4. Match each reported cell's Step B initialization.
set -euo pipefail

case "${1:-}" in
    full)          settings=(--alpha 0.001 --stepb_init adversary --n_pair 2) ;;
    sft-only)      settings=(--alpha 0.001 --no_explorer) ;;
    explorer-only) settings=(--alpha 0 --stepb_init policy) ;;
    neither)       settings=(--alpha 0 --no_explorer) ;;
    *)
        echo "Usage: bash scripts/run_ablation.sh {full|sft-only|explorer-only|neither} [--seed N] [runner arguments]"
        if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then exit 0; fi
        exit 2
        ;;
esac
variant="$1"
shift

# Separate caches for each seed, even when launching a sweep from the same directory.
seed=2
extra=()
while (( $# )); do
    case "$1" in
        --seed) seed="${2:-}"; shift ;;
        --seed=*) seed="${1#*=}" ;;
        *) extra+=("$1") ;;
    esac
    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        echo "Expected a nonnegative integer after --seed" >&2
        exit 2
    fi
    shift
done

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_enpo.sh" \
    --output_dir "./outputs/ablation/$variant/seed$seed" \
    --seed "$seed" --eta 9.375e-4 --tau 6.25e-4 \
    "${settings[@]}" "${extra[@]}"
