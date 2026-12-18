#!/usr/bin/env bash
# Qwen3-8B uses the non-thinking template and longer sequences than the Llama runs.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
variant="${1:-}"
matched=(--eta 9.375e-4 --tau 6.25e-4)
case "$variant" in
    enpo|enpo-weak|enpo-no-explorer)
        recipe=("$here/run_enpo.sh" "${matched[@]}" --stepb_init policy)
        if [[ "$variant" == enpo-weak ]]; then recipe+=(--beta 0.2); fi
        if [[ "$variant" == enpo-no-explorer ]]; then recipe+=(--no_explorer); fi
        ;;
    inpo) recipe=("$here/run_inpo.sh" "${matched[@]}") ;;
    xpo) recipe=("$here/run_xpo.sh") ;;
    iterative_dpo|onpo|sppo|sppo_pairrm) recipe=("$here/run_baseline.sh" "$variant") ;;
    *)
        echo "Usage: bash scripts/run_qwen3.sh {enpo|enpo-weak|enpo-no-explorer|inpo|xpo|iterative_dpo|onpo|sppo|sppo_pairrm} [runner arguments]"
        if [[ "$variant" == -h || "$variant" == --help ]]; then exit 0; fi
        exit 2
        ;;
esac
shift
exec bash "${recipe[@]}" --base_model Qwen/Qwen3-8B \
    --max_new_tokens 1024 --max_length 2048 --seed 2 \
    --output_dir "./outputs/qwen3/$variant" "$@"
