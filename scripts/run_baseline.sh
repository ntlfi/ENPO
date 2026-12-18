#!/usr/bin/env bash
# Seed-2 baselines. ONPO defaults to the step size matched to DENPO at 1/eta = 9.375e-4.
set -euo pipefail

case "${1:-}" in
    iterative_dpo) args=(--method iterative_dpo --beta 0.05) ;;
    onpo) args=(--method onpo --eta 1066.6667) ;;
    sppo) args=(--method sppo --eta 1000) ;;
    sppo_pairrm)
        args=(--method sppo --eta 1000 --oracle pairrm --pairrm_batch_size 16
              --n_completions 5 --margin_keep_pct 1.0 --max_new_tokens 2048
              --gradient_accumulation_steps 4 --learning_rate 5e-7
              --lr_scheduler_type linear --warmup_ratio 0.1 --optim rmsprop
              --trl_max_prompt_length 512)
        ;;
    *)
        echo "Usage: bash scripts/run_baseline.sh {iterative_dpo|onpo|sppo|sppo_pairrm} [runner arguments]"
        if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then exit 0; fi
        exit 2
        ;;
esac
recipe="$1"
shift
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" baseline \
    --base_model meta-llama/Meta-Llama-3-8B-Instruct \
    --dataset_name HuggingFaceH4/ultrafeedback_binarized \
    --output_dir "./outputs/$recipe" \
    --num_iterations 3 --num_prompts 20000 --seed 2 \
    --max_input_tokens 1024 --max_length 1024 \
    --temperature 0.7 --top_p 0.9 \
    --per_device_train_batch_size 2 --num_train_epochs 1 \
    "${args[@]}" "$@"
