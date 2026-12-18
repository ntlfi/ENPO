#!/usr/bin/env bash
# ENPO paper recipe: K=2, n_pair=1, n_z=4, no replay buffer, eta=7.5e-3.
# Use run.sh enpo for the buffered variant.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" enpo \
    --n_completions 2 --n_z 4 --eta 7.5e-3 --no_buffer \
    --output_dir ./outputs/enpo "$@"
