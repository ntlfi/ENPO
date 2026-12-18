#!/usr/bin/env bash
# INPO: 20,000 prompts per iteration, three iterations, K=8.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" inpo \
    --output_dir ./outputs/inpo "$@"
