#!/usr/bin/env bash
# XPO: K=8 completions per side, alpha schedule 1e-5,5e-6,0.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" xpo \
    --output_dir ./outputs/xpo "$@"
