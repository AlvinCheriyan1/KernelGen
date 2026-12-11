#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# Prefer an explicitly selected or loaded CUDA toolkit. The shared environment
# is a convenience fallback from this project's Zaratan setup, not a dependency.
if [[ -n ${CUDA_BIN:-} ]]; then
    export PATH="$CUDA_BIN:$PATH"
elif ! command -v nvcc >/dev/null 2>&1; then
    shared=/scratch/zt1/project/bhatele-lab/shared/kernel-bench/envs/kb-env/bin
    if [[ -x $shared/nvcc ]]; then export PATH="$shared:$PATH"; fi
fi
exec python3 tools/build.py "$@"
