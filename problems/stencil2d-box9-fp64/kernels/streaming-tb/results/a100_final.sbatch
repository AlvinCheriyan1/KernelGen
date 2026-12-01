#!/bin/bash
# Hardened full-A100 rerun. Historical 2026-11-27 output predates this script.
# All failures propagate. Old unchecked version binaries are not measured.
# Submit from problems/stencil2d-box9-fp64/:  sbatch kernels/streaming-tb/results/a100_final.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 30:00
#SBATCH -J kbfinal
#SBATCH -o kernels/streaming-tb/results/a100_final_%j.out
set -euo pipefail
B=build/streaming-tb/bench
sha256sum --check "$B.sha256"
cat "$B.build.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv
# Default is exploratory because this partition previously supplied 40GB cards.
# Submit with: sbatch .../a100_final.sbatch --official  (requires actual 80GB A100).
exec "$B" "$@"
