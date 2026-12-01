#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 30:00
#SBATCH -o kernels/streaming-tb2/logs/ab_%j.out
# Sequential A/B of several builds inside ONE full-A100 allocation (no concurrent work).
# usage: sbatch kernels/streaming-tb2/ab_a100.sbatch "<kernel>:<bin> ..." [bench args]
# Exploratory: full workload timing only (--no-small --no-full-check); timed outputs still validated.
set -uo pipefail
cd /scratch/zt1/project/bhatele-lab/shared/KernelGen/problems/stencil2d-box9-fp64
export KB_JOBID=$SLURM_JOB_ID
LIST=$1; shift
ARGS=${*:---no-small --no-full-check --runs 7}
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,driver_version --format=csv
for kb in $LIST; do
  k=${kb%%:*}; b=${kb##*:}
  echo "=== $k $b $(date) ==="
  BIN=$b ./run.sh a100 "$k" $ARGS 2>&1 | grep -vE '^[0-9a-f]{64}  |: OK$'
  echo "=== exit=${PIPESTATUS[0]} ==="
done
