#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 60:00
#SBATCH -o kernels/streaming-tb2/logs/sanitize_%j.out
# usage: sbatch sanitize.sbatch <kernel> <bin>   -- correctness diagnostics only, not timing
cd /scratch/zt1/project/bhatele-lab/shared/KernelGen/problems/stencil2d-box9-fp64
K=$1; B=$2; EXE=build/$K/$B
sha256sum --check $EXE.sha256 | tail -1; grep build_id $EXE.build.txt
CS=/scratch/zt1/project/bhatele-lab/shared/kernel-bench/envs/kb-env/bin/compute-sanitizer
rc=0
for tool in memcheck racecheck synccheck; do
  for nt in "65 17" "1537 17"; do
    set -- $nt
    echo "=== $tool N=$1 T=$2 ==="
    $CS --tool $tool --error-exitcode 1 $EXE --n $1 --t $2 --no-small --no-time 2>&1 | grep -vE "^(warmup|measured)"
    r=${PIPESTATUS[0]}; echo "=== exit=$r ==="; [ $r -ne 0 ] && rc=1
  done
done
echo "SANITIZE_OVERALL rc=$rc"
