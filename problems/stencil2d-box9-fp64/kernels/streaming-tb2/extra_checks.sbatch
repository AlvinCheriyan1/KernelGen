#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 60:00
#SBATCH -o kernels/streaming-tb2/logs/extra_checks_%j.out
# Additional trusted-evaluator full checks (custom --n/--t, no timing) that exercise the
# persistent multi-pass path (even N >= 1536, T >= 16) and strip-geometry corner cases.
# usage: sbatch extra_checks.sbatch <kernel> <bin>
cd /scratch/zt1/project/bhatele-lab/shared/KernelGen/problems/stencil2d-box9-fp64
K=$1; B=$2; EXE=build/$K/$B
sha256sum --check $EXE.sha256 | tail -1; grep build_id $EXE.build.txt
rc=0
for nt in "1536 16" "1536 17" "1538 40" "1600 33" "2048 64" "2250 23" "2274 24" "2280 100" "3026 18" "3000 31" "3010 48" "4096 200" "5000 57" "6144 16" "8192 1000" "1536 1000"; do
  set -- $nt
  $EXE --n $1 --t $2 --no-small --no-time 2>&1 | grep -E "^N=|OVERALL|error|FAIL"
  [ ${PIPESTATUS[0]} -ne 0 ] && rc=1
done
echo "EXTRA_CHECKS rc=$rc"
