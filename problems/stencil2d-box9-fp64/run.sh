#!/bin/bash
# Run a kernel's bench on a Zaratan GPU (the login node has no GPU).
#
#   ./run.sh mig  <kernel> [bench args]   A100 MIG 1g.5gb slice: quick tests, version comparisons
#   ./run.sh a100 <kernel> [bench args]   full A100: final numbers (use sparingly)
#
# Bench args: --n N --t T --runs R --seed S --official --no-small --no-full-check --no-time
# Default bench = N=16384, T=1000, all checks + timing; on MIG use e.g. --n 8192 (memory).
# BIN=bench_k8 picks another binary from build/<kernel>/.
set -euo pipefail
cd "$(dirname "$0")"
GPU=${1:?usage: ./run.sh mig|a100 <kernel> [bench args]}
KERNEL=${2:?usage: ./run.sh mig|a100 <kernel> [bench args]}
shift 2
case $GPU in
  mig)  GRES=gpu:a100_1g.5gb:1; TIME=30 ;;
  a100) GRES=gpu:a100:1;        TIME=30 ;;
  *) echo "GPU must be mig or a100" >&2; exit 1 ;;
esac
EXE=build/$KERNEL/${BIN:-bench}
[ -x "$EXE" ] || { echo "$EXE not built: ./build.sh $KERNEL" >&2; exit 1; }
sha256sum --check "$EXE.sha256"
cat "$EXE.build.txt"
# Check again inside the allocation: files may change while a job is queued.
checked=(bash -c 'set -euo pipefail; exe=$1; shift; sha256sum --check "$exe.sha256"; cat "$exe.build.txt"; exec "$exe" "$@"' checked "$EXE" "$@")
if [ "$GPU" = a100 ] && [ -n "${KB_JOBID:-}" ]; then
  # The caller must ensure no other workload overlaps this measurement.
  exec srun --jobid="$KB_JOBID" --overlap "${checked[@]}"
fi
exec srun -p gpu --gres=$GRES -c 4 --mem=32G -t $TIME "${checked[@]}"
