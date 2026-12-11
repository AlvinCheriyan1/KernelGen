#!/bin/bash
# All CUDA execution, including sanitizers, goes through Slurm.
set -euo pipefail
cd "$(dirname "$0")"
GPU=${1:?usage: ./run.sh mig|a100 KERNEL [benchmark options]}
KERNEL=${2:?usage: ./run.sh mig|a100 KERNEL [benchmark options]}
shift 2
[[ $KERNEL =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'invalid kernel name' >&2; exit 2; }
case "$GPU" in
    mig) GPUTYPE=a100_1g.5gb ;;
    a100) GPUTYPE=a100 ;;
    *) echo 'GPU must be mig or a100' >&2; exit 2 ;;
esac
if [[ -n ${CUDA_BIN:-} ]]; then export PATH="$CUDA_BIN:$PATH"; fi
SANITIZER=${SANITIZER:-}
case "$SANITIZER" in
    ''|memcheck|racecheck|synccheck) ;;
    *) echo 'SANITIZER must be memcheck, racecheck, or synccheck' >&2; exit 2 ;;
esac
for arg in "$@"; do
    if [[ $arg == --official && ( $GPU != a100 || -n $SANITIZER ) ]]; then
        echo 'official timing requires a full A100 and no sanitizer' >&2; exit 2
    fi
done
python3 tools/provenance.py verify "$KERNEL"
exe=build/$KERNEL/bench
launch=("$exe")
if [[ -n $SANITIZER ]]; then
    launch=(compute-sanitizer --tool "$SANITIZER" --error-exitcode 1 "$exe")
fi
# Repeat verification after any queue delay. An array preserves CLI arguments.
checked=(bash -c 'set -euo pipefail; kernel=$1; shift; python3 tools/provenance.py verify "$kernel"; exec "$@"' checked "$KERNEL" "${launch[@]}" "$@")
if [[ -n ${SANITIZER:-} ]]; then checked+=(--check-only); fi
if [[ -n ${KB_JOBID:-} ]]; then
    # Explicit opt-in reuse. Do not run concurrent workloads in this allocation.
    exec srun --jobid="$KB_JOBID" --exclusive --ntasks=1 --cpus-per-task=4 "${checked[@]}"
fi
args=(-p gpu --gpus="$GPUTYPE:1" --ntasks=1 --cpus-per-task=4 --mem=32G --time="${TIME_LIMIT:-01:00:00}")
if [[ -n ${SLURM_ACCOUNT:-} ]]; then args+=(--account="$SLURM_ACCOUNT"); fi
exec srun "${args[@]}" "${checked[@]}"
