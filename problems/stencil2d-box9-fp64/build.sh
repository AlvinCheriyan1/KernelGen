#!/bin/bash
# Trusted CUDA 12.x / sm_80 build. EXTRA accepts only integer tuning macros.
# Usage: ./build.sh streaming-tb
#        EXTRA='-DKMAX=8 -DBX=384' OUT=bench_k8 ./build.sh streaming-tb
set -euo pipefail
cd "$(dirname "$0")"
KERNEL=${1:?usage: ./build.sh <kernel>}
NAME=${OUT:-bench}
[[ $KERNEL =~ ^[a-zA-Z0-9_-]+$ && $NAME =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'invalid kernel or output name' >&2; exit 2; }
KDIR=kernels/$KERNEL
[ -d "$KDIR" ] || { echo "no such kernel: $KDIR" >&2; exit 1; }

# Do not let candidate tuning flags alter the evaluator, inject headers, or
# enable known-invalid probes. No eval or shell interpretation of EXTRA.
extra=()
read -r -a extra <<< "${EXTRA:-}"
for flag in ${extra[@]+"${extra[@]}"}; do
  [[ $flag =~ ^-D(KMAX|BX|CX|MINB|HC|MINSTEAL|LDSAHEAD|NBSYNC|SPLITBAR|UNROLL2|PAIRSUM|PF)=[0-9]+$ ]] || {
    echo "unsupported EXTRA flag: $flag (only integer tuning macros are permitted)" >&2; exit 2;
  }
done
CUDA_BIN=${CUDA_BIN:-/scratch/zt1/project/bhatele-lab/shared/kernel-bench/envs/kb-env/bin}
export PATH="$CUDA_BIN:$PATH"
# NVCC's implicit environment flags could otherwise bypass EXTRA validation.
for var in NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS; do
  if [ -n "${!var:-}" ]; then echo "$var must be unset" >&2; exit 2; fi
done
OUTDIR=build/$KERNEL
OBJ=$OUTDIR/obj/$NAME
EXE=$OUTDIR/$NAME
mkdir -p "$OBJ"
flags=(-O3 -arch=sm_80 -std=c++17 -Iharness)
sources=(harness/*.cu harness/*.h build.sh run.sh)
while IFS= read -r -d '' source; do sources+=("$source"); done < <(
  find "$KDIR" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' \) -print0 | sort -z
)
sha256sum "${sources[@]}" > "$OBJ/sources.sha256"
{
  echo 'benchmark_policy=fresh-paired-inputs-v1'
  printf 'kernel=%s\n' "$KERNEL"
  printf 'git_revision='; git rev-parse HEAD
  echo 'git_status:'; git status --short
  nvcc --version
  printf 'common_flags:'; printf ' %q' "${flags[@]}"; printf '\n'
  printf 'candidate_only_flags:'; printf ' %q' ${extra[@]+"${extra[@]}"}; printf '\n'
  cat "$OBJ/sources.sha256"
} > "$OBJ/build-inputs.txt"
BUILD_ID=$(sha256sum "$OBJ/build-inputs.txt" | cut -d ' ' -f 1)
printf '#define KB_BUILD_ID "%s"\n#define KB_VERIFIED_BUILD 1\n' "$BUILD_ID" > "$OBJ/build_info.h"

objs=()
for src in "$KDIR"/*.cu; do
  o=$OBJ/$(basename "${src%.cu}").o
  nvcc "${flags[@]}" ${extra[@]+"${extra[@]}"} -include harness/submission_policy.h -Xptxas -v -c "$src" -o "$o" 2> "$o.ptxas.log" || { cat "$o.ptxas.log" >&2; exit 1; }
  objs+=("$o")
done
for src in harness/*.cu; do
  o=$OBJ/harness_$(basename "${src%.cu}").o
  nvcc "${flags[@]}" -include "$OBJ/build_info.h" -c "$src" -o "$o"
  objs+=("$o")
done
nvcc "${flags[@]}" "${objs[@]}" -o "$EXE" -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc
cp "$OBJ/build-inputs.txt" "$EXE.build.txt"
printf 'build_id=%s\n' "$BUILD_ID" >> "$EXE.build.txt"
sha256sum "$EXE" >> "$EXE.build.txt"
# run.sh checks both the binary and the exact source/build scripts before launch.
cat "$OBJ/sources.sha256" > "$EXE.sha256"
sha256sum "$EXE" >> "$EXE.sha256"
echo "built $EXE (build_id=$BUILD_ID)"
