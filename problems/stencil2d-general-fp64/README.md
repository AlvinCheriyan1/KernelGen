# General-purpose 2D fp64 stencil

A standalone task for developing a new CUDA kernel: rectangular grids, radii 1–4,
runtime dense/signed/sparse weights, variable iteration counts, and a fixed halo.
See [PROMPT.md](PROMPT.md) for the exact semantics and optimization objective.
There is no candidate implementation or performance result yet.

```text
PROMPT.md                 full task, rules, workload suite, scoring
CLAUDE.md                 Claude Code entry instructions
CORRECTNESS.md            HpcKernelBench numerical gate and source provenance
harness/stencil.h         candidate interface
harness/reference*        naive CPU/GPU correctness and timing references
harness/bench.cu          trusted correctness and benchmark runner
build.sh / run.sh         standalone build and Zaratan Slurm launch
export.sh                 copy only this task into a fresh directory
tools/                    build, content provenance, export helpers
tests/test_harness.py     CPU-only evaluator/script regression tests
kernels/<name>/           candidate source, NOTES.md, REPORT.md, results/
build/<name>/             executable, compiler log, source/binary hashes
```

## Start a fresh Claude Code session on Zaratan

If the repository is already on Zaratan, export from this problem folder before
launching Claude. The destination must not exist:

```bash
cd /path/to/KernelGen/problems/stencil2d-general-fp64
./export.sh "$HOME/stencil2d-general-fp64"
cd "$HOME/stencil2d-general-fp64"
claude
```

Give Claude this initial message:

> Read CLAUDE.md and PROMPT.md. Create and optimize a new general-purpose 2D fp64
> stencil under kernels/general/. Follow the supplied evaluator and Zaratan
> workflow, record all attempts and raw results, and finish with the best validated
> implementation and REPORT.md. Work only from the files in this directory.

Alternatively, export on your laptop and copy just the exported directory:

```bash
./export.sh /tmp/stencil2d-general-fp64
scp -r /tmp/stencil2d-general-fp64 USER@login.zaratan.umd.edu:~/
```

Use a fresh destination on the cluster too; do not merge it into an older attempt.
The export deliberately excludes all candidates (including any later candidates
in this task), results, builds, and Git history. It does not restrict access to
other directories: enforced isolation requires a separate sandbox/account or VM.
For a trusted final evaluation, the owner should retain a separate clean evaluator
copy and review the candidate source. Local hash records detect accidental drift,
but an agent with write access can also alter those records.

Claude Code reads project instructions from `CLAUDE.md`; see its
[memory documentation](https://code.claude.com/docs/en/memory).

## Build and develop

Requirements: Bash, Python 3.9+, CUDA toolkit with `nvcc`, and Slurm on Zaratan.
The standalone export does not need Git, Python packages, or another project folder.
Use a loaded CUDA toolkit or set `CUDA_BIN=/path/to/cuda/bin`. If `nvcc` is absent,
`build.sh` tries this project's existing shared CUDA environment as a convenience;
that environment may not be accessible to every account.

```bash
# After Claude creates kernels/general/stencil.cu:
./build.sh general
./run.sh mig general --suite smoke --check-only
./run.sh mig general --suite quick --runs 3

# Debug an additional rectangular shape and replay seed:
./run.sh mig general --height 129 --width 2051 --steps 17 --radius 4 \
  --weights signed --runs 3 --seed 42

# The same synthetic star/box coefficients used by HpcKernelBench:
./run.sh mig general --height 129 --width 257 --steps 100 --radius 3 \
  --weights hpc-star --runs 3
```

Builds use `-O3 -arch=sm_80 -std=c++17` without fast math. Tune constants in candidate
source, then rebuild. `EXTRA` and implicit NVCC flag injection are rejected. Each
candidate `.cu` is compiled separately from the evaluator; local headers are
included in provenance. Build records contain the compiler version, actual
commands, source hashes, build ID, and binary hash. Run verification happens both
before submitting and after Slurm allocates the job. Documentation inside candidate
folders and `results/` do not invalidate a build; source changes do.

All GPU execution must use Slurm; never run `build/general/bench` on a login node.
`run.sh` requests one typed GPU, 4 CPU cores, 32 GiB host RAM, and one hour by default.
Optional variables: `SLURM_ACCOUNT` to select a charging account and `TIME_LIMIT`
to change the allocation duration. `KB_JOBID` explicitly reuses an existing GPU
allocation; ensure it contains the requested hardware and has no concurrent work.

Zaratan currently documents full A100 GPUs with 40 GiB and A100 MIG slices with
5 GiB. These are supported directly; no 80 GB A100 is required. Check current
availability with `sinfo -p gpu -o '%P %G'`. See the university's
[hardware inventory](https://hpcc.umd.edu/home/clusters/zaratan/) and
[GPU job submission guide](https://hpcc.umd.edu/kb/submitting-jobs/).

## Final validation and saved results

Use a new result directory per version. Bash `pipefail` preserves benchmark errors
when capturing output through `tee`:

```bash
set -euo pipefail
./build.sh general
RESULTS="kernels/general/results/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RESULTS"
cp build/general/build.json build/general/compile.log "$RESULTS/"
# Also archive the exact candidate .cu files and local headers in this directory.

for tool in memcheck racecheck synccheck; do
  SANITIZER="$tool" ./run.sh mig general --suite smoke \
    2>&1 | tee "$RESULTS/$tool.log"
done

./run.sh a100 general --suite full --official \
  2>&1 | tee "$RESULTS/full-a100.log"
```

`compute-sanitizer` must be on PATH (or in `CUDA_BIN`). Sanitizer mode automatically
adds `--check-only` and cannot produce an official score. Add custom sanitizer
cases covering your dispatch/tiling paths. If a case exceeds MIG memory, run that
case on a full A100. The full suite's largest field is 256 MiB; account for both
evaluator arrays and your scratch allocations when choosing custom dimensions.

Correctness uses HpcKernelBench's **maximum scaled error <= 1e-5**, with the scale
propagated for all T steps using absolute weights and absolute input. See
[CORRECTNESS.md](CORRECTNESS.md) for the exact rule, source provenance, and parity
tests. Bitwise boundaries, input immutability, and allocation guards remain
additional checks. This replaces the initial scaffold's absolute-error threshold;
fp64 arithmetic remains a source-review requirement.

The score is the geometric mean of per-case median speedups over the supplied
naive fp64 reference. Every warmup and timed output is checked. Raw timing samples
and seeds are printed; do not report a score from a log ending in failure. An
official score requires all 12 full-suite cases, seven samples each, fresh seeds,
and a tracked build running on a full A100. Report the actual hardware.

## Validate the evaluator without a GPU

```bash
python3 tests/test_harness.py
```

These tests use a host CUDA shim to exercise the real evaluator with synthetic
correct and faulty submissions, plus standalone export/build/run checks. They also
compare the C++ gate, magnitude recursion, and warning thresholds with oracle
fixtures generated by the actual HpcKernelBench checker/reference functions. They do
not compile device code, validate CUDA race behavior, or measure GPU performance.
Run CUDA compilation, the smoke suite, and sanitizers on Zaratan before trusting
a new candidate. No GPU validation has been performed as part of this scaffold.
