Write the fastest CUDA kernel you can for an iterative 2D 9-point (3x3 box) fp64 stencil
on one NVIDIA A100 80GB. It must correctly compute every requested time step. Use the
provided trusted evaluator for correctness and performance; do not replace it.

## Working directory and trusted files

Work in `problems/stencil2d-box9-fp64/`. Add or optimize a kernel in `kernels/<name>/`.
The existing implementation is `kernels/streaming-tb/stencil.cu`.

Only change your kernel's source files, NOTES.md, and result/report files. Do not edit
`harness/`, `tests/`, `build.sh`, `run.sh`, this prompt, or the evaluator's thresholds,
inputs, reference, timing, or reporting logic. If the evaluator has a genuine problem,
report the evidence rather than weakening it. Do not import or call its reference
implementation from your submission. The evaluator owner must retain an independent
copy of the trusted files and review the final source and build flags.

## The problem

The grid u is a square N x N array of float64, indexed u[i,j] (row-major).
For each time step, interior points (1 <= i,j <= N-2) become:

    u'[i,j] = 0.5     *  u[i,j]
            + 0.09375 * (u[i+1,j-1] + u[i+1,j] + u[i+1,j+1] + u[i,j+1])
            + 0.03125 * (u[i-1,j-1] + u[i-1,j] + u[i-1,j+1] + u[i,j-1])

The outer boundary ring never changes: preserve its initial bits exactly. Apply this
T times; level t+1 consumes the complete level t. These asymmetric weights make a
flipped or transposed stencil incorrect.

Target: N=16384, T=1000, initial values uniform pseudorandom in [0,1).
The implementation must also work for every supported N>=3, T>=1, including the
structured [0,1) inputs used by the evaluator.

## What to deliver

1. `kernels/<name>/stencil.cu` (and any additional CUDA source files), implementing:

       void sweep(const double* d_in, double* d_out, int N, int T);

   The pointers hold N*N doubles. Do not modify d_in or access outside either array.
   Put the final result in d_out. You may retain scratch allocation and geometry/setup
   metadata across calls, but may not retain answers or input-dependent intermediate
   results for reuse in later calls. Submit work on device 0, stream 0; all work must
   be enqueued before sweep returns. Do not launch background host work or change GPU
   device, clocks, process state, evaluator state, or CUDA synchronization behavior.
2. `kernels/<name>/NOTES.md`: design, all tested versions, measurements, unsuccessful
   attempts, start/end times, and the stop condition. Distinguish historical event-only
   timings from the new synchronized wall times.
3. Raw final evaluator output and its `.build.txt` / `.sha256` build records in the
   kernel's `results/` directory. Identify the exact source revision, build ID, binary
   hash, GPU model/capacity, seed, compiler version, flags, and all measured samples.

The CPU/GPU reference, benchmark, build script and run script are already supplied.
Build with `./build.sh <name>`. Tune supported integer macros with, for example,
`EXTRA='-DKMAX=8 -DBX=384' OUT=bench_k8 ./build.sh <name>`. Candidate tuning flags are
not applied to the reference or evaluator. Diagnostic PROBE/NOSYNC/BLKTIME builds,
fast-math, and arbitrary compiler flags are rejected.

## Correctness and benchmark protocol

The supplied evaluator enforces this protocol; do not substitute your own score.

- Default seeds come from OS entropy on each invocation after the binary is built.
  The run prints the master seed and per-measurement seeds for replay. `--seed S`
  permits debugging/reproduction only; it is ineligible for an official result.
- Tests cover two seeds per fixed small/medium case, fresh random dimensions/step
  counts, impulses, checkerboards, asymmetric random boundaries, and two full-workload
  inputs. Selected cases cross-check the GPU reference against the CPU reference.
- The input must be unchanged, boundaries bit-identical, outputs finite, and allocation
  guards intact. For [0,1) inputs, the max absolute difference must be at most
  `min(1e-10, 32 * epsilon_float64 * T)` (about 7.11e-12 for T=1000). This conservative
  per-step fp64 roundoff allowance uses the stencil's non-expansive convex weights;
  it permits reassociation/FMA differences, not mixed precision. Do not relax it.
- Both candidate and the naive fp64 GPU reference get two warmup runs and seven
  measured runs. Each pair gets a fresh input, identical for the two implementations.
  Their execution order alternates with a random initial order. Reset input and
  poison output before every call; validate outputs and input immutability after
  every warmup and measured call. No score is published if any validation fails.
- Primary timing is steady-clock elapsed time around the whole sweep, with device
  synchronization immediately before and completion of all submitted GPU work before
  stopping. CUDA events surround the same call and are reported as diagnostics.
  Input generation, transfer, output poisoning and validation are outside both timers.
  Both implementations retain scratch allocations for warmed timing. First-use setup
  is absorbed by warmups; this is not a cold-start or host-transfer-inclusive metric.
- Report each implementation's median wall time and
  `GCell/s = (N-2)^2 * T / seconds / 1e9`. The only directly measured speedup is the
  ratio of these medians versus the supplied **naive fp64 reference**. Do not call
  this a speedup over ConvStencil, AN5D or another library without rerunning that
  implementation under the same workload, precision, setup and timing policy.
- `--no-small`, `--no-full-check`, `--no-time`, reduced shapes or fewer runs are for
  development. Timed outputs remain checked even when standalone checks are disabled.
  Skipped suites are labelled PARTIAL; a run doing no checks fails as NOT CHECKED.
- Final scoring uses `--official`: all checks, fresh seeds, N=16384, T=1000, seven runs,
  a tracked build and an actual full A100 80GB are required. An A100 40GB or MIG run
  is exploratory and must be labelled with the actual hardware. Never relabel it 80GB.

## Kernel rules

- All field storage and arithmetic must be fp64. No fp32, fp16, bf16 or TF32, even
  for intermediates. Integer indexing/control logic is fine. Review source and,
  where needed, generated instructions; output error alone cannot enforce precision.
- Every time level must be computed at every interior point using the specified
  9-point stencil. Intermediate levels may remain in registers/shared memory.
- No FFTs, matrix powers, closed forms, wider multi-step stencils, convergence-based
  early exits, or other shortcuts that skip levels. No hard-coded answers, seed/input
  recognition, call-count detection, warmup-result caching, or special-casing the
  benchmark's exact weights, N or T to avoid computation.
- Plain CUDA C++ and the CUDA toolkit only. No outside stencil libraries or code
  generators (AN5D, Devito, Halide, etc.) and no copying published stencil code.

## Running on Zaratan

You are on a LOGIN node with no GPU. Compile there, but run every GPU program through
Slurm. The compiler defaults to CUDA 12.8 in:

    /scratch/zt1/project/bhatele-lab/shared/kernel-bench/envs/kb-env/bin

From this problem directory:

    ./build.sh <name>
    ./run.sh mig <name> --n 8192 --t 1000
    ./run.sh a100 <name> --official

`run.sh` verifies the source and binary hashes and prints build provenance before
launch. Rebuild after any source change. `BIN=bench_k8` selects a tuning variant.
For quick iterations use smaller N/T and fewer runs, clearly labelled exploratory.
The evaluator and both implementations retain several grids, so do not run the full
16384-square case on a 5GB MIG slice. The run script requests 32GB host RAM.

If KB_JOBID is set, the a100 runner uses that existing allocation. Ensure other
work in it is finished: Slurm `--overlap` is not permission to time concurrent jobs.
Otherwise the runner requests a full A100 with a 30-minute limit. The generic A100
partition has previously supplied 40GB cards: `--official` intentionally fails there.
If an 80GB card is unavailable, run `./run.sh a100 <name>` for exploratory evidence,
state the limitation, and leave the official 80GB result pending. Do not invent it.

Clocks cannot be locked, so expect noise. Preserve all samples and use medians;
repeat measurements when evidence suggests contention, rather than selecting only
fast samples. Before final scoring, run Compute Sanitizer memcheck/racecheck/synccheck
on small cases through Slurm, e.g.:

    srun -p gpu --gres=gpu:a100_1g.5gb:1 -c 4 --mem=16G -t 20:00 \
      compute-sanitizer --tool memcheck --error-exitcode 1 \
      build/<name>/bench --n 65 --t 17 --no-small --no-time

Repeat with `--tool racecheck` and `--tool synccheck`, and include an aligned-strip
case such as N=1537, T=17. Sanitizer runs are correctness diagnostics, never timing
results. Work only in your current project, not other users' files or projects.

## When to stop

Record `date` at the start. Keep optimizing until one of these conditions holds:

- six hours of wall time have elapsed;
- the last three attempts each improve a validated full-A100 median by less than 2%;
- validated full-A100 medians stop improving and you can explain the measured limit.

Do not stop just because the first version works. Use exploratory results when the
specified hardware is unavailable, but never claim an unmeasured stop condition.
At the stopping point:

1. Leave the fastest version that passes the trusted evaluator, not a diagnostic probe.
2. Rebuild it, rerun the complete evaluator with fresh seeds, and save the unfiltered
   output and build records. Request `--official` on an 80GB A100; otherwise explicitly
   state that the official measurement remains pending.
3. List each attempted version with its validated median, hardware, configuration and
   seed. State the stop condition and any remaining validation limitations.
