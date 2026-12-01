# stencil2d-box9-fp64

Iterative 2D 9-point (3×3 box) fp64 stencil on an N×N grid. The boundary ring is fixed. The
target workload is N=16384, T=1000, with the initial grid uniform in [0,1). The full statement
and rules are in [PROMPT.md](PROMPT.md).

    u'[i,j] = 0.5     *  u[i,j]
            + 0.09375 * (u[i+1,j-1] + u[i+1,j] + u[i+1,j+1] + u[i,j+1])
            + 0.03125 * (u[i-1,j-1] + u[i-1,j] + u[i-1,j+1] + u[i,j-1])

## Interface every kernel implements

```cpp
// d_in, d_out: device arrays of N*N doubles, row-major. d_in must not be modified.
// Must compute all T steps, work for any N >= 3 and T >= 1. Scratch allocation allowed.
void sweep(const double* d_in, double* d_out, int N, int T);
```

## Build and run

```bash
./build.sh streaming-tb                     # -> build/streaming-tb/bench
./run.sh mig  streaming-tb --n 8192         # MIG slice: checks + timing at N=8192
./run.sh a100 streaming-tb                  # full A100: all checks + N=16384, T=1000 timing
./run.sh a100 streaming-tb --official       # official result; requires actual A100 80GB
EXTRA="-DKMAX=10" OUT=bench_k10 ./build.sh streaming-tb   # tuning-macro variant
BIN=bench_k10 ./run.sh mig streaming-tb --n 8192 --no-small
```

`harness/bench.cu` now uses OS-generated seeds, two inputs per fixed small/medium case,
structured and random-shape cases, and two full-workload inputs. The default suite has
1,295 standalone checks. For [0,1) inputs, maximum absolute error must be at most
`min(1e-10, 32 * epsilon_float64 * T)`; boundaries must be bit-identical, input unchanged,
outputs finite, and allocation guards intact. The tighter tolerance allows fp64
roundoff and still needs validation of the actual CUDA build on the cluster.

Both implementations get two warmup pairs and seven measured pairs. Every pair uses
a new random input; both outputs are poisoned before execution and checked afterwards.
Order alternates. The primary score is synchronized wall time for the complete sweep;
CUDA event times are diagnostic. Both implementations retain scratch between calls.
The reported speedup is **only versus the supplied naive fp64 reference**.

`--seed S` replays a run for debugging. Skipping suites labels the result PARTIAL;
timed outputs are always validated. Any failure suppresses aggregate timings and exits
nonzero. `--official` rejects replay, skipped checks, nondefault N/T/run count, or a
device other than a full A100 80GB. A 40GB run remains useful exploratory evidence.

The build rejects diagnostic probes and arbitrary compiler flags. It records source
and binary SHA-256 hashes, compiler/flags, Git state and a build ID in
`build/<kernel>/<binary>.build.txt` and `.sha256`. The runner checks those hashes before
launch and uses `KB_JOBID` for an existing full-A100 allocation when set. Keep the
allocation idle except for this measurement. Save the unfiltered output and both
build records with each new result. Rebuild after source changes.

Host-only regression tests (no CUDA needed):

```bash
python3 tests/test_harness.py
```

These test the real harness using a CUDA shim and synthetic faulty kernels; they do
not validate the submitted CUDA implementation. Follow the prompt's Slurm and Compute
Sanitizer instructions before accepting a new GPU result.

## Kernels

The numbers below are **historical, from the old evaluator**. They are not results of
the hardened protocol. Cross-project numbers are context, not controlled speedups.

| Kernel | Approach | Full A100 (N=16384, T=1000) | Notes |
|---|---|---|---|
| [streaming-tb](kernels/streaming-tb/) | Streaming temporal blocking, 8 steps per pass, row-sum reuse (6.5 fp64 ops/cell) | 486.5 ms, **551.7 GCell/s** | [NOTES](kernels/streaming-tb/NOTES.md), [REPORT](kernels/streaming-tb/REPORT.md) |

Hardened-evaluator results (synchronized wall time, fresh paired inputs). All runs were on an
**A100-SXM4-40GB, so they are exploratory; the official A100 80GB result is still pending**:

| Kernel | Change | Full A100 40GB median (N=16384, T=1000) | Notes |
|---|---|---|---|
| [streaming-tb](kernels/streaming-tb/) | unchanged | 479.27 ms, 559.96 GCell/s, 6.96x naive fp64 | `kernels/streaming-tb/results/hardened/` |
| [streaming-tb2](kernels/streaming-tb2/) | + neighbour-pair named barriers, MINSTEAL=16 | 479.27 ms, 559.96 GCell/s, 6.96x naive fp64 (separate allocation); 1.2–1.5% faster than streaming-tb in paired same-allocation runs | [NOTES](kernels/streaming-tb2/NOTES.md) |

These are other published kernels, measured on the same GPU model (A100-SXM4-40GB) by the lab's
HpcKernelBench, for the same stencil shape (box2d1r, 16384², T=1000):

| Kernel | GCell/s |
|---|---|
| ConvStencil (fp64 tensor cores, 3 steps merged per launch) | 182.3 |
| AN5D | 169.5 |
| cuDNN, one call per step | 21.3 |

## Adding a kernel

1. `mkdir kernels/<name>` and put the source file(s) there. One of them defines `sweep()` with
   the interface above. Every `.cu` in the folder is compiled and linked with the harness.
2. Add a `NOTES.md`: the approach, the versions you tried with their numbers, and what failed.
3. `./build.sh <name>`, then `./run.sh mig <name> --n 8192`. Once that passes, run
   `./run.sh a100 <name>`.
4. Save the final full-A100 output in `kernels/<name>/results/` and add a row to the table
   above.
