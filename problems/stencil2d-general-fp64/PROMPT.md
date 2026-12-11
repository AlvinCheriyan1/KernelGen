# General-purpose 2D fp64 stencil on an A100

Create and optimize a reusable CUDA stencil implementation from scratch. This is
a bounded general-purpose **2D, fp64, constant-coefficient-per-call** stencil,
with runtime rectangular dimensions, radius, coefficients, and iteration count.
It is not restricted to one 3x3 operator or one grid shape. 3D, other precisions,
spatially varying coefficients, and other boundary conditions are out of scope.

Read `README.md` for build, Slurm, sanitizer, and result-capture commands.
No candidate kernel is supplied. The deliberately naive evaluator reference is
available for understanding semantics, but must not be called by your submission.

## Mathematical contract

The input is a contiguous, row-major H by W array of double values. Given radius
R and S=2R+1, one time step computes, for every interior point:

```text
u_next[y,x] = sum over dy=-R..R, dx=-R..R of
                 weights[(dy+R)*S + (dx+R)] * u[y+dy,x+dx]

interior: R <= y < H-R and R <= x < W-R
```

The offsets above define the coefficient orientation exactly: do not flip or
transpose the coefficients. Every cell outside this interior belongs to the
fixed boundary halo of width R. Preserve its original bits at every step.
Level t+1 consumes level t, not partially updated values from the same level.
Apply exactly T steps. T=0 is a bitwise copy of the complete input.

Supported domain:

- Integers 1 <= R <= 4; 2R+1 <= H,W <= 16384; 0 <= T <= 1000.
- Finite input values in [-1,1], including arbitrary asymmetric boundaries.
- Runtime finite fp64 coefficients with sum(abs(weights)) <= 1. Coefficients
  may be positive, negative, zero, asymmetric, dense, or sparse. The L1 constraint
  bounds error growth; it does not require a positive averaging operator.
- Coefficients are spatially invariant and constant for all steps in one call,
  but can change on every call, even if H, W, R and T stay the same.
- Only the first S*S coefficients are active. Ignore the inactive array suffix.
- A call uses one GPU and distinct, nonoverlapping input/output device arrays.
  Both pointers have normal double alignment; do not assume wider alignment.
- Support the domain when sufficient device memory is available. Handle CUDA
  errors explicitly instead of returning incomplete output.

## Required interface and files

Implement the declaration in `harness/stencil.h`:

```cpp
struct StencilSpec {
    int height, width, steps, radius;
    double weights[81];
};
void sweep(const double* d_in, double* d_out, const StencilSpec& spec);
```

`spec` and its weights reside on the host. Consume/copy the required host data
before returning; do not retain a reference to the caller's spec. Do not modify
the input array or spec, or access outside their declared extents. Write the
entire final grid, including its halo, to d_out. All work must be submitted on
device 0's default stream before returning. The evaluator synchronizes after
the call. Do not use background host work or change device/process/clock state.

You may retain scratch allocations, compiled specializations, and geometry
metadata across calls. Refresh coefficients and all input-dependent state for
every call. Memory use must remain bounded by the largest supported problem
seen so far; do not leak allocations or accumulate one workspace per call.

Deliver:

1. `kernels/<name>/stencil.cu`, plus optional sibling `.cu` files and local headers.
2. `NOTES.md`: start time, design choices, attempted versions, failures, commands,
   raw-result paths, measurements, and the reason for stopping.
3. `REPORT.md`: final method, scratch-memory requirement, per-case medians,
   geometric-mean speedup, regressions, hardware, and validation limitations.
4. `results/`: unfiltered benchmark/sanitizer logs and matching `build.json`,
   `compile.log`, and the exact candidate source for each reported version.

Only edit those candidate files. Do not change `harness/`, `tests/`, `tools/`, the
shell scripts, or task documents. If a trusted file has a defect, report a minimal
reproduction to the owner. Keep an independent evaluator copy for final review.

## Correctness rules

All field storage, coefficients, accumulations, and intermediate calculations
must be fp64. No fp32/fp16/bf16/TF32 computation. Integer indexing/control is fine.
FMA and reassociation are allowed. Use the HpcKernelBench fp64 stencil numerical
gate, documented with source provenance in `CORRECTNESS.md`. Compute a scale field
by starting from abs(input) and applying the same stencil with abs(weights), the
same fixed halo, and the same T. Compare the entire grid:

```text
max(abs(candidate - reference) / max(scale_T, 1e-300)) <= 1e-5
```

The denominator floor is elementwise. Do not substitute abs(reference) for scale
or propagate scale for fewer steps. This handles cancellation in signed operators.
Boundary values and T=0 copies must still match bitwise. The gate can accept
float-rounded outputs; it does not certify fp64 arithmetic. The owner must inspect
the source and, if needed, generated instructions. Allocation guards and sanitizers
complement these tests. Weak reference fields produce the same underflow/flat-field
warnings as HpcKernelBench; shorter-T cases still need to pass.

Every requested time level must be evaluated at every interior point. You may
keep intermediate levels in registers/shared memory and skip multiplications by
zero weights. Do not skip levels through convergence tests, FFTs, matrix powers,
closed forms, or an expanded multi-step operator. No memorized answers, seed
recognition, evaluator inspection, call-count detection, warmup-result reuse,
benchmark-result manipulation, or input-dependent results cached between calls.

Dispatching on public H/W/R/T and coefficient sparsity is allowed if each path
computes the specified operation for all inputs it accepts. Keep a correct path
for all supported parameters. Do not restrict support to the published cases.
Use plain CUDA C++ and the CUDA toolkit; no external stencil libraries, generators,
or copied optimized implementations. Develop only in this directory.

## Evaluation and objective

The harness first executes 122 CPU-cross-checked cases, covering every
radius, minimal/odd/rectangular grids, randomized dimensions, zero/odd/even T,
identity/shift/zero/signed/dense/cross weights, and random/checkerboard/impulse/ramp
interiors with arbitrary boundaries. Of these, ten compatibility cases use
HpcKernelBench's convex asymmetric star/box weights with positive inputs:
R=1..4 at T=5, plus R=1 at T=1000. Each performance case then receives two
warmup pairs and seven measured pairs. Each pair has fresh input and coefficients;
candidate and baseline receive identical data and alternate execution order.
Default seeds come from OS entropy after the binary is built and are printed.
`--seed` supports replay only; official runs require fresh seeds.

Every call resets input, poisons output, checks input/spec immutability, verifies
guards and boundaries, and validates the output. Large cases compare against the
naive GPU reference and its full-T magnitude recursion; small cases independently
cross-check both the CPU reference and magnitude field. All comparisons use the
same `max_scaled_err <= 1e-5` rule. Scale construction is outside timed samples.
No aggregate score is printed unless the entire requested suite passes.

Primary timing is synchronized host wall time around the entire sweep, including
coefficient upload, kernel launches, any internal copying, and required completion.
Input preparation/transfers, output poisoning, magnitude-scale computation,
validation, and reporting are outside
the timer. Persistent allocation/setup may be amortized by warmups; report cold
setup separately if investigated. The baseline is a deliberately naive fp64 CUDA
implementation, not a claim about state-of-the-art stencil performance.

The official full suite is fixed:

| H | W | T | R | Weight family |
|---:|---:|---:|---:|---|
| 256 | 384 | 1 | 1 | dense |
| 1024 | 1536 | 16 | 1 | signed |
| 4096 | 4096 | 128 | 1 | dense |
| 2049 | 4099 | 33 | 1 | cross |
| 512 | 1024 | 1 | 2 | dense |
| 1537 | 2049 | 16 | 2 | signed |
| 4096 | 8192 | 64 | 2 | cross |
| 1024 | 2048 | 32 | 3 | dense |
| 2051 | 1027 | 17 | 3 | signed |
| 512 | 2048 | 16 | 4 | dense |
| 1025 | 2051 | 33 | 4 | signed |
| 4096 | 2048 | 64 | 4 | cross |

Each case's speedup is median(reference wall time)/median(candidate wall time).
Maximize the **equally weighted geometric mean of these 12 speedups**. Publish all
per-case results, including regressions. Dense/cross coefficients are positive;
signed coefficients have random signs; all generated nontrivial families have
L1 norm approximately 0.99. Exact coefficients change each pair. Small tests also
include L1=0 and L1=1 operators. The full suite is a workload sample, not proof
of correctness for every supported shape. Test additional large/ragged/custom
cases, especially maximum R and long T, when evaluating your dispatch paths.

`--suite quick` and `--suite smoke` are exploratory. Custom cases, replay seeds,
fewer samples, MIG hardware, and sanitizer runs are never official results.
`--suite full --official` requires a tracked build, seven samples, and a full A100
with at least 35 GiB usable capacity (40 GB and 80 GB models qualify). Record the
actual model and capacity; do not mix hardware in comparisons or relabel it.

## Workflow and stopping condition

Record the start time. First implement and validate an independent simple kernel.
Then profile and optimize. Consider performance across different radii, skinny and
ragged shapes, shallow and deep iteration counts, and runtime coefficient updates.
These are evaluation dimensions, not a prescribed implementation strategy.

Use MIG and the quick suite for development. Use a full A100 to compare finalists
and produce the final official score. Run memcheck, racecheck, and synccheck on
the smoke suite and additional shapes covering every optimized path. Do not run
concurrent measurements on the same GPU allocation.

Stop after six hours wall time, or after three successive completed optimization
attempts each improve a validated full-suite A100 geometric mean by less than 2%.
If hardware, allocation, or tool access blocks progress, report the exact blocker;
do not claim an unmeasured stop condition. Queue wait time counts toward the budget.
Do not stop just because the first kernel passes.

Leave the best fully validated candidate, rebuild it, run sanitizers, then rerun
the full suite with fresh seeds and save all samples/provenance. If final GPU
validation is unavailable, clearly leave it pending. Summarize tradeoffs and all
remaining correctness, performance, or generality limitations in `REPORT.md`.
