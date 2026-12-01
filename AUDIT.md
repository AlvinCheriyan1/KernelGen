# Manual benchmark audit

Audited 2026-11-30: locally available `origin/full-a100-results`, commit
`b824d31fa565cdd04b17f22e58c73ea2c6a8faa3`. This is a source and saved-log review,
plus executable host-side tests. It is not a fresh A100 measurement. The current
checkout has no CUDA compiler available; the remote branch was read without switching
branches. Existing benchmark and kernel files were not modified.

**Conclusion:** the default kernel source shows real fp64 stencil computation, with
no observed hard-coded answers or convergence shortcut. The harness nevertheless
has reproducible acceptance gaps, and the reported comparisons do not establish
fair baseline-versus-candidate timing.

All source paths below are relative to `problems/stencil2d-box9-fp64/` at the audited
commit. Permanent source links:
[harness][bench], [reference][reference], [kernel][kernel], [build][build],
[report][report], [recorded run][log], [batch script][batch].

## Findings

### High: the measured computation is never checked

`harness/bench.cu:124–150` generates a separate input with seed 42, performs two
warmups, and then times seven calls using the same pointers and input. It never
copies back or validates those outputs, checks that this input stayed unchanged,
or poisons the output between measured calls. Correctness checks earlier in the
program use a different seed and fresh allocations.

A candidate could pass the earlier checks but return without doing work during
timing. It could also cache a warmup result and reuse it. The submitted default
source does not show either behavior, but the evaluator would accept them.

**Reproduced:** compiled the original harness against a host CUDA shim and a
synthetic candidate that computes correctly only on its first call. With one
correctness check, two warmups and one timed call, the harness returns zero and
prints `OVERALL: PASS`, even though all three calls after the check do no work.
This tests the harness control flow, not GPU execution or the submitted kernel.

**Remedy:** generate fresh evaluator-controlled inputs for measured calls, supply
identical paired inputs to candidate and baseline, poison outputs before each
call, and validate every measured output and input immutability after timing.
Keep generation, copies and comparisons outside both implementations' timers.
Changing inputs as well as resetting outputs matters: otherwise cached warmup
answers can still pass. Reject performance results when any validation fails.

### High: baseline timing fairness is not established

Only `sweep()` is timed (`harness/bench.cu:133–149`). `reference_gpu()` is used for
correctness only. The comparisons to ConvStencil, AN5D, cuDNN and others come from
another project's historical measurements; that project's harness and cited JSON
are not in this branch.

`kernels/streaming-tb/REPORT.md:95–114` explicitly says ConvStencil merges time
steps, AN5D uses different coefficients, and the other project counts all cells
instead of interior cells. Those are not identical workload/rule comparisons.
The approximately 3× claim cannot be certified as a controlled comparison from
these artifacts. This does not demonstrate that the underlying measurements are false.

The current candidate's own event placement looks appropriate: both events and
all pass launches use stream 0; the start precedes `sweep()`, the stop follows it,
and the stop is synchronized. Thus the visible default path includes all passes
and work-queue initialization, not just one time step. CUDA events measure the
interval between recorded events, subject to stream ordering. See
[NVIDIA's event documentation](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html).

The number is a warmed, device-resident sweep measurement. Host input generation,
host/device input transfer and first-use scratch allocation are outside the timed
runs. The kernel retains scratch and occupancy setup across calls. In contrast,
`reference_gpu()` allocates and frees scratch on every call. Simply timing that
reference beside the candidate without deciding on a common setup policy would
introduce another asymmetry.

**Remedy:** measure both implementations in one trusted harness on the same GPU,
with the same input, coefficients, boundary policy, precision, T, warmup count,
timer scope, allocation policy and throughput denominator. Alternate or randomize
run order without overlapping executions; retain all samples and device/build
metadata. Report cold/setup-inclusive latency separately if it matters. For future
kernels that use additional streams, require explicit completion dependencies;
the current stream-0 timer is not a general check on arbitrary stream usage.

### Medium: real pseudorandom data, but predictable public test inputs

`harness/bench.cu:18–22` fills every element using `std::mt19937_64` and
`std::uniform_real_distribution<double>(0.0, 1.0)`. These are pseudorandom samples,
not a ramp, constant field or hard-coded answer. However, correctness always uses
`1234567 + 7919*N + T` (line 45), and timing always uses 42 (line 127). Each tested
shape/step count gets only one correctness input, known from the public source.

**Reproduced:** identical seeds reproduce identical arrays; changing the seed
changes the sample; all sampled values lie in [0,1). This is a sanity check, not
a statistical proof of generator quality or an A100 run.

**Remedy:** choose seeds in the evaluator after freezing the submission and record
them for replay. Include multiple seeds and additional hidden shapes/step counts.
Add impulse, checkerboard and asymmetric boundary cases within the stated input
domain to test stencil orientation and boundary propagation. Do not rely on seed
secrecy as a substitute for independent evaluator ownership and source inspection.

### Medium: the error threshold has substantial slack, but ordinary fp32 rounding fails

`harness/bench.cu:24–38,70` requires finite candidate outputs, maximum absolute
error <= 1e-10, bit-identical boundaries, and an unchanged input. The comparator
explicitly converts NaN differences to infinity; the usual NaN-comparison bypass
is not present. CPU/GPU reference cross-checks use 1e-12 on selected cases.

The full-run log reports an error of 2.331e-15, about 43,000 times smaller than the
allowed 1e-10. That slack is worth reviewing, but does not itself prove exploitation.
**Reproduced:** an interior perturbation of 5e-11 passes, one of 2e-10 fails, NaN
and infinity fail, and a one-ULP boundary change fails. Rounding the sample's
interior results through fp32 fails, as does replacing them with 0.5. These sample
tests cannot prove that all mixed-precision intermediate computations would fail.

The candidate's coefficients, field buffers, shared-memory values, accumulators,
pair sums and FMAs use doubles. `double2` and byte-copy instructions preserve
double storage; integer index/control arithmetic is not reduced field precision.
I found no fp32/half/tensor-core field path in the submitted source. The harness's
`float` event durations are timing data, not stencil arithmetic.

**Remedy:** calibrate a justified error bound across supported N/T and adversarial
inputs, allowing legitimate fp64 reassociation/FMA differences. Do not require
bitwise equality for interior results or derive a universal threshold from one
saved run. Inspect the actual build/disassembly when certifying the fp64 rule;
output accuracy alone cannot enforce an intermediate-precision requirement.

### Medium: unchecked runs can report PASS, and invalid probes are buildable

`allPass` starts true at `harness/bench.cu:96`. When both correctness groups are
disabled, the final message still says `OVERALL: PASS`. **Reproduced:** disabling
small checks, full checks and timing prints PASS without calling a candidate once.
When checks do fail, timing still runs, although the executable ultimately returns
nonzero. A consumer parsing only its median line can therefore record invalid results.

`kernels/streaming-tb/stencil.cu:191–196,281–285` contains a `PROBE` mode that reads
only a small row subset on the vector path and suppresses normal stores.
`NOSYNC` removes a required synchronization path (lines 403–407). These are documented
diagnostic experiments, disabled by default; their existence is not evidence that
the saved final result used them. `build.sh:22` accepts arbitrary `EXTRA` flags,
so invalid diagnostic binaries can be built and timed with checks disabled.

`results/a100_final.sbatch:15–20` does not stop on a failed final benchmark. Earlier
versions run with correctness disabled, and command substitution plus `echo`
does not propagate their exit status reliably. A successful batch-job exit alone
is not proof of correctness. The saved final output does explicitly show its
checks passing, so this finding does not erase that recorded evidence.

**Remedy:** distinguish PASS, FAIL and NOT CHECKED; official scoring must require
checks, stop after failures and reject diagnostic build flags. Record the exact
compiler command, macros, source revision and binary hash. Capture and propagate
each executable's status before printing or filtering its output.

## What the manual kernel/reference review supports

- CPU and GPU references implement the specified asymmetric weights and fixed
  boundary ring with distinct input/output buffers at each time step.
- The candidate's `sweep()` uses `T/KMAX` full passes plus a remainder; each pass
  pipelines K separate levels. The source retains intermediate levels on chip
  rather than replacing them with a wider multi-step formula. The default path
  shows no convergence test, known-input recognition, or output lookup table.
- The persistent allocations hold scratch and scheduling storage, not a visible
  answer cache. Work queues are reset on each pass.
- The harness checks 462 small and 105 medium cases plus the requested full case;
  selected cases also cross-check the GPU reference against the CPU reference.
- The saved log includes full N=16384, T=1000 correctness and seven timing samples.
  Its reported median and 551.7 GCell/s are arithmetically consistent. Its device
  is an A100-SXM4-40GB, not the requested 80GB model. No 80GB result is established.

These observations are not a proof of race freedom or correctness for every size.
GPU memory/race/synchronization sanitizer checks, fresh hidden-input runs, actual
binary inspection, and baseline reruns remain unperformed. The saved text log
does not cryptographically bind its executable or compile flags to this source.

## Reproduce the host checks

Run `python3 audit/check_harness.py` from this repository. It retrieves the exact
audited files from Git, builds temporary C++ code with clang++ or g++, and runs
10 RNG/comparator checks plus the two acceptance-gap demonstrations. It does not
need CUDA, execute the submitted kernel, or report GPU performance. All 12 checks
completed successfully during this audit.

[bench]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/harness/bench.cu
[reference]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/harness/reference.cu
[kernel]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/kernels/streaming-tb/stencil.cu
[build]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/build.sh
[report]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/kernels/streaming-tb/REPORT.md
[log]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/kernels/streaming-tb/results/a100_final_24283235.out
[batch]: https://github.com/AlvinCheriyan1/KernelGen/blob/b824d31fa565cdd04b17f22e58c73ea2c6a8faa3/problems/stencil2d-box9-fp64/kernels/streaming-tb/results/a100_final.sbatch
