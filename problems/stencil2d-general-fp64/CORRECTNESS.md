# Correctness policy from HpcKernelBench

The numerical gate is a C++ port of the neighboring HpcKernelBench checkout's
stencil correctness policy, inspected at commit
`a7cc169fae91dc40036b3913c13ef9756c49090e` on 2026-12-11.
The original checkout was `/Users/alvin/HPC/HpcKernelBench`. That path is provenance,
not a runtime dependency. No optimized stencil implementation was imported.

Source definitions:

- `bench/kernelbench/harness.py`: `check_correctness`, `CorrectnessResult`.
- `bench/kernelbench/domains/stencil.py`: `reference_stencil`,
  `_reference_uncached`, `_sweep_fixed`, `_build_weights`, `_warn_if_gate_weak`.
- `benchspecs/stencil/spec.yaml`: variant `stencil-cpu-gpu-kernel-fp64`, tolerance
  `1e-5` (the domain selects `max_scaled_err`, clarifying the spec's relative-error wording).
- `bench/audit/scripts/check10_stencil_gate_not_vacuous.py`: checks that zero and
  wrong-scale outputs fail at long iteration counts, and that weak gates warn.

Exact source file hashes are recorded in `tests/hpc_correctness_fixtures.json`.

## Numerical rule

Compute an independent fp64 reference for the same input, coefficients, radius,
dimensions, boundary convention, and iteration count. Alongside it, propagate a
magnitude field:

```text
scale_0 = abs(input)
scale_(t+1)[y,x] = sum(abs(weight[dy,dx]) * scale_t[y+dy,x+dx])
```

The scale uses the same fixed halo: its boundary remains `abs(initial boundary)`
for every step. After **all T steps**, compare the entire H by W output:

```text
max_scaled_err = max(abs(candidate - reference) / max(scale_T, 1e-300))
PASS iff max_scaled_err <= 1e-5
```

The maximum in the denominator is elementwise. This is not division by the
absolute reference output and not `allclose`. With signed terms, the reference
can be near zero through cancellation even when the computation's magnitude is
large. Applying the absolute-weight recursion for only one step, or replacing
it with `abs(reference)`, would change the upstream gate.

As upstream does, each comparison reports maximum absolute error, maximum
pointwise relative error (denominator floor `1e-300`), and L2 relative error as
secondary diagnostics. The L2 diagnostic is zero when the reference norm is zero,
matching upstream; only the maximum scaled error decides numerical acceptance.

`harness/correctness.h` contains the comparator and weak-gate diagnostics.
The GPU reference computes the magnitude recursion outside the performance
samples. Small cases also check both result and scale against CPU recursions.

## Test quality and diagnostics

The upstream weak-gate warnings are preserved:

- Maximum scale below `1e-250`: an effectively zero reference can make a zero
  result pass. Use a shorter-T case to check actual computation.
- `(max(reference)-min(reference))/max(max(scale),1e-300) < 1e-3`: the field is
  nearly flat and can conceal misplaced-data bugs. Use a larger grid or shorter T.

These warnings inspect the whole array, as upstream does, and do not by themselves
fail a run. A warning is a limitation of that case, not proof of correctness.

In addition to the general signed/runtime-weight cases, every run includes the
upstream synthetic 2D star and box operators for radii 1–4. They place half the
weight on the center and distribute the rest with a 3:1 forward/backward bias.
These convex weights and U(0,1) inputs avoid an answer disappearing through
geometric damping. There are short-T cases for every radius and T=1000 cases for
radius 1, using this task's fixed boundary convention. The input additionally
includes a signed-zero halo cell to check bitwise boundary preservation.

The checked-in oracle fixtures exercise upstream's actual functions on 37 gate
cases, 17 reference/scale cases, and three warning cases. The reference cases
include T=1, 5, 100, and 1000. Incorrect zero/wrong-scale interiors must fail even
when the fixed halo is preserved. Cancellation, threshold equality and the
`1e-300` denominator floor are tested separately. The C++ reference and propagated
scale must agree with the upstream oracle within `1e-13` absolute error on these
small fixtures; the public candidate acceptance threshold remains `1e-5` scaled.

## Deliberate scope differences

- This task fixes the boundary to the frozen in-array halo. Upstream also supports
  periodic and external zero halos; those operations are not added to this API.
- Upstream can shorten a large correctness run's T under a CPU-reference budget,
  preserving parity, before timing full T. This evaluator has a GPU reference and
  continues checking **full T for every warmup and measured output**; it does not
  adopt that reduced-step shortcut.
- Input/spec immutability, finite outputs, allocation guards, exact boundary/T=0
  copies, and sanitizers remain additional requirements. Invalid/nonfinite scale
  arrays are rejected explicitly.
- The general workload suite, fresh runtime weights, timing policy, and speedup
  baseline remain this experiment's own. Matching the numerical gate does not
  make its scores directly interchangeable with upstream performance results.
- The `1e-5` scaled gate replaces the original tighter absolute threshold. It may
  accept float-rounded values. All candidate arithmetic must still be fp64, but
  source/instruction review is needed to enforce precision; the numerical test
  cannot certify it.

## Reproduce the comparison

Normal standalone tests need a C++17 compiler and Python, with no upstream checkout
or NumPy dependency:

```bash
python3 tests/test_harness.py
```

To regenerate the recorded oracle outputs after intentionally reviewing an
upstream change, the evaluator owner can run (requires NumPy):

```bash
python3 tests/generate_hpc_fixtures.py /path/to/HpcKernelBench
python3 tests/test_harness.py
```

The generator executes only selected reference/checker definitions extracted
from the source AST. It does not import candidate implementations or copy any
optimized kernel into this task. Candidate agents must not regenerate fixtures
or alter the evaluator to make their submission pass.
