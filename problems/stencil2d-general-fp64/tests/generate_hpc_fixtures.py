#!/usr/bin/env python3
"""Regenerate oracle fixtures from an explicit local HpcKernelBench checkout.

Only the selected correctness/reference definitions are executed. No candidate
implementation is imported. NumPy is needed only to regenerate this fixture;
the normal regression suite and exported CUDA task do not require it.
"""
import ast
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import types
import warnings

import numpy as np


def selected_definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError(f"upstream definitions changed: {path}")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 tests/generate_hpc_fixtures.py /path/to/HpcKernelBench")
    upstream = Path(sys.argv[1]).resolve()
    paths = ["bench/kernelbench/harness.py", "bench/kernelbench/domains/stencil.py",
             "benchspecs/stencil/spec.yaml", "bench/audit/scripts/check10_stencil_gate_not_vacuous.py"]
    module = types.ModuleType("hpc_fixture_oracle")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(np=np, dataclass=dataclass, itertools=itertools, warnings=warnings)
    selected_definitions(upstream / paths[0], ["CorrectnessResult", "check_correctness"], ns)
    selected_definitions(upstream / paths[1], ["_sweep_fixed", "_build_weights", "_support_offsets",
                                             "_reference_uncached", "_warn_if_gate_weak"], ns)
    data = {"source_commit": subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                                     text=True).strip(),
            "source_sha256": {p: hashlib.sha256((upstream / p).read_bytes()).hexdigest() for p in paths},
            "gate_cases": [], "reference_cases": [], "warning_cases": []}

    def add_gate(label, out, ref, scale):
        result = ns["check_correctness"](np.array(out), np.array(ref), 1e-5, "fp64 reference",
                                         mode="max_scaled_err", scale=np.array(scale))
        data["gate_cases"].append({"name": label, "out": out, "ref": ref, "scale": scale,
                                   "passed": result.passed,
                                   "metrics": {key: getattr(result, key) for key in
                                               ("value", "max_abs_err", "max_pointwise_rel_err", "l2_rel_err")}})

    add_gate("exact", [0.25, -0.75], [0.25, -0.75], [0.5, 1.0])
    add_gate("threshold_inclusive", [1e-5], [0.0], [1.0])
    add_gate("threshold_above", [float(np.nextafter(1e-5, np.inf))], [0.0], [1.0])
    add_gate("cancellation_pass", [1e-6, 0.5], [1e-14, 0.5], [0.5, 0.5])
    add_gate("small_scale_fail", [1e-7], [0.0], [1e-4])
    add_gate("zero_scale_exact", [0.0], [0.0], [0.0])
    add_gate("floor_pass", [1e-306], [0.0], [1e-310])
    add_gate("floor_fail", [2e-305], [0.0], [0.0])
    add_gate("diagnostics", [0.2+1e-7, -0.5-2e-7], [0.2, -0.5], [0.8, 0.9])

    rng = np.random.default_rng(42)
    for r in range(1, 5):
        for kind in ("star", "box"):
            offsets = ns["_support_offsets"](kind, 2, r)
            weights = ns["_build_weights"](offsets, 2)
            for steps in ((1, 5, 100, 1000) if r==1 else (3,)):
                h, w = 2*r+3, 2*r+5
                initial = rng.uniform(0, 1, size=(h,w))
                workload = types.SimpleNamespace(offsets=offsets, dims=2, radius=r, named=None,
                                                 weights=weights, name=f"{kind}2d{r}r", grid_shape=(h,w),
                                                 initial_field=lambda dtype, a=initial: a.astype(dtype))
                ref, scale = ns["_reference_uncached"](workload, steps, "fixed")
                dense = np.zeros((2*r+1,2*r+1))
                for (dy,dx), value in weights.items():
                    dense[dy+r,dx+r] = value
                data["reference_cases"].append({"name": f"{kind}-r{r}-t{steps}", "h": h, "w": w,
                                                "r": r, "t": steps, "hpc_star": kind=="star",
                                                "weights": dense.ravel().tolist(), "input": initial.ravel().tolist(),
                                                "ref": ref.ravel().tolist(), "scale": scale.ravel().tolist()})
                # Audit #10: wrong outputs must fail, even at long T. Keep the
                # fixed boundary correct so this exercises the numerical gate.
                for label, factor in (("zero-interior", 0), ("wrong-scale-interior", 1.5)):
                    bad = ref.copy()
                    bad[r:-r,r:-r] *= factor
                    add_gate(f"{kind}-r{r}-t{steps}-{label}", bad.ravel().tolist(),
                             ref.ravel().tolist(), scale.ravel().tolist())

    # Signed input and coefficients require the propagated abs-field, not abs(ref).
    for steps in (1, 4, 11):
        r, h, w = 2, 7, 9
        offsets = ns["_support_offsets"]("box", 2, r)
        coefficients = rng.uniform(-1,1,len(offsets))
        coefficients *= 0.99/np.abs(coefficients).sum()
        weights = dict(zip(offsets,coefficients))
        initial = rng.uniform(-1,1,(h,w))
        workload = types.SimpleNamespace(offsets=offsets, dims=2, radius=r, named=None, weights=weights,
                                         name="signed", grid_shape=(h,w),
                                         initial_field=lambda dtype, a=initial: a.astype(dtype))
        ref, scale = ns["_reference_uncached"](workload, steps, "fixed")
        data["reference_cases"].append({"name": f"signed-t{steps}", "h": h, "w": w, "r": r, "t": steps,
                                        "weights": coefficients.tolist(), "input": initial.ravel().tolist(),
                                        "ref": ref.ravel().tolist(), "scale": scale.ravel().tolist()})

    for name, ref, scale in (("underflow", [0., 0.], [1e-251, 1e-251]),
                             ("flat", [0.5,0.5001], [0.5,0.5001]),
                             ("none", [0.,1.], [0.5,1.])):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ns["_warn_if_gate_weak"](types.SimpleNamespace(name=name, grid_shape=(1,2)),
                                     1000, "fixed", np.array(ref), np.array(scale))
        data["warning_cases"].append({"name": name, "ref": ref, "scale": scale,
                                      "warnings": [str(item.message) for item in caught]})
    output = Path(__file__).with_name("hpc_correctness_fixtures.json")
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(data['gate_cases'])} gate cases, {len(data['reference_cases'])} reference cases, "
          f"and {len(data['warning_cases'])} diagnostics from {data['source_commit']}")


if __name__ == "__main__":
    main()
