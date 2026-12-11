#!/usr/bin/env python3
"""Build evaluator separately from candidate, with fixed fp64 compiler flags."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from provenance import ROOT, digest, inventory, valid_name


def main():
    if len(sys.argv) != 2:
        raise ValueError("usage: ./build.sh KERNEL")
    kernel = valid_name(sys.argv[1])
    for name in ("EXTRA", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        if os.environ.get(name):
            raise ValueError(f"{name} must be unset; tune constants in candidate source")
    sources = sorted((ROOT / "kernels" / kernel).glob("*.cu"))
    if not sources:
        raise ValueError(f"create kernels/{kernel}/stencil.cu implementing sweep first")
    compiler = shutil.which("nvcc")
    if not compiler:
        raise ValueError("nvcc not found; load CUDA or set CUDA_BIN to its bin directory")
    before = inventory(kernel)
    flags = ["-O3", "-arch=sm_80", "-std=c++17", "-Iharness"]
    version = subprocess.check_output([compiler, "--version"], text=True)
    record = {"policy": "general-stencil-hpckernelbench-v2", "kernel": kernel, "sources": before,
              "compiler": compiler, "compiler_version": version, "flags": flags,
              "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    build_id = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    record["build_id"] = build_id
    output = ROOT / "build" / kernel
    output.mkdir(parents=True, exist_ok=True)
    # Invalidate the previous run record before attempting any compilation.
    (output / "build.json").unlink(missing_ok=True)
    header = output / "build_info.h"
    header.write_text(f'#define STENCIL_BUILD_ID "{build_id}"\n')
    objects = []
    commands = []
    with (output / "compile.log").open("w") as log:
        for group, inputs in (("candidate", sources),
                              ("harness", sorted((ROOT / "harness").glob("*.cu")) +
                               sorted((ROOT / "harness").glob("*.cpp")))):
            for index, source in enumerate(inputs):
                obj = output / f"{group}_{index}.o"
                cmd = [compiler, *flags]
                if group == "harness":
                    cmd += ["-include", str(header)]
                cmd += ["-Xptxas", "-v", "-c", str(source.relative_to(ROOT)), "-o", str(obj)]
                commands.append(cmd)
                print(shlex.join(cmd), flush=True)
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                objects.append(str(obj))
        cmd = [compiler, *flags, *objects, "-o", str(output / "bench")]
        commands.append(cmd)
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if before != inventory(kernel):
        raise ValueError("sources changed during build; rebuild")
    record["commands"] = commands
    record["binary_sha256"] = digest(output / "bench")
    (output / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Built build/{kernel}/bench (build_id={build_id})")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Build failed: {exc}\nSee build/<kernel>/compile.log for compiler diagnostics.")
