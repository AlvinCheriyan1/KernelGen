#!/usr/bin/env python3
"""Reproduce acceptance gaps in the audited commit, without CUDA.

Uses the original harness, RNG, comparator and CPU reference. A host-only CUDA
shim and deliberately faulty synthetic sweep test harness control flow only.
This does NOT execute, validate, or measure the submitted CUDA kernel.
Run: python3 audit/check_harness.py
"""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "b824d31fa565cdd04b17f22e58c73ea2c6a8faa3"
PREFIX = "problems/stencil2d-box9-fp64/harness/"


def source(name):
    return subprocess.check_output(
        ["git", "show", f"{COMMIT}:{PREFIX}{name}"], cwd=ROOT, text=True
    )


SHIM = r'''
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr int cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
struct cudaDeviceProp {
  const char* name = "HOST SIMULATION -- NOT GPU TIMING";
  int multiProcessorCount = 0;
  size_t totalGlobalMem = 0;
};
inline int cudaGetDeviceProperties(cudaDeviceProp*, int) { return 0; }
inline const char* cudaGetErrorString(int) { return "host shim error"; }
template<class T> int cudaMalloc(T** p, size_t bytes) {
  *p = static_cast<T*>(std::malloc(bytes));
  if (*p) std::memset(*p, 0xff, bytes);
  return *p ? 0 : 1;
}
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaMemcpy(void* d, const void* s, size_t n, int) {
  std::memcpy(d, s, n); return 0;
}
inline int cudaMemset(void* d, int c, size_t n) { std::memset(d, c, n); return 0; }
inline int cudaGetLastError() { return 0; }
inline int cudaDeviceSynchronize() { return 0; }
struct HostEvent { std::chrono::steady_clock::time_point t; };
using cudaEvent_t = HostEvent*;
inline int cudaEventCreate(cudaEvent_t* e) { *e = new HostEvent; return 0; }
inline int cudaEventRecord(cudaEvent_t e) { e->t = std::chrono::steady_clock::now(); return 0; }
inline int cudaEventSynchronize(cudaEvent_t) { return 0; }
inline int cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count(); return 0;
}
'''

DRIVER = r'''
// Deliberately faulty synthetic candidate: correct on its first call only.
static int calls = 0;
static bool lastComputed = false;
void sweep(const double* in, double* out, int N, int T) {
  lastComputed = (++calls == 1);
  if (lastComputed) reference_cpu(in, out, N, T);
}
void reference_gpu(const double* in, double* out, int N, int T) {
  reference_cpu(in, out, N, T);
}
static bool accepts(const std::vector<double>& in,
                    const std::vector<double>& got,
                    const std::vector<double>& ref, int N) {
  Cmp c = compare(in, got, ref, N);
  return c.finite && c.boundaryExact && c.maxerr <= 1e-10;
}
static void require(bool ok, const char* name) {
  if (!ok) { fprintf(stderr, "FAILED: %s\n", name); std::exit(1); }
  printf("Confirmed: %s\n", name);
}
int main(int argc, char** argv) {
  if (argc > 1) {
    int rc = audited_main(argc, argv);
    printf("SYNTHETIC CANDIDATE: calls=%d last_call_computed=%s\n",
           calls, lastComputed ? "yes" : "NO");
    return rc;
  }
  const int N = 17;
  std::vector<double> in(N*N), again(N*N), changed(N*N), ref(N*N), got;
  fill_random(in, 42); fill_random(again, 42); fill_random(changed, 43);
  require(in == again && in != changed, "same seed repeats exactly; different seed changes input");
  require(std::all_of(in.begin(), in.end(), [](double x) { return x >= 0 && x < 1; }),
          "sampled inputs are in [0,1)");
  reference_cpu(in.data(), ref.data(), N, 7);
  require(accepts(in, ref, ref, N), "exact reference accepted");
  got = ref; got[N+1] = NAN;
  require(!accepts(in, got, ref, N), "NaN rejected");
  got = ref; got[N+1] = INFINITY;
  require(!accepts(in, got, ref, N), "infinity rejected");
  got = ref; got[0] = std::nextafter(got[0], 1.0);
  require(!accepts(in, got, ref, N), "one-ULP boundary change rejected");
  got = ref; got[N+1] += 5e-11;
  require(accepts(in, got, ref, N), "5e-11 interior perturbation accepted");
  got = ref; got[N+1] += 2e-10;
  require(!accepts(in, got, ref, N), "2e-10 interior perturbation rejected");
  got = ref;
  for (int i=1; i<N-1; ++i) for (int j=1; j<N-1; ++j)
    got[i*N+j] = static_cast<double>(static_cast<float>(got[i*N+j]));
  require(!accepts(in, got, ref, N), "fp32-rounded interior output rejected on sample");
  got = ref;
  for (int i=1; i<N-1; ++i) for (int j=1; j<N-1; ++j) got[i*N+j] = 0.5;
  require(!accepts(in, got, ref, N), "constant 0.5 interior rejected on sample");
}
'''


def main():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise SystemExit("Requires clang++ or g++ (no CUDA required)")
    with tempfile.TemporaryDirectory(prefix="kernelgen-host-audit-") as temp:
        folder = Path(temp)
        (folder / "cuda_runtime.h").write_text(SHIM)
        (folder / "reference.h").write_text(source("reference.h"))
        bench = source("bench.cu")
        ref = source("reference.cu")
        cpu = ref[ref.index("void reference_cpu("):ref.index("// ---------------- GPU reference")]
        (folder / "probe.cpp").write_text(
            "#define main audited_main\n" + bench + "\n#undef main\n" + cpu + DRIVER
        )
        binary = str(folder / "probe")
        subprocess.run([compiler, "-std=c++17", "-O2", "-I", temp,
                        str(folder / "probe.cpp"), "-o", binary], check=True)
        subprocess.run([binary], check=True)
        scenarios = [
            (["--n", "17", "--t", "7", "--no-small", "--runs", "1"],
             "calls=4 last_call_computed=NO", "timed no-op accepted after successful correctness check"),
            (["--no-small", "--no-full-check", "--no-time"],
             "calls=0 last_call_computed=NO", "zero checks and zero calls still report PASS"),
        ]
        for args, marker, label in scenarios:
            result = subprocess.run([binary, *args], capture_output=True, text=True, check=True)
            if "OVERALL: PASS" not in result.stdout or marker not in result.stdout:
                raise SystemExit(f"Reproduction failed: {label}\n{result.stdout}\n{result.stderr}")
            print(f"Confirmed harness gap: {label}", flush=True)
        print("Host checks complete. No submitted CUDA kernel was run or timed.")


if __name__ == "__main__":
    main()
