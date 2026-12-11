#!/usr/bin/env python3
"""CPU-only evaluator regression tests. These are NOT GPU/kernel benchmarks.

Compiles the real benchmark with a host CUDA shim and deliberately faulty
submissions. No optimized implementation is supplied or exercised here.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SHIM = r'''
#pragma once
#include <cstdlib>
#include <cstring>
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2;
struct cudaDeviceProp {
    char name[128]="HOST SIMULATION";
    size_t totalGlobalMem=5ull*1024*1024*1024;
    int multiProcessorCount=14;
};
inline int cudaGetDeviceProperties(cudaDeviceProp*, int) { return 0; }
inline const char* cudaGetErrorString(int) { return "injected CUDA error"; }
template<class T> int cudaMalloc(T** p, size_t n) {
    *p=static_cast<T*>(std::malloc(n)); return *p ? 0 : 1;
}
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaMemcpy(void* dst, const void* src, size_t n, int) { std::memcpy(dst,src,n); return 0; }
inline int cudaDeviceSynchronize() { return std::getenv("SIM_CUDA_ERROR") ? 1 : 0; }
inline int cudaGetLastError() { return 0; }
'''
DRIVER = r'''
#include "reference.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
static int calls=0;
static std::vector<double> cached;
static void damage(const char* mode, const double* in, double* out, const StencilSpec& s) {
    if (!mode) return;
    const size_t k=size_t(s.radius)*s.width+s.radius;
    if (!strcmp(mode,"nan")) out[k]=NAN;
    if (!strcmp(mode,"inf")) out[k]=INFINITY;
    if (!strcmp(mode,"input")) const_cast<double*>(in)[k]=2;
    if (!strcmp(mode,"guard")) out[size_t(s.height)*s.width]=0;
    if (!strcmp(mode,"input_guard")) const_cast<double*>(in)[-1]=0;
    if (!strcmp(mode,"boundary")) out[0]=0.0;
    if (!strcmp(mode,"spec")) const_cast<StencilSpec&>(s).weights[0]+=1;
    if (!strcmp(mode,"wrong")) out[k]+=0.001;
    if (!strcmp(mode,"fp32") && s.steps) out[k]=float(out[k]);
    if (!strcmp(mode,"roundoff") && s.steps) out[k]+=std::abs(out[k])*1e-15;
}
void reference_gpu(const double* in, double* out, const StencilSpec& s) {
    reference_cpu(in,out,s);
    damage(std::getenv("SIM_REFERENCE"),in,out,s);
}
void sweep(const double* in, double* out, const StencilSpec& s) {
    ++calls;
    const char* mode=std::getenv("SIM_CANDIDATE");
    if (mode && (!strcmp(mode,"noop") || (!strcmp(mode,"late_noop") && calls>124))) return;
    if (mode && !strcmp(mode,"cache") && !cached.empty()) {
        std::memcpy(out,cached.data(),cached.size()*sizeof(double)); return;
    }
    reference_cpu(in,out,s);
    if (mode && !strcmp(mode,"cache")) cached.assign(out,out+size_t(s.height)*s.width);
    damage(mode,in,out,s);
}
'''


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="stencil-general-tests-")
        cls.folder = Path(cls.temp.name)
        (cls.folder / "cuda_runtime.h").write_text(SHIM)
        (cls.folder / "driver.cpp").write_text(DRIVER)
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("a C++17 host compiler is required")
        cls.binary = cls.folder / "bench"
        subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", str(cls.folder), "-I", str(ROOT / "harness"), "-x", "c++",
                        str(ROOT / "harness/bench.cu"), str(ROOT / "harness/reference_cpu.cpp"),
                        str(cls.folder / "driver.cpp"), "-o", str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_bench(self, args=None, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SIM_")}
        env.update(settings)
        return subprocess.run([str(self.binary), *(args if args is not None else
                              ["--suite", "smoke", "--runs", "2", "--seed", "123"])],
                              env=env, text=True, capture_output=True)

    def test_valid_and_replay(self):
        a, b = self.run_bench(), self.run_bench()
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertIn("geomean_speedup_vs_naive_fp64=", a.stdout)
        self.assertIn("OFFICIAL_RESULT: NO", a.stdout)
        samples = lambda text: [s for s in text.splitlines() if s.startswith(("check=", "pair="))]
        self.assertEqual(samples(a.stdout), samples(b.stdout))
        self.assertEqual(len(samples(a.stdout)), 130)
        self.assertIn("max_scaled_err=", a.stdout)
        self.assertIn("scale=abs-weights-abs-input-full-T", a.stdout)
        pairs = [s.split("order=")[1] for s in a.stdout.splitlines() if s.startswith("pair=")]
        self.assertTrue(all(pairs[i] != pairs[i+1] for i in (0,1,2,4,5,6)))

    def test_rejects_bad_candidates(self):
        for mode in ("noop", "late_noop", "cache", "nan", "inf", "input", "guard", "input_guard",
                     "boundary", "spec", "wrong"):
            with self.subTest(mode=mode):
                result = self.run_bench(SIM_CANDIDATE=mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("OVERALL: FAIL", result.stderr)
                self.assertNotIn("geomean_speedup", result.stdout)
                self.assertNotIn("candidate_median_wall_ms", result.stdout)

    def test_rejects_bad_reference_and_cuda_errors(self):
        for settings in ({"SIM_REFERENCE": "wrong"}, {"SIM_REFERENCE": "nan"}, {"SIM_CUDA_ERROR": "1"}):
            result = self.run_bench(**settings)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("geomean_speedup", result.stdout)

    def test_roundoff_and_check_only(self):
        result = self.run_bench(SIM_CANDIDATE="roundoff")
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_bench(["--suite", "smoke", "--check-only", "--seed", "5"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("geomean_speedup", result.stdout)

    def test_numerical_gate_does_not_certify_fp64_arithmetic(self):
        # The upstream 1e-5 gate can accept float-rounded output. Precision is
        # a source-review requirement, not a claim made by this numerical test.
        result = self.run_bench(SIM_CANDIDATE="fp32")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fresh_seeds(self):
        args = ["--suite", "smoke", "--check-only"]
        a, b = self.run_bench(args), self.run_bench(args)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        seeds = lambda p: next(s for s in p.stdout.splitlines() if s.startswith("seed="))
        self.assertNotEqual(seeds(a), seeds(b))

    def test_invalid_options_and_official_hardware(self):
        for args in (["--height"], ["--runs", "0"], ["--runs", "-1"], ["--suite", "bad"],
                     ["--seed", "18446744073709551616"], ["--radius", "5"],
                     ["--height", "3"], ["--height", "0"], ["--radius", "0"],
                     ["--weights", "signed"], ["--unknown", "1"], ["--official"],
                     ["--official", "--suite", "full", "--seed", "1"],
                     ["--official", "--suite", "full"]):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_bench(args).returncode, 0)

    def test_cpu_reference_orientation_and_halo(self):
        source = self.folder / "oracle.cpp"
        source.write_text(r'''
#include "reference.h"
#include <cassert>
#include <cstring>
#include <vector>
int main() {
    for (int r=1; r<=4; ++r) for (int t=0; t<=3; ++t) {
        StencilSpec s{}; s.height=2*r+3; s.width=2*r+5; s.radius=r; s.steps=t;
        const int side=2*r+1;
        s.weights[side-1]=1; // dy=-r, dx=+r; not a flipped convolution.
        std::vector<double> a(s.height*s.width), b(a.size()), expected(a.size());
        for (size_t k=0;k<a.size();++k) a[k]=double(k);
        expected=a;
        for(int step=0;step<t;++step) {
            auto next=expected;
            for(int y=r;y<s.height-r;++y) for(int x=r;x<s.width-r;++x)
                next[y*s.width+x]=expected[(y-r)*s.width+x+r];
            expected.swap(next);
        }
        reference_cpu(a.data(),b.data(),s);
        assert(std::memcmp(expected.data(),b.data(),a.size()*sizeof(double))==0);
    }
}
''')
        compiler = shutil.which("clang++") or shutil.which("g++")
        binary = self.folder / "oracle"
        subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "harness"), str(source),
                        str(ROOT / "harness/reference_cpu.cpp"), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)

    def test_matches_hpc_kernelbench_oracles(self):
        fixtures = json.loads((ROOT / "tests/hpc_correctness_fixtures.json").read_text())
        source = self.folder / "hpc_parity.cpp"
        pieces = [r'''
#include "correctness.h"
#include "reference.h"
#include "hpc_weights.h"
#include <cassert>
#include <iostream>
#include <vector>
void near(double actual, double expected) {
    if (std::abs(actual-expected)>std::max(1e-300,std::abs(expected)*2e-12)) {
        std::cerr << "metric mismatch: " << actual << " vs " << expected << "\n";
        std::abort();
    }
}
int main() {
''']
        vector = lambda values: "{" + ",".join(repr(float(v)) for v in values) + "}"
        for case in fixtures["gate_cases"]:
            pieces += ["{", f"// {case['name']}",
                       f"std::vector<double> out{vector(case['out'])}, ref{vector(case['ref'])}, scale{vector(case['scale'])};",
                       "const auto m=correctness::measure(out,ref,scale);",
                       f"assert(m.passed()=={'true' if case['passed'] else 'false'});"]
            for actual, expected in (("max_scaled_err", "value"), ("max_abs_err", "max_abs_err"),
                                     ("max_pointwise_rel_err", "max_pointwise_rel_err"), ("l2_rel_err", "l2_rel_err")):
                pieces.append(f"near(m.{actual},{case['metrics'][expected]!r});")
            pieces.append("}")
        for case in fixtures["reference_cases"]:
            pieces += ["{", f"// {case['name']}", "StencilSpec s{};",
                       f"s.height={case['h']}; s.width={case['w']}; s.radius={case['r']}; s.steps={case['t']};",
                       f"std::vector<double> weights{vector(case['weights'])}, input{vector(case['input'])};",
                       f"std::vector<double> expected{vector(case['ref'])}, expected_scale{vector(case['scale'])};",
                       "std::copy(weights.begin(),weights.end(),s.weights);",
                       "std::vector<double> result(input.size()), scale(input.size());",
                       "reference_cpu(input.data(),result.data(),s);",
                       "reference_scale_cpu(input.data(),scale.data(),s);",
                       "for(size_t k=0;k<input.size();++k) {",
                       "assert(std::abs(result[k]-expected[k])<1e-13);",
                       "assert(std::abs(scale[k]-expected_scale[k])<1e-13); }"]
            if "hpc_star" in case:
                pieces += [f"const auto hpc=hpc_spec(s.height,s.width,s.steps,s.radius,{str(case['hpc_star']).lower()});",
                           "for(size_t k=0;k<weights.size();++k) assert(hpc.weights[k]==weights[k]);"]
            pieces.append("}")
        for case in fixtures["warning_cases"]:
            pieces += ["{", f"std::vector<double> ref{vector(case['ref'])}, scale{vector(case['scale'])};",
                       f"assert(correctness::weakness(ref,scale)==correctness::WeakGate::{case['name']});", "}"]
        pieces += [r'''
for (double bad : {NAN, INFINITY}) {
    bool rejected=false;
    try { correctness::measure({bad},{0.},{1.}); } catch (const std::runtime_error&) { rejected=true; }
    assert(rejected);
}
bool rejected=false;
try { correctness::measure({0.},{0.,1.},{1.}); } catch (const std::runtime_error&) { rejected=true; }
assert(rejected);
}
''']
        source.write_text("\n".join(pieces))
        compiler = shutil.which("clang++") or shutil.which("g++")
        binary = self.folder / "hpc_parity"
        subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(ROOT / "harness"), str(source),
                        str(ROOT / "harness/reference_cpu.cpp"), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)

    def test_export_build_provenance_and_slurm(self):
        task = self.folder / "exported"
        result = subprocess.run(["bash", str(ROOT / "export.sh"), str(task)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([p.name for p in (task / "kernels").iterdir()], [".gitkeep"])
        self.assertFalse((task / ".git").exists())
        self.assertFalse((task / "build").exists())
        self.assertNotEqual(subprocess.run(["bash", str(ROOT / "export.sh"), str(task)],
                                          capture_output=True).returncode, 0)
        candidate = task / "kernels/test"
        candidate.mkdir()
        source = candidate / "stencil.cu"
        source.write_text("// host test fixture; not a CUDA implementation\n")
        bin_dir = self.folder / "fakebin"
        bin_dir.mkdir()
        nvcc = bin_dir / "nvcc"
        nvcc.write_text(f"#!{sys.executable}\n" + '''
import pathlib, sys
if "--version" in sys.argv:
    print("FAKE COMPILER FOR SCRIPT TESTS")
else:
    out=pathlib.Path(sys.argv[sys.argv.index("-o")+1])
    out.write_text("#!/bin/sh\\necho SCRIPT_TEST_ONLY\\n")
    out.chmod(0o755)
''')
        nvcc.chmod(0o755)
        slurm = bin_dir / "srun"
        slurm.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
print("SLURM_ARGS="+json.dumps(sys.argv[1:]),flush=True)
i=sys.argv.index("bash")
os.execvp("bash",sys.argv[i:])
''')
        slurm.chmod(0o755)
        env = dict(os.environ, CUDA_BIN=str(bin_dir), PATH=str(bin_dir)+os.pathsep+os.environ["PATH"])
        for key in ("EXTRA", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "KB_JOBID", "SANITIZER"):
            env.pop(key, None)
        run = lambda cmd, **kwargs: subprocess.run(cmd, cwd=task, env=env, text=True, capture_output=True, **kwargs)
        built = run(["bash", "build.sh", "test"])
        self.assertEqual(built.returncode, 0, built.stderr)
        manifest = json.loads((task / "build/test/build.json").read_text())
        self.assertIn("harness/bench.cu", manifest["sources"])
        self.assertIn("kernels/test/stencil.cu", manifest["sources"])
        launched = run(["bash", "run.sh", "mig", "test", "--suite", "smoke"])
        self.assertEqual(launched.returncode, 0, launched.stderr)
        self.assertIn("--gpus=a100_1g.5gb:1", launched.stdout)
        self.assertIn("SCRIPT_TEST_ONLY", launched.stdout)
        self.assertNotEqual(run(["bash", "run.sh", "mig", "test", "--official"]).returncode, 0)
        source.write_text("// changed after build\n")
        self.assertNotEqual(run(["bash", "run.sh", "mig", "test"]).returncode, 0)
        env["EXTRA"] = "--use_fast_math"
        self.assertNotEqual(run(["bash", "build.sh", "test"]).returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
