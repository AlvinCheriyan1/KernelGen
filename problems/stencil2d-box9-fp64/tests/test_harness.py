#!/usr/bin/env python3
"""CPU regression tests for the real evaluator. No submitted GPU code is run.

Compiles bench.cu with a host CUDA shim and synthetic candidate implementations.
Also tests build flag rejection, provenance verification and batch failure status.
Run: python3 problems/stencil2d-box9-fp64/tests/test_harness.py
"""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

PROBLEM = Path(__file__).resolve().parents[1]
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
  const char* name = "NVIDIA A100-SXM4-40GB (HOST SIMULATION)";
  int multiProcessorCount = 108;
  size_t totalGlobalMem = 40ull*1024*1024*1024;
};
inline int cudaGetDeviceProperties(cudaDeviceProp*, int) { return 0; }
inline const char* cudaGetErrorString(int) { return "injected host shim error"; }
template<class T> int cudaMalloc(T** p, size_t n) {
  *p = static_cast<T*>(std::malloc(n)); return *p ? 0 : 1;
}
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaMemcpy(void* d, const void* s, size_t n, int) { std::memcpy(d,s,n); return 0; }
inline int cudaMemset(void* d, int c, size_t n) { std::memset(d,c,n); return 0; }
inline int cudaGetLastError() { return 0; }
inline int cudaDeviceSynchronize() { return std::getenv("FAKE_CUDA_ERROR") ? 1 : 0; }
struct HostEvent { std::chrono::steady_clock::time_point t; };
using cudaEvent_t = HostEvent*;
inline int cudaEventCreate(cudaEvent_t* e) { *e=new HostEvent; return 0; }
inline int cudaEventDestroy(cudaEvent_t e) { delete e; return 0; }
inline int cudaEventRecord(cudaEvent_t e) { e->t=std::chrono::steady_clock::now(); return 0; }
inline int cudaEventSynchronize(cudaEvent_t) { return 0; }
inline int cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms=std::chrono::duration<float,std::milli>(b->t-a->t).count(); return 0;
}
'''
DRIVER = r'''
static int calls=0;
static std::vector<double> cached;
static void damage(const char* mode, const double* in, double* out, int N) {
  if (!mode) return;
  if (!strcmp(mode,"nan")) out[N+1]=NAN;
  if (!strcmp(mode,"inf")) out[N+1]=INFINITY;
  if (!strcmp(mode,"input")) const_cast<double*>(in)[N+1]=0.0;
  if (!strcmp(mode,"guard")) out[(size_t)N*N]=0.0;
  if (!strcmp(mode,"input_guard")) const_cast<double*>(in)[-1]=0.0;
  if (!strcmp(mode,"boundary")) out[0]=std::nextafter(out[0],1.0);
  if (!strcmp(mode,"slack")) out[N+1]+=5e-11;
  if (!strcmp(mode,"roundoff")) out[N+1]+=1e-15;
  if (!strcmp(mode,"fp32")) for (int i=1;i<N-1;++i) for (int j=1;j<N-1;++j)
    out[i*N+j]=static_cast<double>(static_cast<float>(out[i*N+j]));
}
void reference_gpu(const double* in, double* out, int N, int T) {
  printf("REFERENCE_INPUT=%.17g\n",in[0]);
  reference_cpu(in,out,N,T);
  damage(std::getenv("FAKE_REF_MODE"),in,out,N);
}
void sweep(const double* in, double* out, int N, int T) {
  ++calls;
  printf("CANDIDATE_INPUT=%.17g\n",in[0]);
  const char* mode=std::getenv("FAKE_MODE");
  if (mode && (!strcmp(mode,"noop") || (!strcmp(mode,"timed_noop") && calls>2))) return;
  if (mode && !strcmp(mode,"cache") && !cached.empty()) {
    std::memcpy(out,cached.data(),cached.size()*sizeof(double)); return;
  }
  reference_cpu(in,out,N,T);
  if (mode && !strcmp(mode,"cache")) cached.assign(out,out+(size_t)N*N);
  damage(mode,in,out,N);
}
'''


def require(ok, message):
    if not ok:
        raise AssertionError(message)
    print(f"PASS: {message}", flush=True)


def main():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise SystemExit("clang++ or g++ required")
    with tempfile.TemporaryDirectory(prefix="kernelgen-regression-") as temp:
        folder = Path(temp)
        (folder / "cuda_runtime.h").write_text(SHIM)
        (folder / "reference.h").write_text((PROBLEM / "harness/reference.h").read_text())
        ref = (PROBLEM / "harness/reference.cu").read_text()
        cpu = ref[ref.index("void reference_cpu("):ref.index("// ---------------- GPU reference")]
        (folder / "driver.cpp").write_text(
            (PROBLEM / "harness/bench.cu").read_text() + "\n" + cpu + DRIVER
        )
        binary = str(folder / "bench")
        subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DKB_VERIFIED_BUILD=1", "-I", temp, str(folder / "driver.cpp"),
                        "-o", binary], check=True)
        common = ["--n", "17", "--t", "7", "--no-small", "--no-full-check", "--runs", "3", "--seed", "42"]

        def run(args=None, mode=None, ref_mode=None, extra_env=None):
            env = os.environ.copy()
            for key in ("FAKE_MODE", "FAKE_REF_MODE", "FAKE_CUDA_ERROR"):
                env.pop(key, None)
            if mode:
                env["FAKE_MODE"] = mode
            if ref_mode:
                env["FAKE_REF_MODE"] = ref_mode
            env.update(extra_env or {})
            p = subprocess.run([binary, *(common if args is None else args)], env=env,
                               text=True, capture_output=True)
            return p.returncode, p.stdout + p.stderr

        rc, output = run()
        require(rc == 0 and "speedup_vs_naive_fp64_reference=" in output and
                "OVERALL: PARTIAL" in output and "OFFICIAL_RESULT: NO" in output,
                "correct candidate produces validated exploratory comparison")
        inputs = re.findall(r"(?:CANDIDATE|REFERENCE)_INPUT=(.*)", output)
        require(len(inputs) == 10 and all(inputs[k] == inputs[k+1] for k in range(0,10,2))
                and len(set(inputs)) == 5, "each warmup/measured pair shares input; all five inputs differ")
        orders = re.findall(r"order=(.*)", output)
        require(len(orders) == 5 and all(a != b for a,b in zip(orders,orders[1:])),
                "candidate/reference order alternates")
        rc2, output2 = run()
        require(rc2 == 0 and re.findall(r"seed=\d+", output) == re.findall(r"seed=\d+", output2)
                and inputs == re.findall(r"(?:CANDIDATE|REFERENCE)_INPUT=(.*)", output2),
                "explicit seed replays exact input sequence")
        rc, output = run(common[:-2])
        rc2, output2 = run(common[:-2])
        require(rc == rc2 == 0 and "OS entropy" in output and
                re.search(r"^seed=(\d+)", output,re.M)[1] != re.search(r"^seed=(\d+)", output2,re.M)[1],
                "default runs obtain fresh OS seeds")
        for mode in ("noop", "timed_noop", "cache", "nan", "inf", "input", "guard", "input_guard", "boundary", "slack", "fp32"):
            rc, output = run(mode=mode)
            require(rc != 0 and "OVERALL: FAIL" in output and "median_wall_ms=" not in output,
                    f"rejects {mode} candidate without emitting aggregate timing")
        rc, output = run(mode="roundoff")
        require(rc == 0, "small fp64 rounding differences remain accepted")
        for mode in ("nan", "input", "guard", "boundary", "slack"):
            rc, output = run(ref_mode=mode)
            require(rc != 0 and "median_wall_ms=" not in output,
                    f"rejects faulty baseline ({mode})")
        rc, output = run(extra_env={"FAKE_CUDA_ERROR": "1"})
        require(rc != 0 and "CUDA error" in output, "CUDA errors fail the run")
        rc, output = run(["--no-small", "--no-full-check", "--no-time"])
        require(rc != 0 and "OVERALL: NOT CHECKED" in output and "OVERALL: PASS" not in output,
                "zero checks cannot report PASS")
        rc, output = run(["--n","17","--t","7","--no-small","--seed","9","--runs","2"])
        require(rc == 0 and output.count("case seed=") == 2 and "median_wall_ms=" in output,
                "two full-workload correctness seeds and even-run median supported")
        rc, output = run(["--n","17","--t","7","--no-small","--runs","2"], mode="noop")
        require(rc != 0 and "measured pair=" not in output, "correctness failure stops before timing")
        for args in (["--n"], ["--n","2"], ["--n","2147483647"], ["--t","0"],
                     ["--runs","0"], ["--runs","-1"], ["--seed","bad"],
                     ["--seed","18446744073709551616"], ["--official","--seed","42"],
                     ["--official","--no-small"]):
            rc, output = run(args)
            require(rc != 0, "rejects invalid arguments: " + " ".join(args))
        rc, output = run(["--official"])
        require(rc != 0 and "requires a full A100 80GB" in output,
                "40GB A100 cannot produce an official result")

        # Test compile-time diagnostic guards independently of CUDA availability.
        empty = folder / "empty.cpp"
        empty.write_text("int main() { return 0; }\n")
        for flag in ("PROBE", "NOSYNC", "BLKTIME"):
            p = subprocess.run([compiler,"-fsyntax-only",f"-D{flag}","-include",
                                str(PROBLEM/"harness/submission_policy.h"),str(empty)], capture_output=True)
            require(p.returncode != 0, f"compile guard rejects {flag}")
        for flag in ("-DPROBE=1", "-DNOSYNC=1", "--use_fast_math", "-include /tmp/evil.h"):
            env = dict(os.environ, EXTRA=flag)
            p = subprocess.run(["bash",str(PROBLEM/"build.sh"),"streaming-tb"], env=env, capture_output=True)
            require(p.returncode != 0 and b"unsupported EXTRA" in p.stderr,
                    f"build rejects flag before invoking compiler: {flag}")

        # Exercise the actual build/run scripts, using a fake compiler only because
        # CUDA is unavailable here. Hash verification uses the real sha256sum.
        project = folder / "build-smoke"
        shutil.copytree(PROBLEM, project, ignore=shutil.ignore_patterns("build", "__pycache__"))
        header=project/"kernels/streaming-tb/test_header.cuh"
        header.write_text("// fixture: source provenance includes candidate headers\n")
        fakebin = folder / "toolchain"
        fakebin.mkdir()
        log = folder / "compiler.jsonl"
        nvcc = fakebin / "nvcc"
        nvcc.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys
args=sys.argv[1:]
with open(os.environ['FAKE_NVCC_LOG'],'a') as f: f.write(json.dumps(args)+'\\n')
if '--version' in args:
    print('FAKE nvcc -- build plumbing test only')
else:
    out=pathlib.Path(args[args.index('-o')+1])
    out.write_text('' if '-c' in args else '#!/bin/sh\\necho FAKE_BENCH\\n')
    out.chmod(0o755)
''')
        nvcc.chmod(0o755)
        for name, body in {
            "git": "#!/bin/sh\nif [ \"$1\" = rev-parse ]; then echo fake-revision; fi\n",
            "srun": '#!/bin/sh\nwhile [ "$1" != bash ]; do shift; done\n'
                    'echo FAKE_SRUN\nif [ -n "$FAKE_MUTATE_ON_LAUNCH" ]; then '
                    'echo "// queued source change" >> "$FAKE_MUTATE_ON_LAUNCH"; fi\nexec "$@"\n',
        }.items():
            tool=fakebin/name; tool.write_text(body); tool.chmod(0o755)
        env=dict(os.environ, PATH=str(fakebin)+os.pathsep+os.environ["PATH"],
                 CUDA_BIN=str(fakebin), FAKE_NVCC_LOG=str(log), EXTRA="", OUT="bench")
        env.pop("NVCC_PREPEND_FLAGS", None); env.pop("NVCC_APPEND_FLAGS", None)
        p=subprocess.run(["bash",str(project/"build.sh"),"streaming-tb"],env=env,capture_output=True,text=True)
        require(p.returncode == 0, "default build script completes with fake toolchain: " + p.stderr.strip())
        env["EXTRA"]="-DKMAX=8 -DBX=384"
        log.write_text("")
        p=subprocess.run(["bash",str(project/"build.sh"),"streaming-tb"],env=env,capture_output=True,text=True)
        require(p.returncode == 0, "tuned build script completes with fake toolchain: " + p.stderr.strip())
        commands=[json.loads(line) for line in log.read_text().splitlines()]
        candidate=[c for c in commands if "-c" in c and any(x.startswith("kernels/") and x.endswith(".cu") for x in c)]
        trusted=[c for c in commands if "-c" in c and any(x.startswith("harness/") and x.endswith(".cu") for x in c)]
        require(candidate and trusted and all("-DKMAX=8" in c for c in candidate)
                and all("-DKMAX=8" not in c for c in trusted),
                "tuning flags apply only to candidate translation units")
        p=subprocess.run(["bash",str(project/"run.sh"),"a100","streaming-tb"],env=env,capture_output=True,text=True)
        require(p.returncode == 0 and "FAKE_BENCH" in p.stdout, "matching source/binary manifests allow launch")
        original_header=header.read_bytes()
        header.write_bytes(original_header+b"// header changed\n")
        p=subprocess.run(["bash",str(project/"run.sh"),"a100","streaming-tb"],env=env,capture_output=True,text=True)
        require(p.returncode != 0 and "FAKE_SRUN" not in p.stdout, "candidate header hash mismatch prevents launch")
        header.write_bytes(original_header)
        queued_env=dict(env, FAKE_MUTATE_ON_LAUNCH=str(header))
        p=subprocess.run(["bash",str(project/"run.sh"),"a100","streaming-tb"],env=queued_env,capture_output=True,text=True)
        require(p.returncode != 0 and "FAKE_SRUN" in p.stdout and "FAKE_BENCH" not in p.stdout,
                "source change while queued is rejected inside the allocation")
        header.write_bytes(original_header)
        kernel=project/"kernels/streaming-tb/stencil.cu"
        old=kernel.read_bytes(); kernel.write_bytes(old+b"\n// changed after build\n")
        p=subprocess.run(["bash",str(project/"run.sh"),"a100","streaming-tb"],env=env,capture_output=True,text=True)
        require(p.returncode != 0 and "FAKE_SRUN" not in p.stdout, "source hash mismatch prevents launch")
        kernel.write_bytes(old)
        exe=project/"build/streaming-tb/bench"
        exe.write_bytes(exe.read_bytes()+b"\n# changed binary\n")
        p=subprocess.run(["bash",str(project/"run.sh"),"a100","streaming-tb"],env=env,capture_output=True,text=True)
        require(p.returncode != 0 and "FAKE_SRUN" not in p.stdout, "binary hash mismatch prevents launch")

        # Execute the real batch script against a failing fake benchmark.
        fake = folder / "batch"
        (fake/"build/streaming-tb").mkdir(parents=True)
        (fake/"bin").mkdir()
        for name, contents in {"sha256sum":"#!/bin/sh\nexit 0\n", "nvidia-smi":"#!/bin/sh\nexit 0\n"}.items():
            path=fake/"bin"/name; path.write_text(contents); path.chmod(0o755)
        exe=fake/"build/streaming-tb/bench"
        exe.write_text("#!/bin/sh\nexit 7\n"); exe.chmod(0o755)
        Path(str(exe)+".build.txt").write_text("test manifest\n")
        env=dict(os.environ, PATH=str(fake/"bin")+os.pathsep+os.environ["PATH"])
        p=subprocess.run(["bash",str(PROBLEM/"kernels/streaming-tb/results/a100_final.sbatch")],
                         cwd=fake,env=env,capture_output=True)
        require(p.returncode == 7, "batch script propagates benchmark failure")
    print("All host regressions passed. CUDA compile and GPU validation remain required.")


if __name__ == "__main__":
    main()
