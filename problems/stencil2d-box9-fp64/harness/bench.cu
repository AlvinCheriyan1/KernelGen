// Trusted evaluator: fresh paired inputs, validated outputs, synchronized timing.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include "reference.h"

#ifndef KB_BUILD_ID
#define KB_BUILD_ID "untracked-build"
#endif
#ifndef KB_VERIFIED_BUILD
#define KB_VERIFIED_BUILD 0
#endif
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\nOVERALL: FAIL\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static void fill_random(std::vector<double>& h, uint64_t seed) {
  std::mt19937_64 g(seed);
  // Explicit 53-bit mapping makes replay independent of std::uniform_real_distribution.
  for (double& x : h) x = static_cast<double>(g() >> 11) * 0x1.0p-53;
}

static uint64_t fresh_seed() {
  uint64_t seed;
  FILE* f = std::fopen("/dev/urandom", "rb");
  if (!f) throw std::runtime_error("cannot open OS entropy source");
  const bool ok = std::fread(&seed, sizeof(seed), 1, f) == 1;
  std::fclose(f);
  if (!ok) throw std::runtime_error("cannot read OS entropy source");
  return seed;
}

static double tolerance(int T) {
  // For inputs in [0,1], this convex stencil is non-expansive in max norm.
  // Budget 32 eps per level for BOTH fp64 evaluation orders (including FMA /
  // reassociation), with the original absolute-error ceiling retained.
  return std::min(1e-10, 32.0 * std::numeric_limits<double>::epsilon() * T);
}

struct Cmp { double maxerr; bool boundaryExact; bool finite; };
static Cmp compare(const std::vector<double>& in, const std::vector<double>& got,
                   const std::vector<double>& ref, int N) {
  Cmp c{0.0, true, true};
  for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
    const size_t k = (size_t)i * N + j;
    if (!std::isfinite(got[k]) || !std::isfinite(ref[k])) c.finite = false;
    const double e = std::fabs(got[k] - ref[k]);
    c.maxerr = std::isfinite(e) ? std::max(c.maxerr, e) : INFINITY;
    if (i == 0 || j == 0 || i == N-1 || j == N-1)
      if (std::memcmp(&got[k], &in[k], sizeof(double))) c.boundaryExact = false;
  }
  return c;
}
static bool accepted(const Cmp& c, int T) {
  return c.finite && c.boundaryExact && c.maxerr <= tolerance(T);
}

struct Buffers {
  static constexpr size_t guard = 16;
  size_t n, bytes, allocated;
  double *rawIn = nullptr, *rawOut = nullptr, *in, *out;
  std::vector<double> h, got, ref, after;
  cudaEvent_t start, stop;
  explicit Buffers(int N) : n((size_t)N*N), bytes(n*sizeof(double)),
      allocated(bytes + 2*guard*sizeof(double)), h(n), got(n), ref(n), after(n) {
    CK(cudaMalloc(&rawIn, allocated)); CK(cudaMalloc(&rawOut, allocated));
    in = rawIn + guard; out = rawOut + guard;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
  }
  ~Buffers() {
    CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop));
    CK(cudaFree(rawIn)); CK(cudaFree(rawOut));
  }
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  bool guards_ok() {
    std::array<uint64_t, guard> words;
    for (double* raw : {rawIn, rawOut}) for (size_t offset : {size_t(0), n+guard}) {
      CK(cudaMemcpy(words.data(), raw+offset, sizeof(words), cudaMemcpyDeviceToHost));
      for (uint64_t word : words) if (word != UINT64_MAX) return false;
    }
    return true;
  }
};

using Sweep = void (*)(const double*, double*, int, int);
struct Measurement { double wallMs; float eventMs; bool inputOk, guardsOk; };
static Measurement invoke(Buffers& b, Sweep fn, int N, int T, std::vector<double>& output) {
  // Equal preparation before BOTH implementations. No RNG, copies, poisoning or
  // comparisons are inside either timer. Output cannot survive an earlier call.
  CK(cudaMemset(b.rawIn, 0xff, b.allocated));
  CK(cudaMemset(b.rawOut, 0xff, b.allocated));
  CK(cudaMemcpy(b.in, b.h.data(), b.bytes, cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
  auto begin = std::chrono::steady_clock::now();
  CK(cudaEventRecord(b.start));
  fn(b.in, b.out, N, T);
  CK(cudaGetLastError());
  CK(cudaEventRecord(b.stop));
  CK(cudaEventSynchronize(b.stop));
  // Wall time is primary: includes all submitted GPU work, even on other streams.
  CK(cudaDeviceSynchronize());
  auto end = std::chrono::steady_clock::now();
  Measurement m{};
  m.wallMs = std::chrono::duration<double, std::milli>(end-begin).count();
  CK(cudaEventElapsedTime(&m.eventMs, b.start, b.stop));
  CK(cudaMemcpy(output.data(), b.out, b.bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.after.data(), b.in, b.bytes, cudaMemcpyDeviceToHost));
  m.inputOk = std::memcmp(b.after.data(), b.h.data(), b.bytes) == 0;
  m.guardsOk = b.guards_ok();
  return m;
}

static bool validate(Buffers& b, int N, int T, const Measurement& candidate,
                     const Measurement& baseline, bool cpu, bool verbose) {
  const Cmp c = compare(b.h, b.got, b.ref, N);
  const Cmp r = compare(b.h, b.ref, b.ref, N); // also reject invalid baseline boundaries / NaNs
  bool ok = accepted(c, T) && accepted(r, T) && candidate.inputOk && baseline.inputOk
            && candidate.guardsOk && baseline.guardsOk;
  if (cpu) {
    // Reuse the transfer buffer to avoid another full-grid host allocation.
    reference_cpu(b.h.data(), b.after.data(), N, T);
    const Cmp rc = compare(b.h, b.ref, b.after, N);
    if (!accepted(rc, T)) {
      printf("REFERENCE MISMATCH N=%d T=%d err=%.3e\n", N, T, rc.maxerr);
      ok = false;
    }
  }
  if (verbose || !ok)
    printf("N=%d T=%d maxerr=%.3e limit=%.3e boundary=%s finite=%s input=%s guards=%s -> %s\n",
           N, T, c.maxerr, tolerance(T), c.boundaryExact && r.boundaryExact ? "exact" : "DIFF",
           c.finite && r.finite ? "yes" : "NO", candidate.inputOk && baseline.inputOk ? "unchanged" : "MODIFIED",
           candidate.guardsOk && baseline.guardsOk ? "intact" : "CORRUPT", ok ? "PASS" : "FAIL");
  return ok;
}

// Structured tests stay in the [0,1) domain; all have random asymmetric boundaries.
static void fill_case(Buffers& b, int N, uint64_t seed, int pattern) {
  fill_random(b.h, seed);
  if (!pattern) return;
  for (int i=1; i<N-1; ++i) for (int j=1; j<N-1; ++j) {
    double& x = b.h[(size_t)i*N+j];
    if (pattern == 1 || pattern == 3) x = 0.0;
    else x = ((i+j)&1) ? 0.75 : 0.125;
  }
  if (pattern == 1) b.h[(size_t)(1+seed%(N-2))*N + 1+(seed>>32)%(N-2)] = 0.875;
}

static bool check_case(int N, int T, uint64_t seed, bool cpu, int pattern = 0, bool verbose = false) {
  Buffers b(N);
  fill_case(b, N, seed, pattern);
  const auto ref = invoke(b, reference_gpu, N, T, b.ref);
  const auto got = invoke(b, sweep, N, T, b.got);
  const bool ok = validate(b, N, T, got, ref, cpu, verbose);
  if (!ok || verbose) printf("case seed=%llu pattern=%d\n", (unsigned long long)seed, pattern);
  return ok;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size()/2;
  return v.size()%2 ? v[m] : (v[m-1]+v[m])*0.5;
}

static bool time_pairs(int N, int T, int runs, std::mt19937_64& seeds) {
  Buffers b(N);
  std::vector<double> candidateTimes, baselineTimes, candidateEvents, baselineEvents;
  const bool firstCandidate = seeds() & 1;
  for (int r=-2; r<runs; ++r) {
    const uint64_t seed = seeds();
    fill_random(b.h, seed); // a new input for each warmup AND measured pair
    const bool candidateFirst = firstCandidate != ((r+2)%2 != 0);
    Measurement candidate, baseline;
    if (candidateFirst) {
      candidate = invoke(b, sweep, N, T, b.got);
      baseline = invoke(b, reference_gpu, N, T, b.ref);
    } else {
      baseline = invoke(b, reference_gpu, N, T, b.ref);
      candidate = invoke(b, sweep, N, T, b.got);
    }
    printf("%s pair=%d seed=%llu order=%s\n", r<0 ? "warmup" : "measured", r+2,
           (unsigned long long)seed, candidateFirst ? "candidate,reference" : "reference,candidate");
    if (!validate(b, N, T, candidate, baseline, N<=64 && T<=64, true)) return false;
    if (!std::isfinite(candidate.wallMs) || candidate.wallMs<=0 ||
        !std::isfinite(baseline.wallMs) || baseline.wallMs<=0 ||
        !std::isfinite(candidate.eventMs) || candidate.eventMs<=0 ||
        !std::isfinite(baseline.eventMs) || baseline.eventMs<=0) {
      fprintf(stderr, "invalid timer sample\n"); return false;
    }
    if (r>=0) {
      candidateTimes.push_back(candidate.wallMs); baselineTimes.push_back(baseline.wallMs);
      candidateEvents.push_back(candidate.eventMs); baselineEvents.push_back(baseline.eventMs);
    }
  }
  // No aggregate performance result is emitted until EVERY timed pair has passed.
  auto report = [&](const char* label, const std::vector<double>& wall, const std::vector<double>& event) {
    printf("%s wall_ms:", label); for (double x : wall) printf(" %.6f", x);
    printf("\n%s event_ms:", label); for (double x : event) printf(" %.6f", x);
    const double med = median(wall);
    printf("\n%s median_wall_ms=%.6f median_event_ms=%.6f GCell/s=%.3f\n", label, med,
           median(event), (double)(N-2)*(N-2)*T/(med*1e6));
  };
  report("candidate", candidateTimes, candidateEvents);
  report("naive_fp64_reference", baselineTimes, baselineEvents);
  printf("speedup_vs_naive_fp64_reference=%.6f (ratio of wall-time medians)\n",
         median(baselineTimes)/median(candidateTimes));
  return true;
}

static uint64_t number(const char* s, const char* option) {
  if (!s[0] || std::strspn(s, "0123456789") != std::strlen(s))
    throw std::invalid_argument(option);
  errno = 0; char* end;
  const auto value = std::strtoull(s, &end, 10);
  if (errno || *end) throw std::invalid_argument(option);
  return value;
}

int main(int argc, char** argv) try {
  int N=16384, T=1000, runs=7;
  bool small=true, full=true, timing=true, official=false, replay=false;
  uint64_t seed=0;
  for (int i=1; i<argc; ++i) {
    const char* arg=argv[i];
    if (!strcmp(arg,"--n") || !strcmp(arg,"--t") || !strcmp(arg,"--runs") || !strcmp(arg,"--seed")) {
      if (++i == argc) throw std::invalid_argument("missing option value");
      const uint64_t v=number(argv[i], arg);
      if (!strcmp(arg,"--seed")) { seed=v; replay=true; }
      else {
        if (v>INT32_MAX) throw std::invalid_argument("integer too large");
        if (!strcmp(arg,"--n")) N=(int)v;
        else if (!strcmp(arg,"--t")) T=(int)v;
        else runs=(int)v;
      }
    } else if (!strcmp(arg,"--no-small")) small=false;
    else if (!strcmp(arg,"--no-full-check")) full=false;
    else if (!strcmp(arg,"--no-time")) timing=false;
    else if (!strcmp(arg,"--official")) official=true;
    else throw std::invalid_argument(arg);
  }
  if (N<3 || T<1 || runs<1 || runs>10000 ||
      (size_t)N > (SIZE_MAX/sizeof(double)-2*Buffers::guard)/(size_t)N)
    throw std::invalid_argument("require N>=3, T>=1, 1<=runs<=10000, non-overflowing grid size");
  if (!small && !full && !timing) {
    printf("OVERALL: NOT CHECKED\n"); return 2;
  }
  if (official && (!small || !full || !timing || replay || N!=16384 || T!=1000 || runs!=7 || !KB_VERIFIED_BUILD))
    throw std::invalid_argument("official mode requires a tracked build, all checks, fresh seeds, N=16384 T=1000 runs=7");
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const bool target = std::strstr(prop.name,"A100") && !std::strstr(prop.name,"MIG") &&
                      prop.multiProcessorCount>=100 && prop.totalGlobalMem>=75ull*1024*1024*1024;
  printf("device: %s, %d SMs, %.1f GB; target_A100_80GB=%s\n", prop.name,
         prop.multiProcessorCount, prop.totalGlobalMem/1e9, target ? "yes" : "NO");
  if (official && !target) throw std::invalid_argument("official mode requires a full A100 80GB; use exploratory mode for other devices");
  if (!replay) seed=fresh_seed();
  printf("build_id=%s\nseed=%llu (%s) KB_MULT=%s\n", KB_BUILD_ID, (unsigned long long)seed,
         replay ? "replay; exploratory only" : "OS entropy", getenv("KB_MULT") ? getenv("KB_MULT") : "default");
  printf("mode=%s; primary=synchronized_wall; events=diagnostic; limit=%.3e\n",
         official ? "official" : "exploratory", tolerance(T));
  std::fflush(stdout);
  std::mt19937_64 seeds(seed);
  auto fail = []() { printf("OVERALL: FAIL (no valid performance result)\n"); return 1; };
  int checks=0;
  if (small) {
    const int Ns[]={3,4,5,6,7,8,9,10,11,16,17,31,32,33,50,63,64,65,100,127,128,129,199,200,231,232,233,234,255,256,257,299,300};
    const int Ts[]={1,2,3,4,5,7,8,11,12,13,24,25,30,37};
    const int Nm[]={511,512,513,514,700,767,768,769,1000,1023,1500,1537,2048,2049,3001};
    const int Tm[]={1,2,7,8,13,24,25};
    for (int repeat=0; repeat<2; ++repeat) {
      for (int n : Ns) for (int t : Ts) {
        if (!check_case(n,t,seeds(),(n<=64 && t<=13)||(n==300 && t==37))) return fail();
        ++checks;
      }
      for (int n : Nm) for (int t : Tm) {
        if (!check_case(n,t,seeds(),false)) return fail();
        ++checks;
      }
    }
    for (int n : {17,65,257,769,1537}) for (int t : {1,2,7,8,9,15,16,17,31})
      for (int pattern=1; pattern<=3; ++pattern) {
        if (!check_case(n,t,seeds(),n<=65,pattern)) return fail();
        ++checks;
      }
    for (int k=0; k<24; ++k) {
      const int n=k<16 ? 3+seeds()%298 : 501+seeds()%1550;
      const int t=1+seeds()%65;
      if (!check_case(n,t,seeds(),n<=64)) return fail();
      ++checks;
    }
    printf("small/medium/structured/random checks: %d PASS\n", checks);
  }
  if (full) for (int repeat=0; repeat<2; ++repeat) {
    if (!check_case(N,T,seeds(),N<=64 && T<=64,0,true)) return fail();
    ++checks;
  }
  if (timing && !time_pairs(N,T,runs,seeds)) return fail();
  printf("OVERALL: %s\n", small && full ? "PASS" : "PARTIAL (selected checks and any timed outputs passed)");
  printf("OFFICIAL_RESULT: %s\n", official ? "VALID" : "NO (exploratory run)");
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr,"error: %s\nOVERALL: FAIL\n",e.what()); return 2;
}
