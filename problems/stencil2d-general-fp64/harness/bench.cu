#include "reference.h"
#include "cuda_check.h"
#include "correctness.h"
#include "hpc_weights.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef STENCIL_BUILD_ID
#define STENCIL_BUILD_ID "untracked"
#endif

namespace {
constexpr size_t guard = 128;
constexpr double sentinel = -987654.125;
struct Case { int h, w, t, r; std::string weights; };
struct Options {
    std::string suite = "quick", weights = "dense";
    int runs = 7, h = 0, w = 0, t = -1, r = 0;
    bool official = false, check_only = false, seeded = false, custom = false;
    uint64_t seed = 0;
};
struct Samples { Case c; std::vector<double> candidate, reference; };

uint64_t integer(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("expected a nonnegative integer: " + value);
    size_t consumed;
    uint64_t result = std::stoull(value, &consumed);
    if (consumed != value.size()) throw std::runtime_error("invalid integer");
    return result;
}

Options parse(int argc, char** argv) {
    Options o;
    bool weights_given = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--official") { o.official = true; continue; }
        if (a == "--check-only") { o.check_only = true; continue; }
        if (a == "--help") {
            std::cout << "--suite smoke|quick|full --runs 1..31 --seed U64 --check-only --official\n"
                         "Custom case: --height H --width W --steps T --radius R "
                         "[--weights dense|signed|cross|hpc-box|hpc-star]\n";
            std::exit(0);
        }
        if (++i == argc) throw std::runtime_error("missing value for " + a);
        const std::string v = argv[i];
        if (a == "--suite") o.suite = v;
        else if (a == "--weights") { o.weights = v; weights_given = true; }
        else if (a == "--seed") { o.seed = integer(v); o.seeded = true; }
        else {
            const uint64_t n = integer(v);
            if (n > 16384) throw std::runtime_error("argument too large: " + a);
            if (a == "--runs") o.runs = int(n);
            else if (a == "--height") { o.h = int(n); o.custom = true; }
            else if (a == "--width") { o.w = int(n); o.custom = true; }
            else if (a == "--steps") { o.t = int(n); o.custom = true; }
            else if (a == "--radius") { o.r = int(n); o.custom = true; }
            else throw std::runtime_error("unknown argument: " + a);
        }
    }
    if (o.suite != "smoke" && o.suite != "quick" && o.suite != "full")
        throw std::runtime_error("unknown suite");
    if (o.weights != "dense" && o.weights != "signed" && o.weights != "cross" &&
        o.weights != "hpc-box" && o.weights != "hpc-star")
        throw std::runtime_error("unknown weight family");
    if (o.runs < 1 || o.runs > 31) throw std::runtime_error("runs must be 1..31");
    const bool custom = o.custom;
    if (weights_given && !custom) throw std::runtime_error("--weights requires a complete custom case");
    if (custom && (o.r < 1 || o.r > 4 || o.h < 2*o.r+1 || o.w < 2*o.r+1 ||
                   o.t < 0 || o.t > 1000))
        throw std::runtime_error("custom case needs H,W >= 2R+1, R=1..4, T=0..1000");
    if (o.official && (custom || o.seeded || o.check_only || o.runs != 7 || o.suite != "full"))
        throw std::runtime_error("official requires --suite full, 7 runs, fresh seeds, no custom case/check-only");
    if (!o.seeded) {
        std::ifstream entropy("/dev/urandom", std::ios::binary);
        if (!entropy.read(reinterpret_cast<char*>(&o.seed), sizeof(o.seed)))
            throw std::runtime_error("cannot read OS entropy");
    }
    return o;
}

double uniform(std::mt19937_64& rng) { return double(rng() >> 11) * 0x1.0p-53; }

StencilSpec make_spec(const Case& c, std::mt19937_64& rng) {
    if (c.weights == "hpc-box" || c.weights == "hpc-star")
        return hpc_spec(c.h, c.w, c.t, c.r, c.weights=="hpc-star");
    StencilSpec s{};
    s.height=c.h; s.width=c.w; s.steps=c.t; s.radius=c.r;
    const int side = 2*c.r+1;
    if (c.weights == "identity") { s.weights[c.r*side+c.r]=1; return s; }
    if (c.weights == "shift") { s.weights[side-1]=1; return s; }
    if (c.weights == "zero") return s;
    double norm = 0;
    for (int dy=-c.r; dy<=c.r; ++dy) for (int dx=-c.r; dx<=c.r; ++dx) {
        double v = 0.05 + uniform(rng);
        if (c.weights == "signed" && (rng() & 1)) v = -v;
        if (c.weights == "cross" && dx != 0 && dy != 0) v = 0;
        s.weights[(dy+c.r)*side+dx+c.r] = v;
        norm += std::abs(v);
    }
    // Margin below 1 keeps the generated L1 norm <= 1 despite rounding.
    for (int k=0; k<side*side; ++k) s.weights[k] *= 0.99/norm;
    return s;
}

std::vector<double> make_input(const Case& c, std::mt19937_64& rng, int pattern) {
    std::vector<double> v(size_t(c.h)*c.w);
    for (int y=0; y<c.h; ++y) for (int x=0; x<c.w; ++x) {
        double value = pattern==4 ? uniform(rng) : 2*uniform(rng)-1;
        const bool interior = y>=c.r && x>=c.r && y<c.h-c.r && x<c.w-c.r;
        if (interior) {
            if (pattern == 1) value = ((x+y)%2) ? -0.75 : 0.75;
            if (pattern == 2) value = (x==c.w/2 && y==c.h/2) ? 1 : 0;
            if (pattern == 3) value = (double(x)/c.w + 2.0*y/c.h)/3;
        }
        v[size_t(y)*c.w+x] = value;
    }
    v[0] = -0.0; // Boundary preservation is bitwise, including signed zero.
    return v;
}

struct Buffer {
    double* base = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) { CUDA_CHECK(cudaMalloc(&base, (n+2*guard)*sizeof(double))); }
    ~Buffer() { if (base) cudaFree(base); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    double* data() { return base+guard; }
    void put(const std::vector<double>& v) {
        std::vector<double> host(count+2*guard, sentinel);
        std::copy(v.begin(), v.end(), host.begin()+guard);
        CUDA_CHECK(cudaMemcpy(base, host.data(), host.size()*sizeof(double), cudaMemcpyHostToDevice));
    }
    std::vector<double> get() {
        std::vector<double> host(count+2*guard);
        CUDA_CHECK(cudaMemcpy(host.data(), base, host.size()*sizeof(double), cudaMemcpyDeviceToHost));
        for (size_t k=0; k<guard; ++k)
            if (host[k] != sentinel || host[count+guard+k] != sentinel)
                throw std::runtime_error("allocation guard modified");
        return std::vector<double>(host.begin()+guard, host.begin()+guard+count);
    }
};

bool same(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size()==b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(double))==0;
}

void validate(const std::vector<double>& result, const std::vector<double>& input,
              const StencilSpec& s) {
    for (int y=0; y<s.height; ++y) for (int x=0; x<s.width; ++x) {
        const size_t k = size_t(y)*s.width+x;
        if (!std::isfinite(result[k])) throw std::runtime_error("non-finite/unwritten output");
        if ((s.steps==0 || x<s.radius || y<s.radius || x>=s.width-s.radius || y>=s.height-s.radius) &&
            std::memcmp(&input[k], &result[k], sizeof(double))!=0)
            throw std::runtime_error("boundary or T=0 copy changed bits");
    }
}

correctness::Metrics compare(const std::vector<double>& out, const std::vector<double>& ref,
                             const std::vector<double>& scale) {
    const auto metrics = correctness::measure(out, ref, scale);
    if (!metrics.passed())
        throw std::runtime_error("max_scaled_err=" + std::to_string(metrics.max_scaled_err) +
                                 " exceeds HpcKernelBench tolerance 1e-5");
    return metrics;
}

using Sweep = void (*)(const double*, double*, const StencilSpec&);
double execute(Sweep function, Buffer& in, Buffer& out, const std::vector<double>& input,
               const StencilSpec& original, std::vector<double>& result) {
    in.put(input);
    out.put(std::vector<double>(input.size(), std::numeric_limits<double>::quiet_NaN()));
    StencilSpec s = original;
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    function(in.data(), out.data(), s);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    if (std::memcmp(&s, &original, sizeof(s)) != 0) throw std::runtime_error("spec modified");
    if (!same(in.get(), input)) throw std::runtime_error("input modified");
    result = out.get();
    validate(result, input, original);
    return ms;
}

void pair(const Case& c, uint64_t seed, int pattern, bool candidate_first, bool cpu,
          double& candidate_ms, double& reference_ms) {
    std::mt19937_64 rng(seed);
    const StencilSpec s = make_spec(c, rng);
    const bool hpc = c.weights=="hpc-box" || c.weights=="hpc-star";
    const auto input = make_input(c, rng, hpc ? 4 : pattern);
    Buffer in(input.size()), out(input.size());
    std::vector<double> candidate, reference;
    if (candidate_first) {
        candidate_ms = execute(sweep, in, out, input, s, candidate);
        reference_ms = execute(reference_gpu, in, out, input, s, reference);
    } else {
        reference_ms = execute(reference_gpu, in, out, input, s, reference);
        candidate_ms = execute(sweep, in, out, input, s, candidate);
    }
    // Evaluator-only magnitude recursion, outside both performance samples.
    // The boundary halo is frozen at abs(initial input), just as upstream.
    std::vector<double> absolute_input(input.size()), scale;
    for (size_t k=0; k<input.size(); ++k) absolute_input[k] = std::abs(input[k]);
    StencilSpec absolute_spec = s;
    const int side = 2*s.radius+1;
    for (int k=0; k<side*side; ++k) absolute_spec.weights[k] = std::abs(s.weights[k]);
    execute(reference_gpu, in, out, absolute_input, absolute_spec, scale);
    const auto metrics = compare(candidate, reference, scale);
    if (cpu) {
        std::vector<double> expected(input.size()), expected_scale(input.size());
        reference_cpu(input.data(), expected.data(), s);
        reference_scale_cpu(input.data(), expected_scale.data(), s);
        compare(scale, expected_scale, expected_scale);
        compare(reference, expected, expected_scale);
        compare(candidate, expected, expected_scale);
    }
    const auto weak = correctness::weakness(reference, scale);
    if (weak == correctness::WeakGate::underflow)
        std::cout << "WARNING: reference scale < 1e-250; all-zero output can pass this case; check shorter T\n";
    else if (weak == correctness::WeakGate::flat)
        std::cout << "WARNING: reference spread/scale < 1e-3; misplaced-data bugs can pass; check shorter T/larger grids\n";
    std::cout << "correctness max_scaled_err="<<metrics.max_scaled_err
              << " tolerance="<<correctness::tolerance
              << " max_abs_err="<<metrics.max_abs_err
              << " max_pointwise_rel_err="<<metrics.max_pointwise_rel_err
              << " l2_rel_err="<<metrics.l2_rel_err<<" cpu_crosscheck="<<(cpu ? "yes" : "no")<<"\n";
}

std::vector<Case> workloads(const Options& o) {
    if (o.h) return {{o.h,o.w,o.t,o.r,o.weights}};
    if (o.suite == "smoke") return {{17,35,3,1,"dense"},{19,33,2,4,"signed"}};
    if (o.suite == "quick") return {{256,384,8,1,"dense"},{513,1025,16,2,"signed"},
                                    {1024,1536,32,1,"cross"}};
    return {{256,384,1,1,"dense"}, {1024,1536,16,1,"signed"},
            {4096,4096,128,1,"dense"}, {2049,4099,33,1,"cross"},
            {512,1024,1,2,"dense"}, {1537,2049,16,2,"signed"},
            {4096,8192,64,2,"cross"}, {1024,2048,32,3,"dense"},
            {2051,1027,17,3,"signed"}, {512,2048,16,4,"dense"},
            {1025,2051,33,4,"signed"}, {4096,2048,64,4,"cross"}};
}

double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return (v[(v.size()-1)/2]+v[v.size()/2])/2;
}
void describe(const Case& c) {
    std::cout << " H="<<c.h<<" W="<<c.w<<" T="<<c.t<<" R="<<c.r<<" weights="<<c.weights;
}
}

int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(17) << std::unitbuf;
        const Options o = parse(argc, argv);
        cudaDeviceProp gpu{};
        CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
        std::cout << "build_id=" << STENCIL_BUILD_ID << "\nGPU=" << gpu.name
                  << " memory_bytes=" << gpu.totalGlobalMem << " SMs=" << gpu.multiProcessorCount
                  << "\nseed=" << o.seed << (o.seeded ? " replay" : " OS-entropy") << "\n";
        std::cout << "correctness_policy=hpckernelbench-max-scaled-err-v1 tolerance=1e-5"
                     " scale=abs-weights-abs-input-full-T boundary=fixed\n";
        if (o.official && (std::string(STENCIL_BUILD_ID)=="untracked" ||
            std::string(gpu.name).find("A100")==std::string::npos ||
            std::string(gpu.name).find("MIG")!=std::string::npos || gpu.multiProcessorCount<100 ||
            gpu.totalGlobalMem < 35ull*1024*1024*1024))
            throw std::runtime_error("official requires a tracked build and a full A100 (40GB or larger)");
        std::mt19937_64 rng(o.seed);
        // Includes minimal domains, odd and rectangular domains, every radius,
        // zero/odd/even steps, asymmetric and sparse weights, structured inputs.
        int checks = 0;
        for (int r=1; r<=4; ++r) {
            const std::vector<Case> cases = {
                {2*r+1,2*r+1,0,r,"dense"}, {2*r+1,2*r+3,1,r,"shift"},
                {17+2*r,35+2*r,2,r,"signed"}, {33+2*r,19+2*r,9,r,"cross"},
                {21+2*r,37+2*r,17,r,"identity"}, {29+2*r,23+2*r,3,r,"zero"},
                {int(9+rng()%25)+2*r,int(11+rng()%35)+2*r,int(1+rng()%19),r,"dense"}};
            for (const auto& c : cases) for (int p=0; p<4; ++p) {
                const uint64_t seed = rng();
                std::cout << "check="<<checks<<" seed="<<seed; describe(c); std::cout<<" pattern="<<p<<"\n";
                double cm, rm;
                pair(c,seed,p,checks%2,true,cm,rm);
                ++checks;
            }
        }
        // Upstream's asymmetric convex operators and positive fields keep
        // long-T checks useful: the answer cannot disappear through damping.
        for (int r=1; r<=4; ++r) for (const char* family : {"hpc-star", "hpc-box"}) {
            const Case c{17+2*r,33+2*r,5,r,family};
            const uint64_t seed=rng();
            std::cout << "check="<<checks<<" seed="<<seed; describe(c); std::cout<<" pattern=4\n";
            double cm, rm;
            pair(c,seed,4,checks%2,true,cm,rm);
            ++checks;
        }
        for (const char* family : {"hpc-star", "hpc-box"}) {
            const Case c{17,33,1000,1,family};
            const uint64_t seed=rng();
            std::cout << "check="<<checks<<" seed="<<seed; describe(c); std::cout<<" pattern=4\n";
            double cm, rm;
            pair(c,seed,4,checks%2,true,cm,rm);
            ++checks;
        }
        std::vector<Samples> all;
        for (const auto& c : workloads(o)) {
            Samples samples{c,{}, {}};
            const bool first = rng() & 1;
            const int count = o.check_only ? 2 : 2+o.runs;
            for (int i=0; i<count; ++i) {
                const uint64_t seed = rng();
                const bool candidate_first = first ^ bool(i%2);
                std::cout << "pair="<<i<<" seed="<<seed; describe(c);
                std::cout << " order="<<(candidate_first ? "candidate-first" : "reference-first")<<"\n";
                double cm, rm;
                pair(c,seed,i%4,candidate_first,size_t(c.h)*c.w<=20000 && c.t<=32,cm,rm);
                ++checks;
                std::cout << "validated_sample candidate_wall_ms="<<cm<<" reference_wall_ms="<<rm
                          << " phase="<<(o.check_only ? "check" : i<2 ? "warmup" : "measured")<<"\n";
                if (!o.check_only && i>=2) { samples.candidate.push_back(cm); samples.reference.push_back(rm); }
            }
            all.push_back(samples);
        }
        // Aggregate results are withheld until EVERY case succeeds.
        if (!o.check_only) {
            double log_speedup = 0;
            for (const auto& s : all) {
                const double cm=median(s.candidate), rm=median(s.reference), speedup=rm/cm;
                log_speedup += std::log(speedup);
                std::cout << "result"; describe(s.c);
                std::cout << " candidate_median_wall_ms="<<cm<<" reference_median_wall_ms="<<rm
                          << " speedup="<<speedup<<" GCell_s="
                          << double(s.c.h-2*s.c.r)*(s.c.w-2*s.c.r)*s.c.t/(cm*1e6)<<"\n";
            }
            std::cout << "geomean_speedup_vs_naive_fp64="<<std::exp(log_speedup/all.size())<<"\n";
        }
        std::cout << "OVERALL: PASS checks="<<checks<<" suite="<<(o.h ? "custom" : o.suite)
                  << "\nOFFICIAL_RESULT: "<<(o.official ? "YES" : "NO")<<"\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "OVERALL: FAIL "<<e.what()<<"\nOFFICIAL_RESULT: NO\n";
        return 1;
    }
}
