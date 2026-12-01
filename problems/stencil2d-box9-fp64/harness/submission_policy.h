#pragma once
// Forced into candidate translation units by the trusted build script.
// Diagnostic variants intentionally violate correctness and cannot be scored.
#if defined(PROBE) || defined(NOSYNC) || defined(BLKTIME)
#error "Diagnostic kernels cannot be built with the scoring harness"
#endif
#if defined(__FAST_MATH__)
#error "Fast-math builds are not permitted for the fp64 evaluator"
#endif
