# streaming-tb2 — notes (hardened-evaluator session)

Start time: **Mon Nov 30 23:33:22 EST 2026** (`date` at the start of this session).
End time and stop condition: see the last section.

`streaming-tb2` is `../streaming-tb` (v9 in its NOTES) plus two changes:

* **v10 — per-row neighbour-pair named barriers (`NBSYNC=2`).** The one `__syncthreads` per
  row-iteration is replaced by hardware named barriers between adjacent warps. Pair (w, w+1)
  uses barrier id 1+w with a thread count of 64. Even warps sync right then left; odd warps
  sync left then right. So pairs (0,1),(2,3),… complete first and (1,2),(3,4),… second (depth 2,
  no ripple through all 12 warps). The only per-row cross-thread data are the edge values in
  the double-buffered `sL/sR` arrays, and a warp reads only its two neighbours' edges. One
  pair barrier per iteration orders the edge writes of iteration `it` before the
  neighbours' reads in `it+1` (RAW). It also orders the reads in `it-1` before the overwrite of
  the same buffer half in `it+1` (WAR). The claim broadcast (`sHi`) is still covered by the
  existing block-wide `__syncthreads` once per 16-row chunk.
* **v11 — `MINSTEAL=16`** (was 32): finer work stealing at the end of each pass.

Everything else (6.5 fp64 ops/cell arithmetic, K=8 levels per pass, 384 threads x 2
columns, cp.async ring, boundary handling, dynamic claiming) is unchanged; see
`../streaming-tb/NOTES.md`. The arithmetic is still plain fp64 FMA/ADD/MUL with generic
coefficients. Every level is computed at every point.

Build: `./build.sh streaming-tb2`. The defaults are the final configuration; no EXTRA flags.

## Hardware and tools actually available

* Every full-A100 allocation from the `gpu` partition (nodes gpu-b9-*, gpu-b10-*, gpu-b11-*)
  was an **NVIDIA A100-SXM4-40GB** (108 SMs, 1410 MHz max SM clock, driver 595.71.05).
  No A100 80GB was available; Slurm exposes no feature to request one. All full-A100 numbers
  below are therefore **exploratory (40GB)**. **The official 80GB measurement is still pending.**
  `--official` was never run, because it is only allowed on an 80GB card.
* MIG = A100-SXM4-40GB MIG 1g.5gb (14 SMs). MIG numbers are only used to compare versions
  with each other.
* Nsight Compute could not profile on either node type: "driver resource was unavailable",
  presumably because DCGM is collecting (`logs/ncu_baseline_*.txt`). So there are no profiler
  stall data. Decisions are based on SASS inspection and measurement.
* Compiler: CUDA 12.8 (V12.8.93), `-O3 -arch=sm_80 -std=c++17`. Builds ran through the trusted
  `build.sh`. Some builds ran on a `standard` CPU compute node through `srun`, because the
  login node took ~15 min per build. Two compute-node builds failed with a host-environment
  error (`string.h: No such file`); the same build succeeded on the login node.

## Timing semantics

* **Historical (old evaluator, `../streaming-tb/NOTES.md`)**: CUDA-event times around the
  sweep, a single input reused for all runs. Do not compare those numbers directly with the
  ones below.
* **This session (hardened evaluator)**: the primary metric is synchronized steady-clock wall
  time around the whole `sweep`, with fresh paired inputs and both implementations validated
  after every call. Event medians are recorded in the raw logs; they agree with wall medians
  to within ~0.02 ms.
* Noise: the same binary varies by up to ~2% between allocations (streaming-tb medians 479.0–499.9 ms over 9 runs), and individual samples are often bimodal (≈480 vs ≈500 ms). The comparisons
  below therefore pair each candidate with a baseline run **in the same allocation** (sequential
  runs, `ab_a100.sbatch`, using `KB_JOBID` with no concurrent work).

## 1. Baseline under the hardened evaluator (streaming-tb, unchanged source)

`kernels/streaming-tb/results/hardened/a100_baseline_20261130_2348.out` (job 24363766, gpu-b11-2):

* all 1,293 small/medium/structured/random checks plus 2 full N=16384, T=1000 checks: PASS
* master seed 9286455818013876410 (OS entropy), build_id db38254562953dee…
* candidate wall_ms: 479.271 482.375 479.470 479.205 479.219 508.624 479.151
* **median 479.271 ms → 559.96 GCell/s**; naive fp64 reference 3335.42 ms; speedup 6.959
* A100-SXM4-40GB → exploratory.

So the existing kernel passes the hardened evaluator unchanged: no validation failures.

## 2. Versions tried in this session

Full-A100 timing runs use `--no-small --no-full-check --runs 7` (labelled PARTIAL). All 7
measured outputs and 2 warmup outputs are still validated against the naive reference.
The master seed of every run is in the log.

| version | change | MIG N=8192 T=240 GCell/s | full A100 40GB median (ms), same-job baseline | Δ vs baseline |
|---|---|---|---|---|
| baseline | streaming-tb v9 | 73.86 | — | — |
| nb2 | v10: pair named barriers | 74.44 (+all small checks PASS) | 477.62 vs 481.07 / 479.00 (job 24364060) | −0.5 … −0.7% |
| nb2_ms16 | v10 + v11 MINSTEAL=16 | — | 474.76 vs 481.07 / 479.00 (24364060) | −0.9 … −1.3% |
|  |  |  | 482.93 vs 486.63 (24365500) | −0.8% |
|  |  |  | 479.79 vs 492.10 (24365568) | −2.5% |
|  |  |  | 480.04 vs 487.59 (24365578) | −1.6% |
| ms16 | v11 only | — | 485.27 vs 486.63 (24365500); 495.92 vs 487.59 (24365578) | −0.3% / +1.7% (noise) |
| k10b256 | K=10, 256 threads (less HBM traffic, 8 warps) | — | 532.76 (24365500); 526.61 (24365578) | +8–9.5% |
| k12b256 | K=12, 256 threads | — | 502.74 vs 487.59 (24365578) | +3.1% |
| b192m2 | 2 blocks × 192 threads per SM (independent barriers) | — | 549.82 vs 492.10 (24365568) | +11.7% |
| b192m2_nb2 | same + pair barriers | — | 569.13 (24365568) | +15.7% |
| tb3 persistent | all passes in one cooperative kernel with per-(strip,64-row) dataflow counters | 49.7 → 66.8 → 69.7 (3 revisions) | 513.73 vs 486.63 (24365500) | +5.6% |

Raw logs: `logs/ab_<job>.out` (full A100), `logs/mig_*.out`, `logs/tb3_*`. The tb3 source is
in `attempts/persistent_multipass_tb3.cu.txt`; it is not compiled.

### Notes on the unsuccessful attempts

* **Larger K with 256 threads** (K=10: 205 regs; K=12: 239 regs; no spills). Each cuts HBM traffic
  per step by 20–33%, but 8 warps/SM hide fp64 latency worse than 12, and the column halo grows
  (2·HL/W = 3.9–4.7% vs 2.1%). On the 40GB card both were slower; K=12 is closer than K=10. An 80GB
  card has ~30% more bandwidth, which favours K=8 even more.
* **2 × 192-thread blocks per SM**: independent barriers did not make up for the doubled halo
  fraction and the uneven warp-scheduler split of two 6-warp blocks (11.7% slower).
* **Persistent multi-pass kernel (tb3).** It removes the per-pass launch gap and end-of-pass tail
  by letting a block start pass q+1 as soon as it has finished pass q. It waits only on
  per-(strip, 64-row) completion counters published by pass q (fence + atomicAdd; relaxed polling
  + fence; the producer set includes both the RAW and the ping-pong WAR neighbours). It used a
  cooperative launch, so co-residency was guaranteed and the waits could not deadlock. Its
  correctness was validated (all 1,293 checks plus 16 extra full checks at even N in
  1536…8192, T up to 1000). Speed: the first version spilled (168-reg cap; 49.7 GCell/s on MIG).
  Moving thread-0 state to shared memory removed the spills from the hot loop (66.8). Warp-parallel
  polling and coarser publishing helped further (69.7). It stayed 5–6% slower on both MIG and
  the full A100. Its fast-path SASS is the same size as v9's (230 vs 227 instructions per row).
  So the loss comes from the dataflow overhead itself: fences and polls stall warp 0 and with it
  the whole block. That overhead exceeds the tail it removes, which I estimate at ~1%.
  Abandoned.
* **Profiling** was not possible (DCGM), see above.

### Sanitizer finding with named barriers (investigated, not weakened)

On the `-DNBSYNC=2` build, compute-sanitizer memcheck and racecheck report 0 errors / 0 hazards
at N=65, T=17 and N=1537, T=17 (`logs/sanitize_24364076.out`). **synccheck reports "Barrier error
detected. Divergent thread(s) in block"** at the pair `bar.sync id, 64`. The baseline reports
0 errors. Investigation (`logs/synccheck_investigation.txt`):

* A minimal standalone kernel with the same pair-barrier pattern, correct by construction, gets
  the identical synccheck error. It has warp-uniform conditions and a thread count that is a
  multiple of 32, and every barrier id is used by exactly the two warps that pass 64 threads.
  (The source of the reproducer is quoted in the investigation log.) So synccheck flags
  count-limited named barriers that are used by a subset of the block's warps, as PTX allows.
  It does not report a divergence inside a warp.
* racecheck *does* treat the pair barriers as synchronization. The edge buffers are written
  in iteration `it` and read by the neighbour warps in `it+1`, ordered only by the pair barriers.
  racecheck reports 0 hazards there. Without valid synchronization it would report RAW/WAR
  hazards on every row.
* Every evaluator check of every build that uses the pair barriers passes. That includes the
  full 1,293-case suite and 2,000+ validated timing outputs.

Reviewers who do not accept this explanation can build with `-DNBSYNC=0`. That restores the
synccheck-clean block barrier and keeps MINSTEAL=16; it costs ~1%. The final sanitizer log of
the final binary is listed below.

## 3. What limits the kernel (measured)

Per pass (K=8 steps) the kernel moves ≈4.34 GB of HBM traffic: 2.19 GB read (2.1% halo) and
2.15 GB written. At 3.84 ms per pass that is **≈1.13 TB/s, ~73% of the 40GB card's 1.555 TB/s
peak**. That is close to what streaming kernels achieve in practice. At the same time the fp64 pipe
runs at **~77–79% of peak**: 6.5 DFMA-pipe instructions per cell, +2.1% halo, +~1% warm-up,
559 GCell/s → 3.75 T instr/s vs 108 × 1.41 GHz × 32 = 4.87 T. The fast-path SASS has 227
instructions per thread per row, 104 of them fp64. Issue slots are not the limit (3 warps ×
~123 non-fp64 instructions fit in the gaps between fp64 issues). So the kernel is co-limited by
DRAM bandwidth and fp64 throughput, and the measurements bear that out:

* Trading compute efficiency for less traffic (K=10/12, 8 warps) is slower.
* Trading traffic and halo for more barrier independence (2 × 192) is slower.
* Removing the per-pass tail with cross-pass dataflow costs more than it saves.
* The one remaining overhead that could be cut cheaply, the block-wide per-row barrier
  (~6% in the old no-barrier probe), gave ~1–1.5% back through pair barriers.

On an A100 80GB (2.04 TB/s) the memory side has more headroom, so the kernel should be more
clearly fp64-bound there and v10 (a compute-side improvement) should still apply. That is a
prediction, not a measurement.

## 4. Final measurement and stop condition

### Final build (the version left in `stencil.cu`)

* Source: `kernels/streaming-tb2/stencil.cu`, sha256 `6c18557deffe0570ceef0655826654f17aa550d43d0b1960f18218650f0d0b7e`.
  Git HEAD 98c0ae56ac41dd63ffe80bd29ca0ee08ab3cd2fb; the kernel directory was **untracked (not
  committed)** at build time, so the source hash above is the exact identification.
* build_id `86e9c7e1fc99bec4862f22b65882fc2020f36858e72eb248916b78a01f7798c0`.
  Binary sha256 `c6d874f39bc5a7cafd903674418dc466c3c721743fad331053aba37688bd5752`.
* CUDA 12.8 V12.8.93, common flags `-O3 -arch=sm_80 -std=c++17 -Iharness`, candidate-only flags: none.
* ptxas: K=8 kernel 168 registers, 0 spills (all K=1..8 instantiations spill-free), 16 barriers
  (named). `results/bench.ptxas.log`.
* Precision review of the generated code (`results/sass_opcode_histogram.txt`): field arithmetic
  is DFMA/DADD/DMUL only. There are no FFMA/FADD/FMUL, no half-precision instructions, and no
  HMMA/DMMA. The FSEL instructions are pairs of 32-bit selects on the halves of a double: the
  bit-exact pass-through for boundary points. MUFU.RCP/I2F/F2I appear only in the compiler's
  integer-division sequence for index and work-split arithmetic.
* Records: `results/bench.build.txt`, `results/bench.sha256`.

### Final complete evaluator run — exploratory, A100-SXM4-40GB

`results/a100_final_20261201_0117.out` (unfiltered). `./run.sh a100 streaming-tb2` with default
arguments: all checks, fresh OS-entropy seeds, N=16384, T=1000, 2 warmup + 7 measured pairs.

* master seed 15899455943576442151; full-check case seeds 1083049474548760170 and 5942964829646785606
  (maxerr 1.998e-15 and 2.442e-15, limit 7.105e-12); timing pair seeds are in the file.
* small/medium/structured/random checks: 1,293 PASS; full checks 2/2 PASS; all 9 timed pairs PASS.
* candidate wall_ms: 500.720 479.265 503.549 479.264 478.997 480.328 479.219
* **candidate median 479.265 ms → 559.96 GCell/s**; naive fp64 reference median 3336.30 ms
  (80.44 GCell/s); **speedup vs the naive fp64 reference 6.961** (ratio of wall-time medians).
* `OVERALL: PASS`, `OFFICIAL_RESULT: NO (exploratory run)`. Device reported
  `target_A100_80GB=NO`. **The official A100 80GB measurement is still pending.**

The separate-allocation median equals the baseline's own hardened-evaluator median (479.27 ms,
§1, also measured on a fast node). The improvement is smaller than the node-to-node noise and
only shows in same-allocation comparisons. The last one (`logs/ab_24366730.out`) alternated the
two binaries three times each in one allocation (21 measured samples each, every output validated):

| | pooled median | fast-mode median (samples < 492 ms) | min |
|---|---|---|---|
| streaming-tb (v9) | 486.97 ms | 486.67 ms (n=14) | 483.62 ms |
| streaming-tb2 (v11) | 480.86 ms | 479.45 ms (n=13) | 479.13 ms |

**Paired estimate: streaming-tb2 is 1.2–1.5% faster than streaming-tb on the 40GB A100.** This
agrees with the four earlier same-job comparisons (0.8–2.5%).

### Other validation of the final binary

* Compute Sanitizer (MIG slice), `logs/sanitize_24366674.out`. memcheck: 0 errors at N=65, T=17
  and at N=1537, T=17 (aligned strips). racecheck: 0 hazards for both. synccheck: reports
  "Divergent thread(s) in block" on the pair named barriers (640 / 544 reports). This is the known
  false positive investigated in §2 (a minimal correct reproducer triggers it identically, and
  racecheck accepts the same barriers as synchronization). It remains an open validation item for
  the evaluator owner. The `-DNBSYNC=0` build is the synccheck-clean fallback.
* Extra trusted-evaluator full checks (`--no-small --no-time`, custom shapes),
  `logs/extra_checks_24366675.out`: N/T = 1536/16, 1536/17, 1538/40, 1600/33, 2048/64, 2250/23,
  2274/24, 2280/100, 3026/18 (tiny second-to-last strips), 3000/31, 3010/48, 4096/200, 5000/57,
  6144/16, 8192/1000, 1536/1000. All 32 checks PASS.
* The v10 build (`bench_nb2`) also passed the complete 1,293-case suite on MIG
  (`logs/mig_nb2_n8192_t240.out`).

### Remaining limitations

* No A100 80GB was available. The official result is pending and must be run with
  `./run.sh a100 streaming-tb2 --official` once an 80GB card can be allocated.
* synccheck flags the named-barrier pattern (see above).
* No profiler access (DCGM). The limit analysis in §3 rests on arithmetic, SASS, and
  experiments, not on stall counters.
* The kernel source is not committed to git.

### Stop condition

**The last three attempts each improved the validated full-A100 median by less than 2%.** In fact
each was slower than the current best (nb2_ms16) in the same allocation:

1. tb3 persistent multi-pass kernel: +5.6% (513.73 vs 486.63 baseline, job 24365500)
2. b192m2 (and b192m2_nb2): +11.7% / +15.7% (549.82 / 569.13 vs 492.10 baseline, job 24365568)
3. k12b256: +3.1% (502.74 vs 487.59 baseline, job 24365578)

(The attempt before them, k10b256, was +8–9.5%. The last improving step, v11, gave about 0.5%.)
The measured limit is explained in §3: DRAM at ~73% of peak and fp64 at ~77–79% of peak, with
the cheap remaining overhead (block-wide barrier) already reduced. The 6-hour limit was **not**
reached. The session ran from 23:33:22 EST Nov 30 to **01:27 EST Dec 1, 2026 (1 h 54 min)**.

The version left in place is the fastest one that passed the trusted evaluator, not a
diagnostic probe.
