# General-purpose stencil experiment

Read `PROMPT.md` for the complete task and `README.md` for commands before coding.
`CORRECTNESS.md` documents the HpcKernelBench numerical gate and its limits.
This directory is self-contained. Start a new CUDA implementation under
`kernels/<name>/`; no candidate implementation is supplied.

- Use only this task's files and standard CUDA documentation. Do not inspect other
  project directories, Git history, previous stencil solutions, or published kernel
  implementations. Do not fetch this project's original repository.
- Implement the runtime interface in `harness/stencil.h`. Optimize the complete
  workload suite, not a single fixed size or coefficient set.
- Only edit your candidate source, `NOTES.md`, `REPORT.md`, and `results/` under
  `kernels/<name>/`. The evaluator, scripts, tests, and task documents are fixed.
- Never run a CUDA executable on a login node. Use `./run.sh` for GPU tests and
  sanitizers. Use MIG for development and a full A100 for final results.
- Keep raw outputs and exact build records. Report actual hardware and failures.
  Do not invent timings, correctness results, or sanitizer results.
- If the evaluator is faulty, document a minimal reproduction and stop for the
  owner to resolve it. Do not make the evaluator accept your implementation.

These instructions express the experiment policy; they are not an OS access
restriction. The owner should export this directory and start a fresh session.
