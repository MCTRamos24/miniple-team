# Oral/demo and RTX 3090 checklist

## Functional demo

`scripts/demo_cpu.py` is a short, greedy, CPU-only continuation demo. It uses
PyTorch SDPA, the frozen tokenizer and a SHA256-verified self-produced checkpoint;
no CUDA, new training, external model or network request is needed.

```bash
python3 scripts/demo_cpu.py \
  --checkpoint runs/eval_1b/eager/latest.pt \
  --checkpoint-sha256 c118235649c6c2e4b4aa68d8bf8894905b5ec8e0cd56cebffbd82a8a3b0a7731 \
  --prompt 'The purpose of this experiment is to' --max-new-tokens 16
```

Run in the existing project environment. On this checkout's spaced path, the
verified command used `PYTHONPATH="$PWD/.venv/lib/python3.13/site-packages" python3`.
The measured smoke output is `analysis/modal_1b/demo_eager_cpu.json` (2026-12-08,
PyTorch 2.15.0, CPU FP32). Greedy output may differ with numerical backends.
This base language model completes text; it is not instruction-tuned. Do not
present a selected example as benchmark evidence. Generation timing excludes
loading and tokenization and is not an end-to-end speed claim.

The existing `scripts/generate.py` is the CUDA/FlashAttention demo with KV cache.
It has not been exercised on an allocated RTX 3090 in this session. Rehearse
that exact hardware/software path before presenting it; do not silently replace
it with the CPU smoke result.

## Team decisions that remain human tasks

- Confirm who presents implementation, experiment execution and independent
  evaluation. The repository records contributions; it cannot assign speaking
  roles or certify that a rehearsal occurred.
- Ask for peer review of the figure/ledger corrections. A merged PR cannot be
  retroactively described as independently reviewed. GitHub PR #11/#12 status
  has not been changed by this work.
- Confirm presentation/report deadlines with the instructor. The screenshot
  lists 18/12 for oral and 29/12 for report; these are not inferred compute grants.
- Rehearse a saved fallback demo and the explanation of CE, frequency buckets,
  paired bootstrap and why a small one-seed difference is inconclusive.

## Before the RTX 3090 run

No RTX 3090 allocation has been supplied and no 3090 job has been launched.
Obtain the machine/access route, one assigned GPU, available GPU-hours and
allowed run window. Check existing GPU jobs; never stop another user's process.
Follow SETUP.md in the existing environment, run starter/CPU tests/reference
checks, prepare canonical data and verify every training stream hash. Record
actual GPU UUID, driver, package versions, precision, compiler-cache state and
source revision/diff. Use a fresh run directory and preserve locks/resume checks.

Use the existing launcher; it accepts resume options only. Choose the token
budget before running. For a bounded 1B confirmation with the original 3B schedule:

```bash
GPU_ID=0 OUT_DIR=runs/3090_off_1b_1337 SEED=1337 PLE_DECAY=off STOP_AFTER_STEPS=6103 bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/3090_eager_1b_1337 SEED=1337 PLE_DECAY=eager PLE_WEIGHT_DECAY=0.1 STOP_AFTER_STEPS=6103 bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/3090_lazy_1b_1337 SEED=1337 PLE_DECAY=lazy PLE_WEIGHT_DECAY=0.1 STOP_AFTER_STEPS=6103 bash scripts/train.sh
```

These are sequential commands to execute only after allocation; they are not
background submissions or authorization to consume three runs now. For full
Track A, unset STOP_AFTER_STEPS and use the exact 2,999,910,400-token endpoint.
The supplied 3B quality control is eligible only under PROTOCOL.md's parity
conditions; a new matched reference is needed for an end-to-end speed claim
unless every documented timing condition matches. Modal A10 results do not
supply a 3090 timing reference.

If budget allows replication, repeat the matched comparison on the same 3090
software stack with seed 1338 (and ideally 1339), fixing everything else.
Prefer replication of a predeclared off/eager comparison to adding many tuned
variants. Two seeds remain a small sample. Do not substitute an A10 seed for
a matched 3090 replicate. Retain all seeds and failed attempts; do not select
a favourable seed or change the frozen evaluator after seeing the results.
