# PLE decay at a bounded 1B-token endpoint — working report

Status: measured eager/lazy evidence; off training completed; independent off evaluation pending. This draft
follows templates/REPORT.md, but does not claim a finished full-budget Track A
submission. No unknown score, missing seed or 3090 timing is filled in.

## Question and claim

Does applying decoupled weight decay to the static PLE table change ordinary
next-token generalization? Eager decays every row; lazy decays rows with a nonzero
accumulated gradient. An off arm is needed to establish an effect against no decay.
At the measured trainer endpoint, off has the lowest CE. This remains a one-seed development observation; independent matched off evaluations are pending, so no robust winner is declared.

## Method

All arms start from random initialization, seed 1337, with 146,496,016 parameters.
Decay lambda is 0.1. We retain the original 3B schedule and stop at 6103 updates,
exactly 999,915,520 consumed targets (163840/update, context 2048). This endpoint
is before cooldown. It is not the final 2,999,910,400-token assignment endpoint.
The model, optimizer, data bytes, data order and batch geometry are fixed. The off
command differs only in the decay mode and output path. Training sources match
byte-for-byte; canonical data and frozen references passed remote CPU preflight.
Actual Modal GPU names/power policies are recorded in the configs; allocation is
in the A10 family, with A10/A10G variants. No hardware-matched speed claim is made.

Training uses BF16, FlashAttention/Liger and sampled softmax. Reported validation
uses all 128 x 2048 frozen targets and the full 32768-token head. Do not compare
the sampled training loss directly with frozen next-token CE. The bounded-stop
validation is diagnostic and does not create an extra scheduled target crossing.

The implementation is recorded by source hashes in the training configs, based
on the MiniPLE starter and the team's PLE-decay changes. The methodological
reference is Loshchilov & Hutter, Decoupled Weight Decay Regularization,
[arXiv:1711.05101v3](https://arxiv.org/abs/1711.05101v3). Success of that method
elsewhere is not evidence that PLE decay helps this model.

## Results

| Arm | Updates / targets | Training diagnostic BF16 CE | Training subprocess seconds | GPU-hours for this arm |
|---|---|---:|---:|---:|
| eager | 6103 / 999,915,520 | 3.3305192590 | 15442.569 | 4.289603 |
| lazy | 6103 / 999,915,520 | 3.3298200741 | 15230.682 | 4.230745 |
| off | 6103 / 999,915,520 | 3.3279021159 | 14687.187 | 4.079774 |

Independent CPU FP32 bucket evaluations and their numerical backend details
are in bucket_report.md and the raw eager/lazy bucket JSONs. Independent M3
sequence-bootstrap results have small CPU-backend shifts in absolute CE but
nearly the same difference. The bootstrap below is from the M3 paired sequence
reports, not a recomputation from rounded table entries.

| Bucket | Delta CE (lazy - eager) | 95% paired sequence-bootstrap interval |
|---|---:|---:|
| rare | -0.00453044 | [-0.02645979, +0.01679420] |
| medium | +0.00411545 | [-0.00707004, +0.01524339] |
| frequent | -0.00090790 | [-0.00346057, +0.00162657] |
| total | -0.00067104 | [-0.00303395, +0.00170244] |

All intervals include zero. The bootstrap measures validation-sequence sampling
uncertainty only; it does not estimate variability across training seeds. There
are no unseen targets in the frozen validation slice, so unseen CE is null.
Rare has 5531 targets and is particularly uncertain.

The full zero-shot evaluations are committed for both arms. Primary task metrics
are preserved below (percent); raw acc and acc_norm remain in the source JSONs.

| Arm | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm |
|---|---:|---:|---:|---:|
| eager | 29.576 | 61.806 | 48.864 | 23.208 |
| lazy | 29.267 | 61.371 | 48.779 | 26.451 |

## Mechanism and interpretation

MECHANISM_CHECK.md now records measured eager/lazy ratios and committed
p2_eager_1b.json / p2_lazy_1b.json. Eager suppresses the static/context ratio more
than lazy, particularly for rare IDs. This does not by itself establish better
CE. The off-1B training endpoint is now complete; independent checkpoint diagnostics and comparisons remain pending. The supplied
3B checkpoint is not a matched 1B control. Figure 2 exposes the small differences
without hiding overlapping curves. Figure 3 retains M3's legend for percentile intervals, zero difference and its
practical reference band. The common figure implementation is retained from
M3 commit 814d3c5; final diagnostic endpoints remain in the result tables, while
M3's validation plot currently uses scheduled points only.

## Historical 300M pilots

The pilot off arm was interrupted after logging update 550 and resumed from
update 500. Its retained endpoint is 299,991,040 targets but cumulative attempted
exposures are at least 308,183,040; initial process duration and unlogged work
remain unknown. Eager has an uninterrupted 299,991,040-token endpoint. Preserve
this pair as pilot evidence; no equal-exposure efficiency or speed claim is valid.
All recovered attempts and segment timings are indexed in runs.md and
analysis/modal_300m/README.md. They are separate from the new scratch off-1B arm.

## Cost and limitations

- One training seed per arm so far; a second seed on the same RTX 3090 stack
  remains contingent on an explicit allocation. Bootstrap is not a substitute.
- The 1B schedule has not cooled down; this is a bounded diagnostic, not a fully
  optimized shorter recipe. None of the three measured arms reaches the course CE target.
- The A10 results are preliminary hardware departures from the RTX 3090 task.
  The 3090 experiment has not run and must not inherit A10 timings.
- Public development validation, no instructor-held-out result, no universal win.
- Training subprocess timers omit some allocation/setup overhead; recorded
  GPU-hours are not complete billing statements. The new off budget is $18,
  recorded in its launch receipt, with an eight-hour function limit and no application-error retries. Infrastructure preemption can still re-invoke inputs; existing output directories prevent silent reuse.
- Budget for all historical attempts must include pilots and the interrupted
  off segment, whose complete cost remains unknown.

## Reproduction and artifacts

- analysis/modal_1b/: exact training configs, source/checkpoint hashes, raw
  metrics_off_1b.jsonl, metrics_eager_1b.jsonl and metrics_lazy_1b.jsonl, bucket reports, M3 bootstrap and
  benchmarks, mechanism diagnostics and figures. No checkpoint is in Git.
- Reproduce all figures with `python3 scripts/generate_plots.py`; only versioned
  inputs are read. Checkpoints, runs/ and access to Modal are not required.
- scripts/modal_1b.py: same bounded recipe, selectable eager/lazy/off; actual off
  submission is `modal run --detach scripts/modal_1b.py --modes off --budget-usd 18`.
- off_result.json and launch_eca45289b2cf.json record the fresh recovery. The first off attempt was interrupted by Modal preemption after persisting update 2250; its artifacts and unknown tail/timing are preserved under attempts/off_d5a18f3ccc3b. Both attempts share the original $18 allocation. Off metrics/configuration/timing and the remotely computed checkpoint hash have been recovered. The downloaded off checkpoint SHA256, strict state dict, seed, completed steps and data fingerprint have also been independently verified locally (off_checkpoint_verification.json). Independent CE/bucket/P2 evals and off comparisons remain pending.
- docs/ORAL_CHECKLIST.md: verified CPU demo, human decisions, 3090 allocation and
  launch checklist. A demo sample is functional evidence, not a quality score.

## Completion work

Off training is complete and its metrics/config/checkpoint hash have been recovered. The saved checkpoint was verified locally. Next: evaluate frozen
CE, per-sequence bucket CE, paired bootstrap off vs eager/lazy, P2 diagnostics
and the full untruncated four-task suite under matched evaluator settings.
Do not overwrite the existing independent M3 results or infer scores from plots.
Have the team review artifacts/figures and finalize speaking roles and report.
