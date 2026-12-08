# Bounded 1B-token PLE decay comparison

Status (2026-12-08): **off, eager and lazy training completed**. Each successful
arm starts from random initialization with seed 1337 and consumes exactly
999,915,520 targets (6103 updates x 163840). All retain the original 3B schedule
and stop before cooldown; these are diagnostic runs, not full-budget Track A.

| Arm | Final trainer BF16 diagnostic CE | Successful subprocess seconds | Run ID |
|---|---:|---:|---|
| off | 3.3279021159 | 14687.187 | compare_1b_off_eca45289b2cf |
| eager | 3.3305192590 | 15442.569 | compare_1b_eager_a0b90dc5830a |
| lazy | 3.3298200741 | 15230.682 | compare_1b_lazy_a0b90dc5830a |

Training sources, command geometry, data order and data fingerprint match.
Only the PLE-decay mode and output path differ between successful arms. The
observed trainer CE is lowest for off; no robust improvement claim is made.
Independent off CE/bucket/P2/benchmark evaluation is still pending. Existing
independent eager/lazy reports and M3 bootstrap/benchmark evidence are preserved.
All lazy-versus-eager sequence-bootstrap intervals include zero; they measure
validation sampling uncertainty, not variability across training seeds.

## Evidence and checkpoint access

- `training_summary.json`, `*_training_config.json`, `*_result.json`: measured
  endpoints, exact commands, environment and source/checkpoint hashes.
- `metrics_off_1b.jsonl`, `metrics_eager_1b.jsonl`, `metrics_lazy_1b.jsonl`: original
  full training/validation/PLE metric streams recovered from Modal.
- `off_checkpoint_verification.json`: local off SHA256, strict state-dict,
  step/seed/parameter-count and data-fingerprint checks all passed.
- `p2_eager_1b.json`, `p2_lazy_1b.json`, `MECHANISM_CHECK.md`: measured mechanism
  diagnostics; the lazy diagnostic is the original M3 artifact from commit 814d3c5.
  `recovered_artifacts.json` records its provenance and raw metric hashes.
- `bucket_report.md`, `*_bucket_ce.json`, `bootstrap_lazy_vs_eager.json` and
  `*_1b_zeroshot.json`: existing eager/lazy evaluations, with backend details.
- `*_planned.json`: historical pre-run plans, not current measured results.

Checkpoints are intentionally excluded from Git. Local locations are
`runs/eval_1b/<mode>/latest.pt`, alongside `checkpoint.sha256`. Remote locations
are `miniple-data:/runs/<run ID>/latest.pt` from the table above. For example:

```bash
mkdir -p runs/eval_1b/off
modal volume get miniple-data /runs/compare_1b_off_eca45289b2cf/latest.pt runs/eval_1b/off/latest.pt
cp analysis/modal_1b/off_checkpoint.sha256 runs/eval_1b/off/checkpoint.sha256
(cd runs/eval_1b/off && shasum -a 256 -c checkpoint.sha256)
```

Only load trusted instructor/self-produced checkpoints. Do not force-add model
weights, raw data, environments or caches to Git.

## Reproduce the figures from a clean checkout

```bash
python3 scripts/generate_plots.py
```

Only committed `analysis/` inputs are read; checkpoints, ignored `runs/` data
and Modal access are unnecessary. Figure 2 uses M3's scheduled validation curves and difference panel. The final
6103-update diagnostic is preserved in the raw metrics and result table; the M3
plot currently stops at the last scheduled validation (6000). Figure 3 retains
M3's percentile-interval, zero-line and practical-band legend. Its practical
band is not a statistical significance threshold.
Off metrics are available to the generator; the stored M3 figures retain their original input set. Final off weights-only P2 and benchmarks remain absent.

## Launcher and interrupted attempts

`scripts/modal_1b.py` accepts comma-separated `--modes` from eager/lazy/off;
the default remains eager,lazy. CPU-only remote preflight is
`modal run scripts/modal_1b.py --check-only`. A future authorized off submission
would use `modal run --detach scripts/modal_1b.py --modes off --budget-usd <allocation>`.
Do not rerun this just to inspect the completed result. The detached cloud
coordinator owns the sequence; the local entrypoint streams output while attached.

The eager/lazy pair had a $25 allocation. Both off attempts share a separate
$18 allocation, including the failed attempt. `--budget-usd` records authorization,
not a billing-enforced cap. An eight-hour function limit bounds ordinary runtime;
complete billing is not inferred from subprocess timers.

The first off input d5a18f3ccc3b was preempted after persisting step 2250,
368,640,000 targets, validation CE 3.5513957962. Its platform restart failed on
Volume.reload because the prior training subprocess still held dataset files open.
Evidence is preserved under `attempts/off_d5a18f3ccc3b/`; its full timer and any
unlogged tail remain unknown. The successful eca45289b2cf input started fresh,
without loading weights or optimizer state from that interrupted attempt.

The launcher now uses single-use GPU/coordinator containers, a fresh initial
mount, and cancellation cleanup that terminates/waits for only its own child
process group. Existing output directories still refuse reuse. There is no
application-error retry or automatic checkpoint resume. Modal infrastructure
preemption may still re-invoke an input even with retries=0; the output guard
prevents silently training it again in the existing directory.

Historical 300M pilots are retained in `../modal_300m/`. Their off arm replayed
at least 50 updates; they are not a clean equal-exposure or speed comparison.
`../../runs.md` indexes all recorded attempts and available segment timers.

## Verification and remaining work

Starter, frozen references, JSON/JSONL parsing and **126 CPU tests passed after selecting the M3 implementation**.
The test command in this spaced checkout uses existing .venv dependencies with
the system interpreter, avoiding fixture shebangs containing spaces:

```bash
PYTHONPATH="$PWD/.venv/lib/python3.13/site-packages" python3 -m unittest discover -s tests -v
```

Those checks used PyTorch 2.15.0, distinct from the original macOS FP32 bucket
evaluations on 2.9.1. The system interpreter alone lacks huggingface_hub; neither
that missing dependency nor fixture path failures were recorded as product passes.
Subprocess cancellation cleanup has focused checks. The four tests tied to our
discarded plotting implementation were removed; all four M3 figures are checked
by regenerating them to a temporary output directory.

See `../../docs/REPORT_1B.md` for the working report and
`../../docs/ORAL_CHECKLIST.md` for the measured CPU demo and human decisions.
Independent off evaluations, paired comparisons, team review, and a matched
RTX 3090 allocation/second seed remain pending. No new seed or 3090 job has run.

## Selection of M3 versions

The shared figure script, fig1/fig2/fig3, lazy P2 diagnostic, mechanism-check
text and eager/lazy raw metrics are retained verbatim from M3 commit 814d3c5.
Metric names follow M3's `metrics_<mode>_1b.jsonl` convention, including our new
off stream. Our alternative shared implementation and duplicate files are removed.
The mechanism-check text is M3's original snapshot: its reference to a pending
off training predates the completed control recorded in this README and REPORT_1B.md.
The selected M3 PNGs are kept as published, without replacing them with our renders;
a fresh run of the M3 script can include the now-available off trajectory.
The shared files remain in M3's original commit 814d3c5. The follow-up on the
same PR branch adds our off/recovery/pilot/demo/report work without rewriting
that commit. Main is not merged by this update; M3 source attribution is
retained in Git history and the artifact provenance.
