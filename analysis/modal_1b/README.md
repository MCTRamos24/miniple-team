# Modal eager/lazy bounded comparison

Status: both training arms and CPU FP32 bucket evaluations completed; $25 total
compute allocation authorized. See bucket_report.md, bucket_comparison.json,
and the eager/lazy result JSON files. The *_planned.json files retain the
original pre-run plan; measured results are in *_result.json.

Fresh scratch arms: eager and lazy PLE decay, lambda 0.1, seed 1337.
Both use 6103 updates of 163840 tokens = 999915520 tokens, retaining the
original 3B schedule. Existing 300M runs are preserved, not resumed.
Only the decay mode differs between arms. Compare frozen full-vocabulary
next-token CE at matched token positions; inspect rows_decayed_fraction.
A negligible lazy/eager difference or lazy fraction near one weakens the
proposed distinction between regularizing all rows and only updated rows.
This comparison alone does not establish improvement over decay off at 1B.

CPU-only Modal preflight: `modal run scripts/modal_1b.py --check-only`.
Launch with live output: `modal run --detach scripts/modal_1b.py`.
The local entrypoint waits and streams logs, but the cloud coordinator owns
the eager/lazy sequence. Closing the terminal after submission leaves both
arms scheduled. A local launch receipt records their persistent volume paths.
Later, list runs with `modal volume ls miniple-data /runs` and download an arm
with `modal volume get miniple-data /runs/<run_name> ./results/<run_name>`.
Arms run sequentially on one A10G, with an 8-hour function timeout per arm;
this is a technical limit, not an approved compute allocation or cost cap.
The orchestrator stops on failure, without automatically rerunning an arm.
Fresh logs, source hashes, package versions, execution time, and checkpoint
hashes are retained under miniple-data:/runs/compare_1b_<mode>_<id>.
Measured results and total attempt costs must be reconciled after execution
using templates/REPORT.md and templates/result.json.

Pre-launch local validation: starter and frozen references passed; generated commands
accepted by the actual parser and differ only in decay mode. CPU suite
completed with one module import error (missing huggingface_hub in the local
Python environment); decay, training/resume and parameter checks passed.
No remote preflight or GPU job executed during preparation. The later training
and evaluation are recorded in training_summary.json and the result files.

Commit-time verification: all 108 CPU tests passed using the existing .venv
packages with the system interpreter (PyTorch 2.15.0):
`PYTHONPATH="$PWD/.venv/lib/python3.13/site-packages" python3 -m unittest discover -s tests -v`.
This avoids spaces in the interpreter path used by launcher test fixtures.
The system environment alone lacks huggingface_hub; invoking the .venv
interpreter directly makes those fixture shebangs fail on the spaced path.
Starter, frozen references, JSON parsing, matched run configuration and
bucket-total consistency checks also passed. This test environment is
distinct from the PyTorch 2.9.1 CPU environment used for the reported CE.

## Decay-off control arm (prepared, NOT launched)

`scripts/modal_1b.py` accepts `--modes` (comma-separated, from `eager`, `lazy`, `off`; default
`eager,lazy`, unchanged). The `off` arm is the same bounded 1B scratch run (seed 1337, 6103 steps,
999,915,520 tokens, same save/eval intervals) with `--ple-decay off`; `tests/test_modal_1b_args.py`
checks the three arms' `train.py` argv differ only in the `--ple-decay` value and parse with
`train.parse_args`. Per-arm launch (Member 1; this spends the Modal allocation, so confirm the
remaining budget first — the existing $25 covered the eager/lazy pair only):

Steps:

1. Run the CPU preflight first: `modal run scripts/modal_1b.py --check-only`
2. Confirm the remaining budget with the team
3. Launch the off arm (command below)
4. Record the run in `runs.md`

```bash
modal run --detach scripts/modal_1b.py --modes off
```

The receipt is `analysis/modal_1b/launch_<id>.json`. Record the attempt (command, commit, seed,
tokens, measured GPU-h, result, and failed/interrupted attempts too) in `runs.md`, and fill
`templates/REPORT.md` / `templates/result.json`. Compare off vs eager vs lazy at matched tokens
with `scripts/evaluate_bucket_ce.py` and `scripts/compare_bucket_ce.py`
(validation-set uncertainty only, not seed variability).
