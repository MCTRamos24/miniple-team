# Run and verification log

One row per attempt, including interrupted smoke runs and failed pilots (strategy §18, docs/PROTOCOL.md).
GPU-hours are measured, never estimated. Hashes: training data per `baselines/3b/data.sha256`; checkpoints with `sha256sum`.

| Date | Who | What | Command | Commit | Host / env | Seed | Updates / tokens | Duration | GPU-h | Result |
|---|---|---|---|---|---|---:|---|---|---:|---|
| 2026-11-24 | M2 | P2 on supplied 3B checkpoint | `python scripts/ple_diagnostics.py --checkpoint baselines/3b/final_l3_mix.pt --out analysis/p2_baseline.json` | f7c0e99 | WSL2 Ubuntu 24.04, PyTorch 2.8.0+cpu | — | — (weights only) | not timed | 0 | ratio_median 0.1876; static_rms 0.1068, context_rms 0.5428 |
| 2026-11-24 | M2 | P2 at initialisation | `python scripts/ple_diagnostics.py --fresh-init --out analysis/p2_init.json` | da855a3 | WSL2 Ubuntu 24.04, PyTorch 2.8.0+cpu | 1337 | step 0 | not timed | 0 | ratio_median 0.0396; static_rms 0.0200, context_rms 0.5046 |
| 2026-11-25 | M2 | CPU correctness suite (implementer) | `python3 scripts/check_starter.py && python -m unittest discover -s tests` | b907bf2 | WSL2 Ubuntu 24.04, PyTorch 2.8.0+cpu | — | — | not timed | 0 | PASS; 82 OK |
| 2026-11-26 | M3 | Independent acceptance tests + code review | `python3 scripts/verify_artifacts.py --checkpoints none && python3 scripts/check_starter.py && python -m unittest discover -s tests` | 5cdd454 | WSL2 Ubuntu 24.04, Python 3.12.3, PyTorch 2.15.0+cpu | — | — | not timed | 0 | PASS; 96 OK (82 + 14) |
| 2026-11-27 | M2 | CPU suite after SEED and --ple-token-counts | `python3 scripts/check_starter.py && python -m unittest discover -s tests` | 3fc5d6d | WSL2 Ubuntu 24.04, PyTorch 2.8.0+cpu | — | — | not timed | 0 | PASS; 102 OK |
| 2026-11-27 | M3 | Independent P2 verification on 3B checkpoint + full CPU suite | `python3 scripts/verify_artifacts.py --checkpoints 3b && python3 scripts/ple_diagnostics.py --checkpoint baselines/3b/final_l3_mix.pt --out /tmp/m3_p2_baseline.json && python -m unittest discover -s tests` | 214b573 | WSL2 Ubuntu 24.04, Python 3.12.3, PyTorch 2.15.0+cpu | – | – | not timed | 0 | PASS (3B SHA256 + P2 exact match + 102 OK) |