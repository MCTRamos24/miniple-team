# Modal eager PLE pilot — 2026-11-28

- Purpose: check that the baseline-size scratch model trains on a single Modal A10G with eager PLE decay; this is not a quality comparison.
- Source: local checkout at `fbc2524`; the pilot wrapper `scripts/modal_pilot.py` was untracked. The trainer and model were copied from the local checkout. `.gitignore` and `scripts/modal_verify.py` were staged.
- Command: `modal run scripts/modal_pilot.py --mode eager`.
- Initialization: random, seed 1337. PLE eager decay, coefficient 0.1. Baseline effective batch 163,840 tokens, context 2048, BF16, FlashAttention, sampled softmax, max-autotune compilation. Scheduled full budget 2,999,910,400 tokens; pilot forcibly stopped after 600 seconds.
- Data: Modal Volume `miniple-data`, `/ultrafineweb_3b`. The preceding CPU validation verified frozen references, prepared metadata and all six canonical SHA256s. No pretrained checkpoint loaded.
- Resources: one NVIDIA A10G, 4 CPU cores, 16 GiB host RAM; 600.3 seconds for the training subprocess (approximately 0.167 GPU-hours). The user reported a Modal cost of $0.29; the charge breakdown and build costs were not independently verified.
- Result: at least 24 complete logged optimizer updates (3,932,160 tokens). Updates 2–24 reported approximately 71,000–72,300 tokens/s and peak allocated GPU memory 19.16 GiB. First update included compilation. A partial step-25 line was printed at termination, so it is not counted as a completed logged update.
- The displayed training loss is sampled-softmax loss, not frozen full-vocabulary validation CE. No scheduled validation, benchmark, final checkpoint or quality score was produced.
- Several Triton autotuning candidates exceeded a hardware resource limit and were skipped; subsequent optimizer steps completed. Logs and configuration: Modal Volume `/runs/pilot_eager_eca4b3b4eab7`; app `ap-wLLNJBGS2FUMCedHVpmqDX`.
- Decision: compatibility pilot supports proceeding to plan an experiment, not a claim of quality or full-run cost. The course protocol requires an RTX 3090, so A10G results need instructor acceptance for official use. Check Modal billing and agree the next compute allocation before a longer run.
