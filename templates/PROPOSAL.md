# Experiment proposal

> **Draft, 27/11/2026.** Items marked **[TEAM DECISION]** are not settled yet and must be agreed before this file is final. Numbers come from the repository at `main` (`214b573`, which includes `ple-decay` @ `b907bf2`, independent M3 acceptance tests @ `5cdd454`, launcher `SEED` override, and optional `--ple-token-counts`) and from `baselines/3b/`.

- **Team / authors:** Member 1 (data and runs), Member 2 (model and implementation), Member 3 (verification and analysis).
- **Primary track:** A (fixed budget: equal parameters, equal tokens, lower final validation CE).
- **One-sentence research question:** Does decoupled weight decay on the static per-layer embedding table (`ple_embedding.weight`), which the baseline leaves undecayed while its contextual counterpart is decayed, change the frozen validation CE at exactly 2,999,910,400 training tokens?

- **Hypothesis and mechanism:**
  - Each layer's PLE input is `ple_norm((s + c)/√2)`.
    - `s` is a row of the static table. It sits in the AdamW group with weight decay 0.0.
    - `c = ple_context_proj(ple_context_norm(token_emb))` is the contextual part. Its projection sits in the Muon group with weight decay 0.1.
  - A weights-only measurement on the supplied 3B checkpoint (P2, `analysis/p2_*.json`) gives:

    | Measurement | Init (seed 1337) | Final baseline | Change |
    |---|---:|---:|---:|
    | RMS of `s` | 0.0200 | 0.1068 | ×5.34 |
    | RMS of `c` | 0.5046 | 0.5428 | ×1.08 |
    | Median ‖s‖/‖c‖ | 0.0396 | 0.1876 | ×4.73 |
    | p90 ‖s‖/‖c‖ | 0.0466 | 0.4882 | ×10.48 |
    | Median ‖s‖/‖c‖, layer 0 | 0.0399 | 0.1084 | ×2.72 |
    | Median ‖s‖/‖c‖, layer 17 | 0.0397 | 0.5679 | ×14.31 |

    | Measurement | Init (seed 1337) | Final baseline | Change |
    |---|---:|---:|---:|
    | RMS of `s` | 0.0200 | 0.1068 | ×5.34 |
    | RMS of `c` | 0.5046 | 0.5428 | ×1.08 |
    | Median ‖s‖/‖c‖ | 0.0396 | 0.1876 | ×4.73 |
    | p90 ‖s‖/‖c‖ | 0.0466 | 0.4882 | ×10.48 |
    | Median ‖s‖/‖c‖, layer 0 | 0.0399 | 0.1084 | ×2.72 |
    | Median ‖s‖/‖c‖, layer 17 | 0.0397 | 0.5679 | ×14.31 |
    | Median ‖s‖/‖c‖, rare (≤ 10,472; 10,792 tokens) | 0.0396 | 0.1573 | ×3.97 |
    | Median ‖s‖/‖c‖, medium (10,473–28,619; 11,116 tokens) | 0.0396 | 0.1909 | ×4.82 |
    | Median ‖s‖/‖c‖, frequent (> 28,619; 10,791 tokens) | 0.0396 | 0.2134 | ×5.39 |

    Frequency buckets are tertiles over the 32,699 tokens observed in the exact 2,999,910,400-token 3B corpus (`analysis/token_counts_3b.npy`; 69 unseen tokens; cutoffs 10,472 and 28,619; `analysis/p2_*_buckets.json`). Static growth increases monotonically with token frequency, confirming that any difference between `eager` and `lazy` will be concentrated in the lower tail of the `rare` bucket and the 69 unseen tokens.
    
    The static part therefore does **not** dominate, contrary to our original wording of H1. It grows far more than the contextual part, and most of all in the deepest layers.
  - This growth admits two opposite readings, so we register a **two-sided** prediction:
    - **H1 (regularisation):** the undecayed table drifts without a counterweight. Decaying it with λ = 0.1, the same coefficient its contextual counterpart already receives, rebalances the two parts and **lowers** CE.
    - **H2 (useful capacity):** the growth is learned token-identity signal, which the model chose to amplify in deep layers. Decaying it removes useful information and **raises** CE.
  - Either outcome above the noise is informative. An effect within the noise is reported as inconclusive. **[TEAM DECISION: confirm this two-sided H1/H2 framing, or switch to the backup hypothesis.]**

- **Primary metric and exact success criterion:**
  - The metric is full-vocabulary next-token CE in nats on the frozen 128 × 2048 validation targets. It is measured with `scripts/evaluate_loss.py` (BF16, batch 20) on the final checkpoint after exactly 18,310 updates.
  - Definitions:
    - Δₛ = CE(control, s) − CE(candidate, s), so a positive Δ means the candidate is better.
    - σ_run = |CE(control, 1337) − CE(control, 1338)|.
  - Outcomes:
    - **H1 supported** if Δ₁₃₃₇ > σ_run **and** Δ₁₃₃₇ ≥ δ_min **and** Δ₁₃₃₈ > 0.
    - **H2 supported** if −Δ₁₃₃₇ > σ_run **and** −Δ₁₃₃₇ ≥ δ_min **and** Δ₁₃₃₈ < 0.
    - Anything else is **inconclusive**.
  - δ_min = 0.005 nats **[TEAM DECISION]**.
  - With two seeds this is a coarse comparison, not a significance test, and it is labelled as such. The Track A target 3.0082439556717873 is reported as reached or not reached for every run.

- **Control and treatment:**

  | Configuration | Decay on `ple_embedding.weight` | Role |
  |---|---|---|
  | Control | none (`PLE_DECAY` unset) | reference |
  | Candidate | eager: every row × (1 − η_t·λ) after each optimizer step, λ = 0.1 | tests H1/H2 |
  | Ablation | lazy: the same, only on rows with a non-zero accumulated gradient in that step | tests the mechanism (P4/P5 in the strategy) |

  - The decay uses the AdamW group's scheduled LR η_t. It is applied after `scaler.step`/`scaler.update` and before `zero_grad`.
  - Everything else is fixed: model, parameter count, optimizer groups and hyper-parameters, LR schedule, data bytes and order, mixture, batch 163,840 tokens (20 × 4 × 2048), sampled-softmax schedule, compile flags, validation and benchmarks.
  - λ = 0.1 is fixed in advance and not tuned (see the stopping conditions).

- **Parameters:**
  - 146,496,016 total, trainable and active per token; 0 auxiliary; deployed model identical. The treatment adds no parameter or optimizer state.
  - Expected peak VRAM is about 19.25 GiB allocated, the baseline's logged peak in `baselines/3b/train.log`. Eager is an in-place multiply. Lazy adds a 32,768-element mask and scale vector, plus one device synchronisation per step. Member 1 measures this in the smoke run.

- **Starting seed or checkpoint:**
  - Random initialisation, seed 1337. Seed 1338 is used for the repeat pair.
  - No inherited training.
  - The supplied control checkpoint `baselines/3b/final_l3_mix.pt` has SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`. It is used only as the seed-1337 control, and only once the parity checks below pass.

- **Data:**
  - The corpus is reconstructed with the pinned `prepare_data.py` into `data/ultrafineweb_3b/`.
  - It is used **only** if all four training streams match `baselines/3b/data.sha256`:
    - `stage1_l2.bin`: `9f00d14a…`
    - `decay_l2.bin`: `138786ab…`
    - `decay_l3_qa.bin`: `1c50faae…`
    - `decay_l3_style.bin`: `4781f76e…`
  - The tokenizer (SHA256 `78025606…`) and validation file (SHA256 `cd9b0e5c…`) are frozen.
  - The mixture and source order are unchanged. No repeated exposures beyond the baseline's.
  - If any hash differs, we train our own seed-1337 control on our corpus.

- **Training token budget, evaluation grid, learning-rate schedule:**
  - Exactly 2,999,910,400 tokens = 18,310 updates × 163,840 tokens.
  - Validation every 250 updates (40,960,000 tokens) and at the final update. Each validation also logs a `ple_diagnostics` event.
  - The schedule is unchanged:
    - 10M-token warmup;
    - stable phase to update 12,817 (mixture change at update 9,155);
    - linear decay to 0 over 5,493 updates.
  - The summed AdamW LR is ≈ 9.32 over the run, so with λ = 0.1 a row that never receives a gradient ends at e^(−0.932) ≈ 39% of its norm.

- **GPU and compute:**
  - Hardware: 1 × RTX 3090 (24 GB) per run. Every run's GPU, driver, host and package versions are logged.
  - One full run takes ≈ 10.6 h; the baseline took 38,089 s.
  - Planned total ≈ 70 GPU-hours:
    - 4 full runs ≈ 42 h;
    - reproduction pilot ≈ 1.2 h;
    - corpus preparation ≈ 3 h;
    - benchmarks, setup and debugging ≈ 12 h;
    - one spare run ≈ 11 h.
  - About $25 at $0.30/h, with a spending cap of $40 **[TEAM DECISION if exceeded]**.

- **Pilot, correctness check, and ablation:**
  - **Correctness:** 102 CPU tests pass, `check_starter.py` passes, and the frozen references verify. The 102 are 82 written by the implementer, 14 independent acceptance tests by Member 3 (`tests/test_m3_ple_acceptance.py`) and 6 for the launcher `SEED` and `--ple-token-counts`. They cover:
    - unchanged optimizer groups and parameter count;
    - only the PLE table touched;
    - flag-off runs bit-identical to the unmodified loop over 50 steps;
    - eager and lazy decay exact, including the lazy mask over all 4 microbatches;
    - resume rules, and bit-identical continuation after a resume;
    - diagnostics that do not change the model.
  - **Still to run on the 3090:**
    - flag-off identical to unmodified `9d61d15` over 50 steps;
    - token/s within 5% of off;
    - peak memory below 24 GB;
    - `evaluate_loss.py` on the supplied checkpoint = 3.0082440 ± 0.001.
  - **Pilots:** the first 2,000 updates (327,680,000 tokens) of control 1338 and candidate eager 1337, later resumed to full length. Also the first 2,000 updates of a control at seed 1337, compared with `baselines/3b/metrics.jsonl` (reproduction check).
    - A pilot sees only ≈ 13% of the summed LR, so the decay has shrunk an untouched row by only ≈ 11%.
    - Pilots therefore exclude broken configurations. They do not test H1/H2.
  - **Ablation:** lazy, seed 1337, full length.
  - **Manipulation check:** the candidate's final `ratio_median` must be clearly below the control's (0.1876). If it is not, the treatment did not act and the run is uninformative about H1/H2.
  - **Mechanism check:** `rows_decayed_fraction` is logged for lazy. If it is close to 1, lazy cannot separate the two mechanisms, and we say so.

- **Stopping conditions and target-checkpoint saving:**
  - Go/no-go on 1/12. All of these must hold before any full run:
    1. all tests pass;
    2. the 2,000-update reproduction matches `metrics.jsonl` within the 1337/1338 control gap at the same step;
    3. at 2,000 updates the candidate is not worse than the control by more than that gap;
    4. peak memory < 24 GB and token/s within 5% of off.
  - If a criterion fails: fix and re-pilot by 4/12. After a second failure, switch to the backup hypothesis.
  - A full run is stopped and recorded as failed on NaN or a non-finite gradient; the trainer already raises on this.
  - No λ sweep, and no decision is based on the full-length validation curve before the final evaluation.
  - Saved checkpoints:
    - a copy of `latest.pt` at update 2,000, for resuming the pilots;
    - `mix_start.pt`, `stage1_end.pt` and the exact-budget `final_l3_mix.pt` (submitted for Track A), with SHA256.

- **Final evaluation / untouched test plan:**
  - Frozen CE on every final checkpoint.
  - The four zero-shot benchmarks without `--limit` (`scripts/evaluate.py`). Raw and normalised accuracy are reported with their standard errors. The supplied baseline scores:
    - HellaSwag acc_norm 0.3260;
    - PIQA acc 0.6485;
    - ARC-Easy acc 0.5463;
    - ARC-Challenge acc_norm 0.2637.
  - Per-layer and per-frequency-bucket `ratio_median`, from both the training logs and offline checkpoints.
  - Bootstrap interval over the 128 validation sequences, reported separately from σ_run.
  - All claims are labelled as development-set results until the instructor's held-out test set is available; it will then be evaluated once per final checkpoint.

- **Primary references and code revisions:**
  - Starter code `spindro/miniple-challenge` @ `9d61d15`.
  - Treatment code `MCTRamos24/miniple-team` @ `214b573` (`ple-decay` @ `b907bf2`, M3 acceptance tests @ `5cdd454`, post-review updates @ `50b64c0`).
  - I. Loshchilov and F. Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019, for decoupled decay. Our manual decay is applied after the adaptive step, unlike PyTorch's `AdamW`, which applies it before. The two differ at order η²λ; this is documented in the report.
  - K. Jordan et al., *Muon: An optimizer for hidden layers in neural networks* (2024 blog post), for the Muon group in `muon.py`.

- **Known risks or uncertainties:**
  1. The effect may be smaller than seed noise, which a single table's decay makes plausible. That gives an inconclusive result, reported as such.
  2. The seed-1337 pair crosses machines (supplied control vs our candidate), so Δ₁₃₃₇ includes hardware and software differences. Δ₁₃₃₈ is the clean same-machine comparison. Changing the seed only changes the initial weights: the data order is sequential, because the loaders' RNG is used only when a file wraps around, which the budget never reaches. So σ_run measures initialisation variance, not data-order variance.
  3. Pilots cannot see the mixture change (1.5B tokens) or the LR decay (2.1B tokens).
  4. Lazy may decay almost every row each step, since 163,840 tokens per step cover much of the vocabulary. The ablation would then be weak.
  5. λ is not tuned, so other values are out of scope.
  6. CPU tests ran on PyTorch 2.8.0 (Member 2) and 2.15.0 (Member 3). The GPU recipe uses 2.8.0, and any comparison against the initial weights needs the run's version.
  7. CE per frequency bucket on the validation set (strategy P3) needs an offline evaluation script that does not exist yet.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control (supplied) | none | 1337 | 2,999,910,400 | 10.58 (instructor's) | CE 3.0082440, supplied, not run by us; usable only after data-hash parity | Member 1: verify the 4 SHA256s |
| control repro pilot | none | 1337 | 327,680,000 | ≈ 1.2 (est.) | planned | matches `metrics.jsonl`? (go/no-go 2) |
| control pilot → full | none | 1338 | 327,680,000 → 2,999,910,400 | ≈ 10.6 (est.) | planned | σ_run |
| candidate pilot → full | eager, λ = 0.1 (H1/H2) | 1337 | 327,680,000 → 2,999,910,400 | ≈ 10.6 (est.) | planned | Δ₁₃₃₇ |
| ablation | lazy, λ = 0.1 (mechanism) | 1337 | 2,999,910,400 | ≈ 10.6 (est.) | planned | P4/P5 |
| candidate repeat | eager, λ = 0.1 | 1338 | 2,999,910,400 | ≈ 10.6 (est.) | planned | Δ₁₃₃₈ |
