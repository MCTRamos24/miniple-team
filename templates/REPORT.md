# Selective decoupled weight decay on the static PLE table (Track A)

> **Report draft, 10/12/2026.** Every number below is read from a committed file under `analysis/` or `runs.md`; nothing is estimated.
> - Method and Reproduction (the implementation part) were drafted by Member 2 before the runs; the results sections were filled after them.
> - The experiment actually run is a **bounded 1B-token comparison** (off / eager / lazy, one seed each), not the full-budget two-seed plan of `templates/PROPOSAL.md`. The differences are listed under "Deviations from the proposal".
> - Code references are to `MCTRamos24/miniple-team` `main`. The treatment is `b907bf2`, Member 3's independent tests `5cdd454`, the bucket-CE evaluator `9d3732a` (PR #6), the 1B arms and their evaluation PRs #8–#13 (merge `66c866f`), and the 600M campaign `ae6025f`.
> - Longer working notes for the 1B comparison are in `docs/REPORT_1B.md`.
> - Full-budget 3B runs (added 22–23/12, `effad61`, PR #15 merge `1bb11e2`): all four decay arms end within +0.0009 to +0.0039 nats of the 3B baseline (`analysis/vast_3090_3b/summary.json`, `uncertainty_3b.json`). One seed per arm; the `off` control is the supplied assignment run, not a matched retrain.

## Question and claim

- **Track A**, random initialisation. The assignment budget is 2,999,910,400 tokens. The main comparison below (off / eager / lazy, λ = 0.1) stops at **999,915,520 tokens** (6,103 updates of the unchanged 3B schedule, before the LR cooldown), because the full budget did not fit the compute we had at that time. Four full-budget 3B decay runs (lazy and eager, λ = 0.05 and 0.1) were added later on a rented RTX 3090; they are compared with the supplied 3B baseline as `off` and reported in `analysis/vast_3090_3b/README.md`.
- **Question.** The baseline puts no weight decay on the static PLE table. Does decoupled decay on that table change next-token generalisation?
- **Hypotheses (two-sided, stated before training in `templates/PROPOSAL.md`).** H1: decay lowers CE (regularisation). H2: decay raises CE (the table's growth is useful capacity). Treatment variants: eager (every row, every step) and lazy (only rows with a gradient).
- **Strongest supported conclusion.** The decay works mechanically: the static/contextual norm ratio falls from 0.0614 (off) to 0.0542 (lazy) and 0.0485 (eager). It does **not** change validation CE detectably. Off scores 2–3 millinats lower than both decay arms, but every total difference lies inside the margin δ_min = 0.005 nats proposed before training, and two runs of the identical off configuration differ by up to 0.005 nats. Neither H1 nor H2 is supported; under the decision rule fixed before training the outcome is **inconclusive (null at the 0.005 margin)**, for one seed at 1B tokens.
- **Target.** No run reaches the Track A target CE 3.0082439556717873 (best: off, 3.327935 at 1B tokens).

## Method

### What the baseline does

- Every layer ℓ receives a per-layer embedding (PLE) built from two parts:
  - a static row `s[v, ℓ]` of `ple_embedding.weight`, of shape 32,768 × (18 · 64);
  - a contextual row `c[v, ℓ] = ple_context_proj(ple_context_norm(token_emb[v]))[ℓ]`.
- The layer input is `ple_norm((s + c)/√2)`. Despite its name, `c` depends only on the token id, so both parts are functions of the token alone.
- The two parts sit in different optimizer groups of `MuonAdamW`:
  - `ple_context_proj` is a hidden 2-D matrix in the **Muon** group, with decoupled weight decay 0.1 (peak LR 8e-4).
  - `ple_embedding.weight` is an embedding in the auxiliary **AdamW** group, which has weight decay 0.0 for every tensor (peak LR 6e-4).
  - The gain of `ple_context_norm` is also in AdamW and is not decayed.
- So the baseline constrains the contextual part's projection but not the static table.

### Measurement that motivated the change (P2)

`scripts/ple_diagnostics.py` computes, from weights only, the ratio ‖s[v, ℓ]‖ / ‖c[v, ℓ]‖ for all 32,768 tokens and 18 layers, before the 1/√2 and before `ple_norm`.

| Measurement | Initialisation (seed 1337, step 0) | Supplied 3B baseline (after 18,310 updates) | Ratio |
|---|---:|---:|---:|
| RMS of `s` | 0.0200 | 0.1068 | 5.34× |
| RMS of `c` | 0.5046 | 0.5428 | 1.08× |
| median ‖s‖/‖c‖ | 0.0396 | 0.1876 | 4.73× |
| p10 / p90 | 0.0337 / 0.0466 | 0.1094 / 0.4882 | |
| median, layer 0 / layer 17 | 0.0399 / 0.0397 | 0.1084 / 0.5679 | 2.72× / 14.31× |
| median ‖s‖/‖c‖, rare tokens (training count ≤ 10,472) | 0.0396 | 0.1573 | 3.97× |
| median ‖s‖/‖c‖, medium tokens (10,472 < count ≤ 28,619) | 0.0396 | 0.1909 | 4.82× |
| median ‖s‖/‖c‖, frequent tokens (count > 28,619) | 0.0396 | 0.2134 | 5.39× |

- **Frequency buckets.** Token ids are split by their count in the 2,999,910,400 training tokens (`analysis/token_counts_3b.npy`). The cutoffs are the 33rd and 67th percentiles over the seen tokens: 10,472 and 28,619. The buckets hold 10,792 / 11,116 / 10,791 token ids (rare / medium / frequent), and 69 ids never occur in training. Each bucket median is over its tokens and all 18 layers. The ratio grows in every bucket, and more for frequent tokens (×5.39) than for rare ones (×3.97). Source: `analysis/p2_init_buckets.json` and `analysis/p2_baseline_buckets.json`.
- The static part grows about five times more than the contextual part, and its relative weight increases with depth (not strictly monotonically: there is a small dip at layers 7–8).
- It does **not** dominate: the median ratio stays below 0.6 in every layer.
- The initialisation column was computed with PyTorch 2.8.0+cpu. It equals a run's true initial weights only on the same PyTorch version.

### The modification

After each optimizer update, every selected row of the static table is multiplied by (1 − η_t λ):

$$ s_r \leftarrow (1 - \eta_t \lambda)\, s_r $$

- η_t is the AdamW group's scheduled learning rate at step t.
- λ = 0.1 is the same coefficient the Muon group already applies to `ple_context_proj`.
  - The two shrink rates are not identical, because each group multiplies λ by its own learning rate: the Muon peak is 8e-4, the AdamW peak 6e-4.
  - Using AdamW's η_t keeps the decay tied to the schedule that actually moves the table.
- Rows are selected in one of two modes:
  - **eager:** all 32,768 rows at every step.
  - **lazy:** only rows whose gradient, accumulated over the 4 microbatches and already clipped, has at least one non-zero element. Adam's momentum still moves rows that had no gradient in a step; lazy is defined on the gradient, not on the movement.
- **Order relative to PyTorch's AdamW.** PyTorch's `AdamW` decays before the adaptive step:
  - PyTorch: p_{t+1} = p_t(1 − ηλ) − η u_t
  - ours: p_{t+1} = (p_t − η u_t)(1 − ηλ) = p_t(1 − ηλ) − η u_t + η² λ u_t
- The two differ by η² λ u_t. Adam's update direction u_t is normalised elementwise (|u_t| is of order 1), and η ≤ 6e-4 and λ = 0.1. The extra term is therefore at most about 3.6 × 10⁻⁸ per element per step, a factor ηλ ≤ 6 × 10⁻⁵ smaller than the adaptive step itself.
- **Strength of the decay.** Summed over the schedule (10M-token warmup, constant 6e-4 to update 12,817, then linear decay to 0 at update 18,310), the AdamW learning rate is ≈ 9.32. A row that never received a gradient would end at e^(−0.932) ≈ 39% of its norm. After the 2,000-update pilot the sum is only ≈ 1.18, about an 11% shrink.
- **Why not a third optimizer group.** `MuonAdamW` requires each parameter to be in exactly one group, and resuming checks the group structure. The table therefore stays in the AdamW group with decay 0, and the decay is applied by hand. The optimizer, its state and every other tensor are unchanged.
- **Optional `--ple-token-counts` (logging only).** With `PLE_TOKEN_COUNTS=analysis/token_counts_3b.npy`, every `ple_diagnostics` event also reports the per-bucket medians, `bucket_thresholds`, `bucket_sizes` and `unseen_tokens`. The file is validated before the model is built, and its SHA256 is written in the `start` event as `ple_token_counts_sha256` (`train.py`, only when the flag is set). It does not change training and works with any `PLE_DECAY`, including `off`.

### Controlled variables

Everything except the decay on `ple_embedding.weight` is identical to the baseline:

- the model (146,496,016 parameters, total = trainable = active, no auxiliary parameters);
- the optimizer groups and hyper-parameters (Muon 8e-4 with decay 0.1, AdamW 6e-4 with decay 0.0, β = (0.9, 0.95), gradient clip 1.0);
- the schedule;
- data bytes, order and mixture (mixture change at update 9,155);
- the batch: 163,840 tokens = 20 × 4 × 2048;
- the sampled-softmax training objective with full softmax in the decay stage;
- compile settings, BF16 precision and seeds.

Further details:

- **Seed.** A seed changes only the initial weights. The data order is sequential and the loaders' RNG is used only when a file wraps around, which does not happen within the budget.
- **Token accounting.** Every 1B arm consumes exactly 999,915,520 next-token targets (6,103 × 163,840) from scratch, with no resume and no replay. The preempted first off attempt (`d5a18f3ccc3b`) was not resumed; its artifacts are kept separately and its tokens are not counted in the off arm.
- **Lineage.** The data is rebuilt with the pinned `prepare_data.py` and verified against `baselines/3b/data.sha256`. The tokenizer and validation set are frozen. All canonical training-stream hashes and frozen references passed the CPU preflight before each Modal campaign, and the training-source SHA256s are identical across the three 1B arms (`analysis/modal_1b/*_training_config.json`, `runs.md`).

### Evaluation protocol

- **Primary metric.** Full-vocabulary next-token CE on the frozen 128 × 2048 validation targets, with `scripts/evaluate_loss.py` (BF16) on the saved checkpoint of each arm, at the bounded 1B endpoint. Validation is also logged every 250 updates during training.
- **Benchmarks.** The four zero-shot tasks without `--limit` (HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm), with raw and normalised accuracy.
- **Decision rule** (fixed in the proposal, two-sided): compare Δ₁₃₃₇ and Δ₁₃₃₈ with σ_run and δ_min = 0.005. Only seed 1337 was run, so Δ₁₃₃₈ and σ_run do not exist. We report instead (i) TOST equivalence of the total Δ against ±δ_min with 90% paired-bootstrap intervals, and (ii) the difference between two runs of the identical off configuration as the only available run-to-run estimate (see Results).
- **Mechanism diagnostics.** A `ple_diagnostics` event at every validation point records:
  - the static and contextual RMS;
  - the median, p10 and p90 of the ratio, and its median per layer;
  - `rows_decayed_fraction` since the previous event;
  - optionally, per-frequency-bucket medians.
- **Per-bucket validation CE (P3, P5).** `scripts/evaluate_bucket_ce.py` groups the same 262,144 per-target full-vocabulary losses that `evaluate_loss.py` averages, by the training count of the **target** token, using `ple_decay.frequency_buckets` (cutoffs 10,472 / 28,619). It also recomputes the official CE with `train.evaluate()` and requires the bucketed total to match it (≤ 1e-6 in fp32 on CPU; recorded only on GPU, where Liger and chunked numerics differ). It adds no new score: the total is the primary metric.
  - **The buckets are very unbalanced on the validation targets:** rare 5,531, medium 16,349, frequent 240,264, unseen 0 (of 262,144). The unseen bucket is empty, so its CE is `null`.
  - **The rare bucket is small,** so a difference in its CE needs an uncertainty before P5 is read from it. `scripts/compare_bucket_ce.py` runs a paired bootstrap over the 128 validation sequences (not over individual tokens, because neighbouring targets share context): 10,000 resamples, seed 1337, the same resampled sequences for both checkpoints, reporting Δ = CE_B − CE_A as a ratio of sums, its 95% percentile interval and P(Δ < 0), for the total and each bucket. It needs the `per_sequence` output of `evaluate_bucket_ce.py` and refuses reports with different validation or token-count hashes, thresholds or sequence counts. It measures validation-set uncertainty only, **not** seed variability (σ_run needs a second seed). `scripts/uncertainty_1b.py` re-draws the same resamples, checks that they reproduce the committed 95% intervals, and adds the 90% intervals for TOST and Holm-adjusted p-values over the 12 intervals (`analysis/modal_1b/uncertainty_1b.json`).

### Deviations from the proposal

| Proposal | What was run | Consequence |
|---|---|---|
| 2,999,910,400 tokens, final checkpoint after the LR cooldown | 999,915,520 tokens, same schedule stopped at update 6,103 (before cooldown and before the mixture change at 1.5B tokens) | Results describe an early phase of training; the target CE is out of reach by construction |
| Supplied 3B checkpoint as seed-1337 control, own off run for seed 1338 | Own matched off arm at 1B tokens; the 3B checkpoint is not comparable (different budget and schedule phase) | Cleaner control: off, eager and lazy differ only in `--ple-decay` |
| Two seeds (1337, 1338), σ_run from the two controls | One seed (1337) per arm | No σ_run; replaced by one same-seed off replicate (600M campaign) and the bootstrap |
| RTX 3090 | Modal NVIDIA A10 (all three 1B arms) | No speed or timing claim; hardware disclosed |
| Lazy as ablation | Lazy run as a full arm | Eager vs lazy compared directly |
| — | 600M campaign with λ = 0.05 (off / eager / lazy) | Added after the 1B results; diagnostic only, no independent evaluation |

### Borrowed techniques and code

- I. Loshchilov and F. Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019.
- The Muon optimizer as implemented in the starter's `muon.py` (K. Jordan et al., 2024).
- The starter code `spindro/miniple-challenge` @ `9d61d15`.

## Reproduction

### Source

The treatment is the diff `9d61d15..b907bf2`:

- `train.py`: 32 added lines;
- `scripts/train.sh`: environment variables;
- `docs/SETUP.md`;
- new files `ple_decay.py`, `scripts/ple_diagnostics.py` and tests.

Member 3's audit confirmed that no protected file (`baselines/`, `model.py`, `muon.py`, `sampled_softmax.py`, `validation_reference.py`, `prepare_data.py`, the evaluators, `check_starter.py`) was modified. The treatment, Member 3's tests, the `SEED` launcher option and the optional `--ple-token-counts` are merged on `main` @ `fbc2524` (PRs #1–#5, `MCTRamos24/miniple-team`; PR #5 is the P2 bucket analysis). The per-bucket CE evaluator (`ple_decay.frequency_buckets`, `scripts/evaluate_bucket_ce.py`, `tests/test_bucket_ce.py`) was merged in PR #6 (`9d3732a`, merge `b676ecd`).

| Code | Role |
|---|---|
| `ple_decay.apply_ple_decay` | in-place eager/lazy decay; returns the number of rows decayed; rejects an unknown mode, λ < 0, NaN, a wrong shape, or a factor 1 − ηλ < 0 |
| `ple_decay.decay_after_optimizer_step` | reads the AdamW group's current LR and checks that the table is in that group |
| `train.py` training step | `scaler.step` → `scaler.update` → decay hook → `zero_grad`; the hook is never called when the mode is `off` |
| `ple_decay.check_resume_compatible` | refuses to resume with a different mode, or a different λ when decay is on; a checkpoint without the keys counts as `off` / 0.1 |
| `ple_decay.ple_component_stats` | weight-only diagnostics on float32 copies (model, RNG and gradients untouched) |
| `ple_decay.frequency_buckets` | the one definition of the rare / medium / frequent / unseen split (33rd and 67th percentile of the seen counts, `interpolation="lower"`), shared by `ple_component_stats` and the bucket-CE evaluator |
| `scripts/evaluate_bucket_ce.py` | validation CE grouped by the training frequency of the target token; only groups the per-target losses that `evaluate_loss.py` averages |
| `scripts/evaluate_bucket_ce.py` `per_sequence` output | per-sequence, per-bucket loss sums and target counts (128 × 4); they sum to the existing totals and do not depend on `--batch-size` |
| `scripts/compare_bucket_ce.py` | paired bootstrap over the validation sequences of the CE difference between two bucket-CE reports; validation-set uncertainty only, not seed variability |
| `scripts/modal_1b.py` `off` mode / `--modes` | adds the decay-off control arm and arm selection (default `eager,lazy` unchanged); the `train.py` argv is identical to the recorded 1B eager/lazy commands except `--ple-decay`, checked by `tests/test_modal_1b_args.py`; not launched |
| `scripts/ple_diagnostics.py` | offline P2 on a checkpoint (`--checkpoint`) or on a fresh initialisation (`--fresh-init`); per-id training counts (`--count-tokens`) |
| `scripts/train.sh` | `PLE_DECAY`, `PLE_WEIGHT_DECAY` (and `SEED`, `PLE_TOKEN_COUNTS`); with nothing set, the command equals the baseline's |

### Commands

```bash
python -u prepare_data.py --out-dir data/ultrafineweb_3b
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
GPU_ID=0 OUT_DIR=runs/ple_eager_1337 PLE_DECAY=eager PLE_TOKEN_COUNTS=analysis/token_counts_3b.npy bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/ple_lazy_1337  PLE_DECAY=lazy  PLE_TOKEN_COUNTS=analysis/token_counts_3b.npy bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/off_1338       SEED=1338       PLE_TOKEN_COUNTS=analysis/token_counts_3b.npy bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/ple_eager_1338 PLE_DECAY=eager SEED=1338 PLE_TOKEN_COUNTS=analysis/token_counts_3b.npy bash scripts/train.sh
# resume: same variables, then  --resume runs/<run>/latest.pt
python scripts/evaluate_loss.py --checkpoint runs/<run>/final_l3_mix.pt --batch-size 20 --out runs/<run>/validation.json
python scripts/ple_diagnostics.py --checkpoint runs/<run>/final_l3_mix.pt --token-counts analysis/token_counts_3b.npy --out analysis/p2_<run>.json
python scripts/evaluate_bucket_ce.py --checkpoint runs/<run>/final_l3_mix.pt --batch-size 20 --out runs/<run>/validation_buckets.json  # add --device cpu --dtype fp32 for the exact check
```

The commands actually run (one Modal function per arm, `train.py` argv recorded in `analysis/modal_1b/*_training_config.json`; the arms differ only in `--ple-decay` and the output path):

```bash
modal run --detach scripts/modal_1b.py                              # eager + lazy (default modes), run a0b90dc5830a
modal run --detach scripts/modal_1b.py --modes off --budget-usd 18 --previous-attempt d5a18f3ccc3b   # off, run eca45289b2cf
python3 scripts/evaluate_loss.py --checkpoint runs/eval_1b/<mode>/latest.pt --data-dir baselines/validation --batch-size 20 --out analysis/modal_1b/<mode>_1b_eval_loss_bf16.json
python3 scripts/evaluate_bucket_ce.py --checkpoint runs/eval_1b/<mode>/latest.pt --token-counts analysis/token_counts_3b.npy --device cpu --dtype fp32 --batch-size 1 --out analysis/modal_1b/<mode>_bucket_ce.json
python3 scripts/compare_bucket_ce.py analysis/modal_1b/off_bucket_ce.json analysis/modal_1b/eager_bucket_ce.json --resamples 10000 --seed 1337 --out analysis/modal_1b/bootstrap_eager_vs_off.json
python3 scripts/uncertainty_1b.py --out analysis/modal_1b/uncertainty_1b.json
python3 scripts/replicate_noise.py --out analysis/modal_600m_wd005/off_replicate_noise.json
python3 scripts/generate_plots.py
```

Exact per-run commands (including zero-shot `scripts/evaluate.py` and P2 `scripts/ple_diagnostics.py`) are in `runs.md`.

- **Training environment.** Modal, 1 × NVIDIA A10 (24 GB) for all three 1B arms, driver 620.70.06, PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post1, Liger kernel 0.8.4, Triton 3.4.0, BF16, `torch.compile` max-autotune-no-cudagraphs. Full package lists are in the training configs.
- **Evaluation environments.** GPU BF16 CE and zero-shot: Google Colab NVIDIA L4, PyTorch 2.14.1+cu130, with the `sdpa` attention and `chunked` loss backends in a temporary copy (repository files untouched). FP32 bucket CE: CPU for eager and lazy; CUDA for off (see Results).
- **Checkpoint SHA256** (weights on the team's Modal volume `miniple-data:/runs/<run>/latest.pt`, not in Git; download and check instructions in `analysis/modal_1b/README.md`): off `5c3e6c59…5e48b`, eager `c1182356…7731`, lazy `f8407d96…0880339` (full values in `analysis/modal_1b/training_summary.json`).

### Correctness checks

All checks ran on CPU (0 GPU-hours).

| Check | Result |
|---|---|
| `scripts/check_starter.py` | PASS |
| `scripts/verify_artifacts.py --checkpoints none` | PASS |
| CPU test suite | 137 passed (+28 subtests) with `pytest` on CPU at `1bb11e2` (PR #15 added one test for `uncertainty_3b.py`); 136 passed (+28 subtests) on 10/12/2026 (132 at `ae6025f`, plus 4 for the uncertainty and replicate scripts). At the time of the 1B evaluation the suite had 124 tests: 82 by the implementer (also OK on PyTorch 2.8.0+cpu), 14 independent acceptance tests by Member 3 (`tests/test_m3_ple_acceptance.py`, run on 2.15.0+cpu), 6 for `SEED` and `--ple-token-counts`, 5 + 2 for the bucket-CE evaluator and its per-sequence output (`tests/test_bucket_ce.py`), 7 for the paired bootstrap (`tests/test_compare_bucket_ce.py`), 7 for the 1B Modal arm argv (`tests/test_modal_1b_args.py`), 1 for `--stop-after-steps` (`tests/test_ple_training.py`) |
| Bucket-CE evaluator (CPU, tiny model): bucket targets sum to the total; total equals `train.evaluate()` within 1e-6; per-bucket CE equals an independent full-logit computation; independent of batch size; a bad counts file is refused before the model runs. `frequency_buckets` refactor leaves the 102 earlier tests unchanged. Deliberate break (bucketing by the input token instead of the target) is caught by the per-bucket test | pass |
| Optimizer groups unchanged; parameter count 146,496,016 | pass |
| Eager touches only the PLE table; every other tensor is bit-identical to a step without the hook | pass |
| Eager matches the manual formula bit-for-bit; lazy decays every row that had a gradient in any of the 4 microbatches and leaves zero-gradient rows bit-identical, even when momentum moves them | pass |
| Flag off: 50 steps bit-identical to the unmodified loop (weights, optimizer state, RNG), also through the real `train.main()` | pass |
| Resume: the forbidden changes are refused; a run resumed halfway is bit-identical to an uninterrupted one (eager and lazy) | pass |
| Mutation check: 10 deliberate bugs (wrong LR group, hook after `zero_grad`, missing resume check, …), each caught by at least one test | pass |
| `evaluate_loss.py` on the supplied 3B checkpoint reproduces 3.0082440 ± 0.001 | pass: 3.0080146 on Colab L4, BF16, sdpa/chunked (`analysis/reference_3b_validation_m3.json`) |
| On the 3090: off vs unmodified for 50 steps; token/s within 5%; peak memory | not run (no 3090 allocation) |

### Known implementation caveats

- `ple_rows_decayed` and `ple_steps` are not stored in checkpoints. After a resume, the first `rows_decayed_fraction` window covers only the steps after the resume. This makes no difference when resuming from `latest.pt`, which is saved on the validation grid.
- `scripts/ple_diagnostics.py` reports a checkpoint's stored 0-indexed `step` (18309 for the final checkpoint). `metrics.jsonl` and `evaluate_loss.py` use completed updates (18310). Plots use completed updates.
- Lazy mode adds one device synchronisation per step to count rows. Training-subprocess times were 15,231 s (lazy), 15,443 s (eager) and 14,687 s (off), on separate A10 containers with compile and validation included. They are cost records, not a controlled speed measurement.
- The off-mode check ("bit-identical if deterministic, otherwise within 1e-6", strategy Table 8) uses a tolerance close to the scale of the decay's own effect in the first steps. On the GPU, the off-mode comparison must therefore be judged against the unmodified-versus-unmodified run-to-run noise, not against 1e-6 alone. That noise was measured indirectly: two runs of the identical off configuration differ by up to 0.0067 nats in validation CE (Results).
- The FP16 branch that skips the decay when `GradScaler` skips a step is defensive and untested, because training uses BF16.

## Results

All CE values are full-vocabulary next-token CE in nats on the frozen 128 × 2048 validation targets. "Fixed CE" is `scripts/evaluate_loss.py` on the saved checkpoint (GPU BF16, same evaluator for all three arms). One seed (1337) per arm.

| Configuration | Total / trainable params | Consumed tokens | Fixed CE | Target reached? | Time to target | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| Control: off (no PLE decay), 1B | 146,496,016 / 146,496,016 | 999,915,520 | 3.327935 | no | — | 4.08 (successful attempt; preempted first attempt not fully timed) | not recorded |
| Candidate: eager, λ = 0.1, 1B | 146,496,016 / 146,496,016 | 999,915,520 | 3.330556 | no | — | 4.29 | not recorded |
| Ablation: lazy, λ = 0.1, 1B | 146,496,016 / 146,496,016 | 999,915,520 | 3.329773 | no | — | 4.23 | not recorded |
| Supplied 3B baseline (supplied; not a matched control) | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.0082440 | defines the target | — | supplied | supplied |

Sources: `analysis/modal_1b/{off,eager,lazy}_1b_eval_loss_bf16.json`, `training_summary.json`. Peak memory was not logged by the trainer and is `null` in the result records.

### Differences between arms

Δ = CE(second arm) − CE(first arm); positive means the first-named arm is worse. FP32 values come from the per-sequence bucket reports; intervals are paired bootstraps over the 128 validation sequences (10,000 resamples, seed 1337).

| Comparison | Δ BF16 (`evaluate_loss.py`) | Δ FP32 total | 95% interval | 90% interval | Inside ±0.005 (TOST)? |
|---|---:|---:|---:|---:|---|
| eager − off | +0.002621 | +0.002325 | [−0.000048, +0.004758] | [+0.000323, +0.004359] | yes |
| lazy − off | +0.001838 | +0.001653 | [−0.000682, +0.003975] | [−0.000315, +0.003616] | yes |
| lazy − eager | −0.000783 | −0.000671 | [−0.003034, +0.001702] | [−0.002635, +0.001309] | yes (reference only: no margin was proposed for this pair) |

- **Per frequency bucket** (rare 5,531 / medium 16,349 / frequent 240,264 targets; no unseen targets): 11 of the 12 bucket and total 95% intervals include 0. The exception is eager − off on frequent targets, +0.0032 [+0.0007, +0.0057]: two-sided bootstrap p = 0.014, Holm-adjusted over the 12 intervals 0.17. Full table: `docs/REPORT_1B.md`.
- **Backend caveat.** The off FP32 bucket report ran on CUDA (TF32 matmuls allowed), eager and lazy on CPU. BF16 − FP32 is +5.3e-5 for off and +3.5e-4 / +2.4e-4 for eager / lazy, so off's FP32 score is probably 2–3e-4 nats high relative to CPU; the FP32 decay − off differences are then slightly understated. The BF16 column shares one backend for all arms and shows the larger gaps. A CPU re-score of off is pending.

### Run-to-run variation

The 600M campaign re-ran off with the same sources, seed, data order and schedule (only the inactive PLE coefficient, the stop step, CPU/RAM caps and the GPU variant, A10G instead of A10, differ). Up to update 3,500 the two off runs are replicates of one configuration. Their in-training validation CE differs by a mean of −0.0019, SD 0.0028 and at most 0.0067 nats over the 14 common evaluations, and by at most 0.0050 nats from update 2,000 on (`analysis/modal_600m_wd005/off_replicate_noise.json`). That is as large as every 1B arm difference. It is one pair with shared initial weights, so it is not σ_run, and seed variance is likely at least as large.

### Mechanism (P2)

| Arm (1B) | ratio median | layer 0 | layer 17 | rare | medium | frequent |
|---|---:|---:|---:|---:|---:|---:|
| init (step 0) | 0.0396 | 0.0399 | 0.0397 | 0.0396 | 0.0396 | 0.0396 |
| off | 0.0614 | 0.0384 | 0.1079 | 0.0533 | 0.0631 | 0.0688 |
| eager | 0.0485 | 0.0306 | 0.0848 | 0.0417 | 0.0499 | 0.0548 |
| lazy | 0.0542 | 0.0338 | 0.0942 | 0.0499 | 0.0561 | 0.0569 |

The ordering eager < lazy < off holds overall, at both ends of the depth and in every frequency bucket (`analysis/modal_1b/MECHANISM_CHECK.md`). Lazy decayed about 49% of rows per step at the end of training (`rows_decayed_fraction` 0.4894–0.4937), so the eager/lazy ablation is not degenerate. At 1B tokens a never-updated row is shrunk to about 69.5% of its norm (Σ η_t λ over 6,103 updates); the 39% figure in Method refers to the full 3B schedule.

### Zero-shot benchmarks

Full test sets, no `--limit` (percent; raw and normalised accuracy for every task are in `analysis/modal_1b/*_1b_zeroshot.json`):

| Arm | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm | Mean |
|---|---:|---:|---:|---:|---:|
| off | 29.54 | 62.13 | 47.26 | 25.77 | 41.18 |
| eager | 29.58 | 61.81 | 48.86 | 23.21 | 40.86 |
| lazy | 29.27 | 61.37 | 48.78 | 26.45 | 41.47 |

The largest gaps are ARC-Challenge lazy − eager (+3.2 points, about 1.8 SE of the difference) and eager − off (−2.6, 1.4 SE); all others are at most about 1.1 SE. With 12 comparisons and one seed, no ordering is claimed.

### 600M half-decay campaign (λ = 0.05)

Off, eager and lazy for 3,662 updates (599,982,080 targets), λ halved, everything else unchanged. Only the trainer's BF16 diagnostic CE exists: off 3.4299051, eager 3.4307747, lazy 3.4275906 (eager − off +0.0009, lazy − off −0.0023), both smaller than the off replicate difference; the arms also ran on different GPU variants. No independent evaluation was run, so this campaign supports no claim about λ (`analysis/modal_600m_wd005/`).

### Figures

`analysis/modal_1b/figures/`, regenerated by `python3 scripts/generate_plots.py` from committed files only: `fig1_p2_mechanism.png` (P2), `fig2_training_curves.png` (validation CE vs consumed tokens and paired differences vs off), `fig3_bootstrap_deltas.png` (bootstrap intervals), `fig4_zeroshot_benchmarks.png`.

## Interpretation

- **The treatment does what it was designed to do.** Decay keeps the static table smaller relative to the contextual part, eager more than lazy. The eager/lazy gap is largest for rare tokens (0.0417 vs 0.0499), which lazy rarely decays because they rarely receive a gradient.
- **That does not translate into lower CE at 1B tokens.** If anything off is slightly better (2–3 millinats), which points in the H2 direction (the table's growth is useful capacity). The evidence does not support that reading either: every total difference is inside ±0.005, and two identical off runs differ by as much. The one interval that excludes zero (frequent tokens, eager − off) does not survive a multiplicity correction.
- **Why a null is plausible here.** At 1B tokens the static/contextual ratio is still small (0.06 for off, against 0.19 for the 3B baseline), so the table has not yet grown much for decay to correct. The later phases of the schedule (mixture change, cooldown) were not reached.
- **What would change the conclusion.** A second seed per arm (σ_run), the full 3B schedule with cooldown, and a CPU re-score of off. The decision rule fixed before training needs all of these before H1 or H2 can be supported.

## Cost and limitations

- **Compute.** Measured GPU time over all logged attempts is at least 22.7 GPU-hours: 1B arms 12.60, 600M campaign 7.39, 300M pilots 2.19, compatibility pilot 0.17, evaluations 0.34. Two segments are untimed (the interrupted 300M off segment and the preempted first 1B off attempt), so this is a lower bound. Subprocess timers are not billing statements. Itemised in `runs.md`.
- One seed per arm; no σ_run. The bootstrap covers validation sampling only.
- 1B of the 3B tokens, before cooldown and the mixture change; no arm reaches the target CE.
- One λ per campaign (0.1 at 1B; 0.05 at 600M with trainer diagnostics only); no sweep.
- Modal A10 / A10G instead of the course RTX 3090; no speed or timing claim. The 600M arms do not share a GPU variant.
- The off FP32 bucket CE was computed on CUDA, eager and lazy on CPU (see Results).
- Peak memory was not recorded.
- Public development validation only; no instructor held-out test result.

## Artifact index and references

- `analysis/modal_1b/`: per-arm training configs, result records, raw `metrics_{off,eager,lazy}_1b.jsonl`, GPU BF16 CE, FP32 bucket CE with per-sequence data, bootstraps, `uncertainty_1b.json`, P2 JSONs and `MECHANISM_CHECK.md`, zero-shot JSONs, figures, checkpoint hashes and download instructions (`README.md`).
- `analysis/modal_600m_wd005/`: 600M campaign records, metrics and `off_replicate_noise.json`.
- `analysis/modal_300m/`, `analysis/modal_eager_pilot_20261128.md`: pilots, including the interrupted run.
- `runs.md`: experiment ledger, one row per attempt. `templates/PROPOSAL.md`: plan written before training. `templates/result.json`: submission metadata. `docs/REPORT_1B.md`: detailed working report.
- Checkpoints: `miniple-data:/runs/compare_1b_{off_eca45289b2cf,eager_a0b90dc5830a,lazy_a0b90dc5830a}/latest.pt` on Modal, SHA256 in `analysis/modal_1b/training_summary.json`.
- I. Loshchilov and F. Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019, arXiv:1711.05101.
- K. Jordan et al., *Muon: An optimizer for hidden layers in neural networks*, 2024 (blog post), as implemented in the starter's `muon.py`.
- B. Efron, *Bootstrap methods: another look at the jackknife*, Annals of Statistics 7(1), 1979.
- D. J. Schuirmann, *A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability*, Journal of Pharmacokinetics and Biopharmaceutics 15(6), 1987.
- S. Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics 6(2), 1979.
- Starter code `spindro/miniple-challenge` @ `9d61d15`.
