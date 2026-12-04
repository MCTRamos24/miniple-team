# Selective decoupled weight decay on the static PLE table (Track A)

> **Draft, 27/11/2026.**
> - Method and Reproduction (the implementation part) are drafted by Member 2.
> - Sections marked **[AFTER RUNS]** stay empty until measured. No number in them may be estimated.
> - Code references are to `MCTRamos24/miniple-team` `main` @ `b676ecd`, which contains the treatment (`b907bf2`), Member 3's independent tests (`5cdd454`), the optional `--ple-token-counts` (`cc31cfd`) and the bucket-CE evaluator (`9d3732a`, PR #6).

## Question and claim

**[AFTER RUNS]** State the track (A), the starting condition (random initialisation, exact budget of 2,999,910,400 tokens), the two-sided hypothesis (H1: decay lowers CE; H2: decay raises CE), the strongest conclusion the evidence supports, and whether the target CE 3.0082439556717873 was reached.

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
- **Token accounting.** Every run consumes exactly 2,999,910,400 next-token targets. There is no replay apart from resumes at a saved checkpoint, which restore loader positions.
- **Lineage.** The data is rebuilt with the pinned `prepare_data.py` and verified against `baselines/3b/data.sha256`. The tokenizer and validation set are frozen. **[AFTER RUNS: hash parity result.]**

### Evaluation protocol

- **Primary metric.** Full-vocabulary next-token CE on the frozen 128 × 2048 validation targets, with `scripts/evaluate_loss.py` (BF16, batch 20), at the exact final budget. Validation is also logged every 250 updates.
- **Benchmarks.** The four zero-shot tasks without `--limit` (HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm), with raw and normalised accuracy.
- **Decision rule** (fixed in the proposal, two-sided): compare Δ₁₃₃₇ and Δ₁₃₃₈ with σ_run and δ_min.
- **Mechanism diagnostics.** A `ple_diagnostics` event at every validation point records:
  - the static and contextual RMS;
  - the median, p10 and p90 of the ratio, and its median per layer;
  - `rows_decayed_fraction` since the previous event;
  - optionally, per-frequency-bucket medians.
- **Per-bucket validation CE (P3, P5).** `scripts/evaluate_bucket_ce.py` groups the same 262,144 per-target full-vocabulary losses that `evaluate_loss.py` averages, by the training count of the **target** token, using `ple_decay.frequency_buckets` (cutoffs 10,472 / 28,619). It also recomputes the official CE with `train.evaluate()` and requires the bucketed total to match it (≤ 1e-6 in fp32 on CPU; recorded only on GPU, where Liger and chunked numerics differ). It adds no new score: the total is the primary metric.
  - **The buckets are very unbalanced on the validation targets:** rare 5,531, medium 16,349, frequent 240,264, unseen 0 (of 262,144). The unseen bucket is empty, so its CE is `null`.
  - **The rare bucket is small,** so a difference in its CE needs an uncertainty before P5 is read from it. `scripts/compare_bucket_ce.py` runs a paired bootstrap over the 128 validation sequences (not over individual tokens, because neighbouring targets share context): 10,000 resamples, seed 1337, the same resampled sequences for both checkpoints, reporting Δ = CE_B − CE_A as a ratio of sums, its 95% percentile interval and P(Δ < 0), for the total and each bucket. It needs the `per_sequence` output of `evaluate_bucket_ce.py` and refuses reports with different validation or token-count hashes, thresholds or sequence counts. It measures validation-set uncertainty only, **not** seed variability (σ_run needs a second seed). **[AFTER RUNS]**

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

**[AFTER RUNS]** Environment (GPU/UUID, driver, CUDA, PyTorch 2.8.0, FlashAttention/Liger versions), host, checkpoint SHA256s, artifact locations.

### Correctness checks

All checks ran on CPU (0 GPU-hours).

| Check | Result |
|---|---|
| `scripts/check_starter.py` | PASS |
| `scripts/verify_artifacts.py --checkpoints none` | PASS |
| `python -m unittest discover -s tests` | 124 OK: 82 by the implementer (also OK on PyTorch 2.8.0+cpu), 14 independent acceptance tests by Member 3 (`tests/test_m3_ple_acceptance.py`, run on 2.15.0+cpu), 6 for `SEED` and `--ple-token-counts`, 5 + 2 for the bucket-CE evaluator and its per-sequence output (`tests/test_bucket_ce.py`), 7 for the paired bootstrap (`tests/test_compare_bucket_ce.py`), 7 for the 1B Modal arm argv (`tests/test_modal_1b_args.py`), 1 for `--stop-after-steps` (`tests/test_ple_training.py`) |
| Bucket-CE evaluator (CPU, tiny model): bucket targets sum to the total; total equals `train.evaluate()` within 1e-6; per-bucket CE equals an independent full-logit computation; independent of batch size; a bad counts file is refused before the model runs. `frequency_buckets` refactor leaves the 102 earlier tests unchanged. Deliberate break (bucketing by the input token instead of the target) is caught by the per-bucket test | pass |
| Optimizer groups unchanged; parameter count 146,496,016 | pass |
| Eager touches only the PLE table; every other tensor is bit-identical to a step without the hook | pass |
| Eager matches the manual formula bit-for-bit; lazy decays every row that had a gradient in any of the 4 microbatches and leaves zero-gradient rows bit-identical, even when momentum moves them | pass |
| Flag off: 50 steps bit-identical to the unmodified loop (weights, optimizer state, RNG), also through the real `train.main()` | pass |
| Resume: the forbidden changes are refused; a run resumed halfway is bit-identical to an uninterrupted one (eager and lazy) | pass |
| Mutation check: 10 deliberate bugs (wrong LR group, hook after `zero_grad`, missing resume check, …), each caught by at least one test | pass |
| On the 3090: off vs unmodified for 50 steps; token/s within 5%; peak memory; `evaluate_loss.py` on the supplied checkpoint = 3.0082440 ± 0.001 | **[AFTER RUNS]** |

### Known implementation caveats

- `ple_rows_decayed` and `ple_steps` are not stored in checkpoints. After a resume, the first `rows_decayed_fraction` window covers only the steps after the resume. This makes no difference when resuming from `latest.pt`, which is saved on the validation grid.
- `scripts/ple_diagnostics.py` reports a checkpoint's stored 0-indexed `step` (18309 for the final checkpoint). `metrics.jsonl` and `evaluate_loss.py` use completed updates (18310). Plots use completed updates.
- Lazy mode adds one device synchronisation per step to count rows. **[AFTER RUNS: measured token/s.]**
- The off-mode check ("bit-identical if deterministic, otherwise within 1e-6", strategy Table 8) uses a tolerance close to the scale of the decay's own effect in the first steps. On the GPU, the off-mode comparison must therefore be judged against the unmodified-versus-unmodified run-to-run noise, not against 1e-6 alone. **[AFTER RUNS: measured noise.]**
- The FP16 branch that skips the decay when `GradScaler` skips a step is defensive and untested, because training uses BF16.

## Results

**[AFTER RUNS]** Fill in the template table. For every run give the seed, consumed tokens, final CE, whether the target was reached, GPU-hours and peak VRAM. Label the supplied control as supplied.

| Configuration | Total / trainable params | Consumed tokens | Fixed CE | Target reached? | Time to target | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| Control | | | | | | | |
| Candidate | | | | | | | |
| Ablation | | | | | | | |

## Interpretation

**[AFTER RUNS]**

## Cost and limitations

**[AFTER RUNS]** The known limitations already include:

- one λ (no sweep);
- two seeds;
- the cross-machine seed-1337 pair;
- pilots that cannot see the mixture change or the LR decay;
- development-set results only, until the held-out test set is released.

## Artifact index and references

**[AFTER RUNS]**
