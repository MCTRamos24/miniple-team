# Member 2 — Tasks: selective weight decay on the static PLE table

Implementation specification for Claude Code. Repository `spindro/miniple-challenge`, tag `v1.1.0` = commit `9d61d15`.
Version 1.1 — 24 November 2026. Text version of `docs/member2_spec.pdf`, plus the clarifications in section 10.
**If this file and the PDF differ, this file wins.**

---

## 1. Goal

Member 2 adds one switchable change to the trainer: decoupled weight decay on the static PLE table `ple_embedding.weight`, in two modes.

- **eager**: decay every row at every optimizer step.
- **lazy**: decay only the rows whose token appeared in that step's batch (non-zero gradient row).
- **off** (default): training must be bit-identical to the unmodified code.

Member 2 also adds diagnostics for the static/contextual norm ratio, used to test the hypothesis.

**Deadline:** merged and passing every test by **26/11**. The offline diagnostics script (part of T6) is needed by **25/11**.

## 2. Rules that must not be broken

From `AGENTS.md` and `docs/PROTOCOL.md`:

- Do not modify `baselines/`, the validation bytes, the tokenizer, the loss definition or the scoring.
- Do not change the two optimizer groups of `MuonAdamW`: checkpoint loading checks their names, shapes and settings.
- Do not weaken existing checks (data hashes, resume compatibility, output locks). Do not edit metadata to get past a failed check.
- Do not add dependencies. Reuse existing helpers (`log_metrics`, `parse_args`). `numpy` is already a dependency.
- New options must be implemented in the parser, forwarded by the launcher and documented. Do not invent flags that nothing reads.
- With mode `off`, the training command, the logs and the weights must match the unmodified code.
- Never run `git commit`, `git push` or anything that changes git history. The user commits.

## 3. Code map (verified at 9d61d15)

| File | Lines | What is there |
|---|---|---|
| `model.py` | 293–300 | `token_embedding`; `ple_embedding = nn.Embedding(V, 18*64)`; `ple_context_norm` (RMSNorm, 640); `ple_context_proj` (Linear 640 → 1152) |
| `model.py` | 352–360 | `_build_ple`: `(static + contextual) / sqrt(2)`; contextual = `ple_context_proj(ple_context_norm(token_emb))` |
| `model.py` | 369–372 | `token_emb` is the raw token embedding, so the "contextual" part depends only on the token id |
| `model.py` | 239–252 | `PLEInjection`: `ple_norm` (RMSNorm, 64) applied to each layer's PLE vector |
| `muon.py` | 60–103 | Parameter grouping; groups at 92–103. Index 0, kind `"muon"`: 2D hidden matrices, decay `--weight-decay`. Index 1, kind `"adamw"`: every `nn.Embedding`, `nn.RMSNorm`, 1D parameter; decay 0.0 hard-coded |
| `muon.py` | 41 | Muon decay form: `weights *= 1 - lr * weight_decay` |
| `muon.py` | 191–212 | `load_state_dict` checks group keys including `weight_decay`: do not add a third group |
| `train.py` | 146–224 | `parse_args` |
| `train.py` | 335 | `evaluate(...)` |
| `train.py` | 463–467 | `log_metrics(out_dir, event, **values)` appends to `metrics.jsonl` |
| `train.py` | 686–689 | Resume check loop over `weight_decay, beta1, beta2, grad_clip`, read from `ckpt["args"]` |
| `train.py` | 802–804 | LR schedule: `group["lr"] = initial_lr * lr_factor` for both groups |
| `train.py` | 816–853 | One step: 4 microbatches of `backward`, `unscale_`, `clip_grad_norm_`, `scaler.step(optimizer)`, `scaler.update()`, `zero_grad(set_to_none=True)` |
| `train.py` | 893–900 | Validation block, every `--eval-interval` (250) steps |
| `train.py` | 312 | `save_checkpoint` stores `vars(args)` under `"args"` |
| `scripts/train.sh` | 21–32, 62–71 | Accepts only `--resume PATH`; passes `"$@"` last |
| `scripts/check_starter.py` | 80–115 | Asserts the exact launcher command, and that `--resume PATH` are the last two arguments |

If the code has moved, find the same construct by name.

## 4. The quantities involved

For token `v` and layer `l` (0..17), the PLE input to layer `l` is

```
RMSNorm_ple_norm( (s[v,l] + c[v,l]) / sqrt(2) )
c[v] = W_proj @ RMSNorm_g( t[v] )
```

- `s[v]` = row `v` of `ple_embedding.weight`, reshaped to `18 x 64`; `s[v,l]` is its row `l`.
- `t[v]` = row `v` of `token_embedding.weight`.
- `g` = `ple_context_norm.weight` (AdamW group, no decay).
- `W_proj` = `ple_context_proj.weight` (Muon group, decay 0.1).
- `c[v]` reshaped to `18 x 64`; `c[v,l]` is its row `l`.

**Decay step.** At optimizer step `t`, with `eta_t` the current LR of the AdamW group and `lam` the PLE decay coefficient:

```
s_r <- (1 - eta_t * lam) * s_r    for r in:
    off   : no rows
    eager : all rows 0..V-1
    lazy  : rows r where any element of grad[r, :] != 0
```

The gradient is the one accumulated over the 4 microbatches and clipped, as it is when `scaler.step` runs.

**Why after the step and before zero_grad.** `optimizer.zero_grad(set_to_none=True)` deletes the gradient, so the lazy mask must be read before it. Applying decay after the Adam update differs from PyTorch AdamW (which decays first) by a term of order `eta_t^2`; accepted and documented in the report.

## 5. Interface contract

| Item | Contract |
|---|---|
| CLI flag | `--ple-decay {off,eager,lazy}`, default `off` |
| CLI flag | `--ple-weight-decay FLOAT`, default `0.1`, must be `>= 0`; ignored when mode is `off` |
| Launcher | Env vars `PLE_DECAY`, `PLE_WEIGHT_DECAY`; flags appended only when `PLE_DECAY` is set and not `off` |
| New module | `ple_decay.py` at the repository root |
| Decay function | `apply_ple_decay(weight, grad, lr, weight_decay, mode) -> int` |
| Diagnostics function | `ple_component_stats(model, token_counts=None) -> dict` |
| Offline script | `scripts/ple_diagnostics.py --checkpoint PATH [--token-counts PATH] [--out PATH]` |
| Metrics event | `"ple_diagnostics"` in `metrics.jsonl`, written in the validation block |

### Signatures (bodies are Member 2's work)

```python
import torch
from torch import nn

MODES = ("off", "eager", "lazy")

@torch.no_grad()
def apply_ple_decay(weight: torch.Tensor, grad: torch.Tensor | None,
                    lr: float, weight_decay: float, mode: str) -> int:
    """Decay rows of the static PLE table in place.

    Returns the number of rows decayed. mode "off" or weight_decay == 0
    returns 0 and leaves `weight` untouched (not even rewritten).
    "eager" decays all rows. "lazy" decays rows where any element of the
    corresponding row of `grad` is non-zero; grad None -> 0 rows.
    Raises ValueError on an unknown mode, a negative weight_decay or a
    grad whose shape differs from weight.
    """

@torch.no_grad()
def ple_component_stats(model: nn.Module,
                        token_counts: torch.Tensor | None = None) -> dict:
    """Norms of the static and contextual PLE parts, from weights only.

    See section 10 for the exact definitions and output keys.
    Must not touch RNG state, gradients or module train/eval modes.
    """
```

## 6. Tasks

Order: **T0, T1, offline part of T6, T2, T3, T4, T5, rest of T6, T7.**

### T0 — Environment and baseline checks
Run `python3 scripts/check_starter.py` and `python -m unittest discover -s tests -v` on a clean checkout; record Python, PyTorch and OS versions.
**Accept:** both pass. Any failure is reported before T1. *(Done 24/11: PASS, 29 tests OK.)*

### T1 — The decay function
Implement `apply_ple_decay` in `ple_decay.py` exactly as in section 5.
**Accept:**
- `off` and `weight_decay == 0`: `weight` bit-identical, returns 0.
- `eager`: every row equals `(1 - lr*weight_decay)` times its previous value (exact in FP32); returns `V`.
- `lazy`: rows with an all-zero gradient row are bit-identical; the others are scaled; returns the number of non-zero gradient rows.
- Dtype, device and storage of `weight` unchanged; no autograd graph created.
- Invalid mode, negative `weight_decay`, or `grad.shape != weight.shape` raise `ValueError`.

**Pitfall:** a row's gradient is non-zero if its token appeared in any of the 4 microbatches. Use the full row (all 1152 values) for the mask.

### T2 — Command-line options
Add `--ple-decay` and `--ple-weight-decay` to `parse_args`. Validate at start-up; print one line next to the existing optimizer summary (wording in section 10).
**Accept:** defaults reproduce current behaviour; `--ple-weight-decay -1` rejected; `check_starter.py` still passes (it parses `parse_args` via AST, keep it self-contained).

### T3 — The hook in the training step
Call `apply_ple_decay` once per optimizer step, after `scaler.step(optimizer)` and `scaler.update()`, before `optimizer.zero_grad`.
- Use `raw_model.ple_embedding.weight` and its `.grad`, not the compiled wrapper.
- Read `eta_t` from the group with `kind == "adamw"` (index 1); assert the kind.
- If the gradient scaler is enabled (FP16 only) and skipped the step, skip the decay too. With default BF16 the scaler is disabled.
- Accumulate decayed-row counts per log window for T6.

**Accept:** with `off`, the hook is not called and the step is the original code path. With `eager` on a tiny CPU model, after one step the PLE weights equal a manual computation (Adam step, then `(1 - eta*lam)`).

### T4 — Resume compatibility
Resuming must refuse any change of mode or `lam`.
- Treat a missing `ple_decay` key as `"off"` and a missing `ple_weight_decay` as `0.1`. Do **not** reuse the existing loop's pattern, which falls back to the *current* value and would silently accept a mode change.
- Compare `lam` only when the mode is not `off`.

**Accept:** a checkpoint saved with `eager` refuses to resume under `lazy` or `off`; a baseline checkpoint refuses to resume with `eager`; identical settings resume and continue with the same loss as an uninterrupted run.

### T5 — Launcher and documentation
`scripts/train.sh` accepts only `--resume`. Extend it through env vars so the default command is unchanged.
- `PLE_DECAY` unset or `off`: generated command identical to today's.
- Otherwise append, **before** `"$@"` (check_starter asserts `--resume PATH` are last):
  `--ple-decay "$PLE_DECAY" --ple-weight-decay "${PLE_WEIGHT_DECAY:-0.1}"`
- Document both variables in a short section of `docs/SETUP.md` with one example per mode.

**Accept:** `check_starter.py` passes unchanged; a dry run with `PLE_DECAY=lazy` shows both flags before `--resume`.

### T6 — Diagnostics
Implement `ple_component_stats` (section 10) and use it twice:
1. **Training:** in the validation block, log event `"ple_diagnostics"` with `step`, `tokens`, the stats, `ple_decay`, `ple_weight_decay`, `rows_decayed_fraction`. Run in every mode, including `off`.
2. **Offline (priority, by 25/11):** `scripts/ple_diagnostics.py` loads a checkpoint on CPU (trusted instructor or self-produced only), rebuilds the model from the checkpoint's `model_config`, calls the function and writes JSON (to `--out` or stdout).

The supplied checkpoint is at `baselines/3b/final_l3_mix.pt` (already downloaded and verified).

**Accept:** on a tiny model with hand-set weights, stats match a direct computation; two calls give identical results; the training RNG state is unchanged after the call; under one second per call on GPU for the full model.

### T7 — Equivalence and smoke checks
1. **Flag off, unit level:** tiny CPU config (as in `tests/test_evaluate_loss.py`), 50 optimizer steps with `MuonAdamW` in FP32, with and without the hook in mode `off`: all parameters bit-identical.
2. **Flag off, trainer level:** if a tiny prepared dataset is practical (see how `check_starter.py` builds stand-ins), run `train.py` a few steps on CPU on `main` and on the branch; `metrics.jsonl` losses identical. If `validate_prepared_data` makes this impractical, say so and rely on the unit-level check.
3. **GPU smoke run:** done by Member 1 on the rented 3090 (20 steps each of `eager` and `lazy`).

**Accept:** all repo tests, Member 3's tests and both equivalence checks pass; tokens/s with `eager`/`lazy` within 5% of `off`.

## 7. Schedule

| When | What | Hand-off to |
|---|---|---|
| 24/11 | T0 (done), T1, offline script of T6 | Member 3 (P2 check) |
| 25/11 | T2, T3, T4 | — |
| 26/11 | T5, rest of T6, T7 unit level; merge after Member 3's tests pass | Member 1 (pilots) |
| 27/11–1/12 | Fix anything the pilots reveal | Member 1 |
| 2–10/12 | Method and implementation sections of the report | Member 3 |

## 8. Definition of done

- [ ] Branch merged to `main` after Member 3's tests pass.
- [ ] `check_starter.py` and the full unit-test suite pass.
- [ ] Diff limited to `ple_decay.py`, `train.py`, `scripts/train.sh`, `scripts/ple_diagnostics.py`, `docs/SETUP.md` and tests.
- [ ] P2 numbers on the baseline checkpoint delivered to Member 3.
- [ ] Run-ledger entry: commit, commands, versions, CPU time of the checks.
- [ ] The user can answer every question in section 9 without notes.

## 9. Oral questions

1. Why is the decay applied outside `MuonAdamW` instead of as a third parameter group?
2. Why after `scaler.step` and before `zero_grad`? What breaks if the order changes?
3. How does the lazy mask behave with gradient accumulation over 4 microbatches and with clipping?
4. How does this decay differ from PyTorch AdamW's built-in decay, and why is that acceptable?
5. Why can a row move even when its gradient is zero in this step?
6. Why does the "contextual" PLE component depend only on the token id, and why does that make the diagnostics data-free?
7. Why does the gain of `ple_context_norm` matter for the hypothesis?
8. Why must a missing resume key mean `off` rather than the current value?
9. How did you prove that mode `off` changes nothing?
10. With `lam = 0.1`, how much does a row that never receives a gradient shrink over the full run, and why? (Answer: summed AdamW LR ≈ 9.32, so ≈ exp(-0.932) ≈ 39% of its norm remains.)

## 10. Clarifications (answers to the four open questions, 24/11)

### 10.1 Start-up log line (T2)
Exactly one line, printed next to the existing optimizer summary:
- mode off: `ple decay: off`
- otherwise: `ple decay: <mode>, lambda=<value>` (e.g. `ple decay: eager, lambda=0.1`)

### 10.2 Definition of the ratio (T6)
All computations in float32, under `torch.no_grad()`, using the model's own modules, for **all** `V = 32768` tokens:

```
S = ple_embedding.weight.float().view(V, 18, 64)                     # static
C = ple_context_proj(ple_context_norm(token_embedding.weight.float()))  # (V, 1152)
C = C.view(V, 18, 64)                                                # contextual
ratio[v, l] = ||S[v, l]||_2 / max(||C[v, l]||_2, 1e-12)
```

- Norms are taken **before** the `/ sqrt(2)` and **before** `ple_norm`. Both are applied to the sum, so they don't change the ratio's meaning.
- Use the modules in float32. If the model is in BF16 or on GPU, compute on a float32 copy of the needed weights, so the model itself is not modified.

Output keys (all JSON floats unless noted):

| Key | Definition |
|---|---|
| `static_rms` | `sqrt(mean(S**2))` over the whole table |
| `context_rms` | `sqrt(mean(C**2))` over all tokens |
| `ratio_median` | median of `ratio` over all `V x 18` entries |
| `ratio_p10`, `ratio_p90` | 10th and 90th percentiles over all `V x 18` entries |
| `ratio_median_by_layer` | list of 18 floats: median over `v` for each layer `l` |

### 10.3 Token counts format (T6)
- File: NumPy `.npy`, integer dtype, shape `(32768,)`. Entry `v` = number of times token id `v` appears in the **training** stream. Produced by Member 1 from the prepared corpus. Until it exists, the script runs without it.
- Load with `numpy.load(path)`, check shape and dtype, and convert to a torch tensor.
- Buckets, computed only over tokens with `count > 0`:
  - `rare`: count `<=` 33rd percentile
  - `medium`: 33rd < count `<=` 67th percentile
  - `frequent`: count `>` 67th percentile
- Extra output keys when counts are given: `ratio_median_frequent`, `ratio_median_medium`, `ratio_median_rare` (median over that bucket's tokens and all 18 layers), `bucket_thresholds` (the two count values used), `bucket_sizes` (dict of the three token counts), `unseen_tokens` (number of tokens with count 0).
- These thresholds are a placeholder until the team fixes them in the proposal. Record them in the output, never hard-code them in the analysis.

### 10.4 Fraction of rows decayed (T3, T6)
```
rows_decayed_fraction = (sum of apply_ple_decay return values since the last ple_diagnostics log)
                        / (number of optimizer steps since that log * V)
```
- `eager` → 1.0; `off` → 0.0; `lazy` → between 0 and 1.
- Reset the accumulator after each log. Log it in every mode, so the curves have the same columns.

### 10.5 Offline script output
- Rebuild the model the same way `scripts/evaluate_loss.py` does (it loads at line 57): checkpoints from `save_checkpoint` contain `"model"` (state dict), `"model_config"`, `"step"` and `"args"`. Copy that pattern rather than inventing a new loader.
- JSON object with: `checkpoint` (path), `step` if present, `model_config`, and the keys above.
- Print to stdout if `--out` is not given.
- Loading: `torch.load(path, map_location="cpu", weights_only=False)` is acceptable only for the trusted instructor checkpoint and our own runs, as `AGENTS.md` and `docs/PROTOCOL.md` require. Say so in a comment.
