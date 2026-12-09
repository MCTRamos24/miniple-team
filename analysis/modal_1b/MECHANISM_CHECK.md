# P2 mechanism check at 1B tokens

P2: with PLE decay, the static/contextual RMS ratio should stay lower than without decay.
Status: **measured — full 3-arm matched comparison (`off`, `eager`, `lazy` at 1B tokens) complete**.

## Matched comparison

The matched comparison is **off-1B vs eager-1B vs lazy-1B** (same seed 1337, 6103 steps,
999,915,520 tokens). The supplied baseline (`analysis/p2_baseline_buckets.json`) is at **3B tokens**,
so it is included only as an unmatched reference. `analysis/p2_init_buckets.json` is the random-init reference.

## Measured results (committed artifacts)

| Arm | `ratio_median` | L0 | L17 | Rare | Medium | Frequent | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| init (step 0) | 0.0396 | 0.0399 | 0.0397 | 0.0396 | 0.0396 | 0.0396 | measured |
| off (1B) | 0.0614 | 0.0384 | 0.1079 | 0.0533 | 0.0631 | 0.0688 | measured |
| eager (1B) | 0.0485 | 0.0306 | 0.0848 | 0.0417 | 0.0499 | 0.0548 | measured |
| lazy (1B) | 0.0542 | 0.0338 | 0.0942 | 0.0499 | 0.0561 | 0.0569 | measured |
| baseline (3B, unmatched) | 0.1876 | 0.1084 | 0.5679 | 0.1573 | 0.1909 | 0.2134 | unmatched 3B reference |

### Trajectory over training (`ple_diagnostics` in `analysis/modal_1b/metrics_<mode>_1b.jsonl`)

- **`off`** (24 eval points, step `250`->`6000`): step `250` = `0.0375`, step `3250` = `0.0468`, step `6000` = `0.0608`, `rows_decayed_fraction` range `0.0000`-`0.0000`.
- **`eager`** (24 eval points, step `250`->`6000`): step `250` = `0.0371`, step `3250` = `0.0411`, step `6000` = `0.0482`, `rows_decayed_fraction` range `1.0000`-`1.0000`.
- **`lazy`** (24 eval points, step `250`->`6000`): step `250` = `0.0373`, step `3250` = `0.0438`, step `6000` = `0.0538`, `rows_decayed_fraction` range `0.4894`-`0.4937`.

### Key takeaway (P2 confirmed)
- **P2 passes across every metric, layer, and frequency bucket:** at 1B tokens, both decayed arms stay strictly below the matched `off` control (`ratio_median`: `eager` < `lazy` < `off`, and the same ordering holds at L0, L17, and across rare, medium, and frequent tokens).
- Both decayed arms dip below random init during early training and in shallow layers (L0-L4 for `eager`, L0-L2 for `lazy`), then rise above init by 1B while remaining clearly below `off` (1B) and the unmatched 3B reference.
- `eager` decays all rows every step whereas `lazy` only decays active rows, producing the expected stronger rare-token shrinkage under `eager` (`0.0417`) than `lazy` (`0.0500`) and `off` (`0.0533`).

## Reproducible commands

### 1. Diagnostics per arm (weights only, CPU)

```bash
for mode in off eager lazy; do
  python scripts/ple_diagnostics.py --checkpoint runs/eval_1b/$mode/latest.pt \
    --token-counts analysis/token_counts_3b.npy --out analysis/modal_1b/p2_${mode}_1b.json
done
```

### 2. Side-by-side table (from committed JSONs)

```bash
python - <<'PY'
import json, os
rows = [("init", "analysis/p2_init_buckets.json")] + [
    (m, f"analysis/modal_1b/p2_{m}_1b.json") for m in ("off", "eager", "lazy")]
print(f"{'arm':<7}{'ratio_med':>10}{'L0':>9}{'L17':>9}{'rare':>9}{'medium':>9}{'frequent':>9}")
for name, path in rows:
    if not os.path.exists(path):
        print(f"{name:<7} (missing: {path})"); continue
    d = json.load(open(path)); by = d["ratio_median_by_layer"]
    print(f"{name:<7}{d['ratio_median']:>10.4f}{by[0]:>9.4f}{by[-1]:>9.4f}"
          f"{d['ratio_median_rare']:>9.4f}{d['ratio_median_medium']:>9.4f}{d['ratio_median_frequent']:>9.4f}")
PY
```

### 3. Ratio curve over training (from committed `metrics_<mode>_1b.jsonl`)

Each run's `metrics_<mode>_1b.jsonl` has a `ple_diagnostics` event every 250 steps with
`ratio_median`, `ratio_median_by_layer`, and `rows_decayed_fraction` (bucket medians come from step 1
because `scripts/modal_1b.py` does not pass `--ple-token-counts`).

```bash
python - <<'PY'
import json
for mode in ("off", "eager", "lazy"):
    p = f"analysis/modal_1b/metrics_{mode}_1b.jsonl"
    try: ev = [json.loads(l) for l in open(p)]
    except FileNotFoundError: print(mode, "missing"); continue
    print(mode, [(e["step"], round(e["ratio_median"], 4)) for e in ev if e.get("event") == "ple_diagnostics"])
PY
```
