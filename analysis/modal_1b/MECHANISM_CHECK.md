# P2 mechanism check at 1B tokens

P2: with PLE decay, the static/contextual RMS ratio should stay lower than without decay.
Run once the 1B checkpoints (`runs/eval_1b/<mode>/latest.pt`) are available locally.
Status: **not run** — commands only. No result below is measured.

## Matched comparison

The matched comparison is **off-1B vs eager-1B vs lazy-1B** (same seed 1337, 6103 steps,
999,915,520 tokens). The supplied baseline (`analysis/p2_baseline*.json`) is at **3B tokens**, so it is
NOT a matched comparison for 1B arms. `analysis/p2_init_buckets.json` is the random-init reference.

## 1. Diagnostics per arm (weights only, CPU)

```bash
for mode in eager lazy off; do
  python scripts/ple_diagnostics.py --checkpoint runs/eval_1b/$mode/latest.pt \
    --token-counts analysis/token_counts_3b.npy --out analysis/modal_1b/p2_${mode}_1b.json
done
```
(`off` only after the decay-off arm in `analysis/modal_1b/README.md` has been run.)

## 2. Side-by-side table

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
    print(f"{name:<7}{d['ratio_median']:>10.4f}{by[0]:>9.4f}{by[17]:>9.4f}"
          f"{d['ratio_median_rare']:>9.4f}{d['ratio_median_medium']:>9.4f}{d['ratio_median_frequent']:>9.4f}")
PY
```
Layer indices 0 and 17 assume an 18-layer model; check `len(ratio_median_by_layer)`.

## 3. Ratio curve over training

Each run's `metrics.jsonl` has a `ple_diagnostics` event at every validation (`--eval-interval 250`),
with `ratio_median` and `ratio_median_by_layer`, plus `rows_decayed_fraction`. **Caveat:** the 1B
launcher (`scripts/modal_1b.py` at origin/main 98f61c0) does not pass `--ple-token-counts`, and
`train.py` only adds bucket medians when it is given. So these events carry the overall and
per-layer ratios but **no** rare/medium/frequent medians; those come only from step 1. Curve:

```bash
python - <<'PY'
import json, sys
for mode in ("off", "eager", "lazy"):
    p = f"runs/eval_1b/{mode}/metrics.jsonl"
    try: ev = [json.loads(l) for l in open(p)]
    except FileNotFoundError: print(mode, "missing"); continue
    print(mode, [(e["step"], round(e["ratio_median"], 4)) for e in ev if e.get("event") == "ple_diagnostics"])
PY
```
(If `metrics.jsonl` was not downloaded with the checkpoint, fetch it from the run directory on the volume.)
