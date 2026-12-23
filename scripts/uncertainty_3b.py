"""Equivalence (TOST) intervals and Holm multiplicity correction for the 3B RTX 3090 bootstraps.

Re-draws the exact paired sequence bootstrap of scripts/compare_bucket_ce.py (same seed, same
chunking) across the primary 3B arm comparisons (4 decay arms vs 3B off baseline + 2 matched-lambda
lazy vs eager ablations), checks exact agreement with compare_bucket_ce.paired_bootstrap, and adds:

* 90% percentile intervals for TOST equivalence against +-delta_min (alpha = 0.05).
* Two-sided bootstrap p-values and Holm step-down adjusted p-values across the 24-test family
  (6 pairs x rare/medium/frequent/total), plus secondary dose/cross comparisons reported separately.

SCOPE: validation-set sampling only (128 frozen sequences); single training seed (1337) per arm.
Note: off baseline bucket CE was scored on Colab NVIDIA L4 (bf16, sdpa+chunked; -0.000153 nat vs
official 3B validation CE), while the four 3090 arms were scored on RTX 3090 (bf16, flash+liger).

Usage:
    python3 scripts/uncertainty_3b.py --out analysis/vast_3090_3b/uncertainty_3b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_bucket_ce import load_report, paired_bootstrap  # noqa: E402
from uncertainty_1b import FAMILY_BUCKETS, bootstrap_draws, holm  # noqa: E402

PRIMARY_PAIRS = [
    ("off", "lazy_wd005"),
    ("off", "lazy_wd010"),
    ("off", "eager_wd005"),
    ("off", "eager_wd010"),
    ("eager_wd005", "lazy_wd005"),
    ("eager_wd010", "lazy_wd010"),
]

SECONDARY_PAIRS = [
    ("lazy_wd005", "lazy_wd010"),
    ("eager_wd005", "eager_wd010"),
    ("eager_wd005", "lazy_wd010"),
]


def evaluate_pair(a: dict, b: dict, label: str, resamples: int, seed: int, delta_min: float) -> dict:
    reference = paired_bootstrap(a, b, resamples, seed)
    names, draws = bootstrap_draws(a, b, resamples, seed)
    entry = {}
    for j, name in enumerate(names):
        ref = reference["results"][name]
        col = draws[:, j][~np.isnan(draws[:, j])]
        if ref["delta"] is None:
            continue
        lo95, hi95 = np.percentile(col, [2.5, 97.5])
        if abs(lo95 - ref["ci95"][0]) > 1e-12 or abs(hi95 - ref["ci95"][1]) > 1e-12:
            raise RuntimeError(f"{label}/{name}: draws do not reproduce compare_bucket_ce.py")
        p_lt, p_gt = float((col < 0).mean()), float((col > 0).mean())
        lo90, hi90 = np.percentile(col, [5, 95])
        entry[name] = {
            "delta": ref["delta"],
            "ci95": ref["ci95"],
            "ci90": [float(lo90), float(hi90)],
            "p_delta_lt_0": p_lt,
            "p_two_sided": min(1.0, 2.0 * min(p_lt, p_gt)),
            "inside_delta_min_90": bool(-delta_min < lo90 and hi90 < delta_min),
        }
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path("analysis/vast_3090_3b"))
    parser.add_argument("--off", type=Path, default=None, help="3B off baseline bucket-CE JSON")
    parser.add_argument("--delta-min", type=float, default=0.005)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "off": args.off or (args.dir / "baseline_3b_bucket_ce.json"),
        "lazy_wd005": args.dir / "3090_lazy_3b_wd005_1337" / "bucket_ce.json",
        "lazy_wd010": args.dir / "3090_lazy_3b_1337" / "bucket_ce.json",
        "eager_wd005": args.dir / "3090_eager_3b_wd005_1337" / "bucket_ce.json",
        "eager_wd010": args.dir / "3090_eager_3b_1337" / "bucket_ce.json",
    }
    reports = {m: load_report(p) for m, p in paths.items()}

    out = {
        "inputs": {m: str(p) for m, p in paths.items()},
        "backends": {
            m: {k: reports[m].get(k) for k in ("device", "dtype", "torch_version", "loss_backend_official")}
            for m in paths
        },
        "resamples": args.resamples,
        "seed": args.seed,
        "delta_min": args.delta_min,
        "scope": "validation-set sampling only; one training seed (1337) per arm; not seed variability",
        "pairs": {},
        "secondary_pairs": {},
        "family": {},
    }

    family_labels, family_p = [], []
    for a_name, b_name in PRIMARY_PAIRS:
        label = f"{b_name} - {a_name}"
        entry = evaluate_pair(reports[a_name], reports[b_name], label, args.resamples, args.seed, args.delta_min)
        out["pairs"][label] = entry
        for name in FAMILY_BUCKETS:
            if name in entry:
                family_labels.append(f"{label}/{name}")
                family_p.append(entry[name]["p_two_sided"])

    for label, p, adj in zip(family_labels, family_p, holm(family_p)):
        out["family"][label] = {"p_two_sided": p, "p_holm": adj}

    for a_name, b_name in SECONDARY_PAIRS:
        label = f"{b_name} - {a_name}"
        out["secondary_pairs"][label] = evaluate_pair(
            reports[a_name], reports[b_name], label, args.resamples, args.seed, args.delta_min
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== Primary 3B pairs (total CE) ===")
    for label, entry in out["pairs"].items():
        t = entry["total"]
        p_h = out["family"][f"{label}/total"]["p_holm"]
        print(
            f"{label:<26} delta={t['delta']:+.6f}  95%=[{t['ci95'][0]:+.6f}, {t['ci95'][1]:+.6f}]"
            f"  90%=[{t['ci90'][0]:+.6f}, {t['ci90'][1]:+.6f}]  TOST={str(t['inside_delta_min_90']):<5}  Holm={p_h:.4f}"
        )

    print("\n=== Significant or borderline items in 24-test Holm family (p_two_sided < 0.05) ===")
    for k, v in sorted(out["family"].items(), key=lambda kv: kv[1]["p_two_sided"]):
        if v["p_two_sided"] < 0.05:
            print(f"  {k:<38} p_two={v['p_two_sided']:.4f}  p_holm={v['p_holm']:.4f}")


if __name__ == "__main__":
    main()
