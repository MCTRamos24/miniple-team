"""Equivalence (TOST) intervals and a multiplicity correction for the 1B paired bootstraps.

Re-draws the exact paired sequence bootstrap of scripts/compare_bucket_ce.py (same seed, same
chunking) for the three arm pairs, and checks that its 95% intervals equal those of
compare_bucket_ce.paired_bootstrap before reporting anything. It then adds:

* 90% percentile intervals of the total Delta CE. A 90% interval inside (-delta_min, +delta_min)
  is the two one-sided tests (TOST) equivalence check at alpha = 0.05.
* Two-sided bootstrap p-values, p = 2 * min(P(Delta < 0), P(Delta > 0)), for the 12 intervals
  (3 pairs x rare/medium/frequent/total) and their Holm adjustment over that family.

SCOPE: validation-set sampling only (which 128 sequences are scored). Seed/training variability is
not included; see scripts/replicate_noise.py for the only run-to-run estimate available.

Usage (default inputs are the committed reports; pass --off to use a re-scored off report):
    python3 scripts/uncertainty_1b.py --out analysis/modal_1b/uncertainty_1b.json
    python3 scripts/uncertainty_1b.py --off analysis/modal_1b/off_bucket_ce_cpu.json \
        --out analysis/modal_1b/uncertainty_1b_cpu.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_bucket_ce import load_report, paired_bootstrap  # noqa: E402

FAMILY_BUCKETS = ("rare", "medium", "frequent", "total")


def bootstrap_draws(a: dict, b: dict, resamples: int, seed: int) -> tuple[list[str], np.ndarray]:
    """Same draw procedure as compare_bucket_ce.paired_bootstrap; columns = buckets + total."""
    names = list(a["per_sequence"]["buckets"]) + ["total"]

    def mats(report: dict) -> np.ndarray:
        loss = np.array(report["per_sequence"]["loss_sum"], dtype=np.float64)
        return np.concatenate([loss, loss.sum(axis=1, keepdims=True)], axis=1)

    loss_a, loss_b = mats(a), mats(b)
    t = np.array(a["per_sequence"]["targets"], dtype=np.float64)
    tgt = np.concatenate([t, t.sum(axis=1, keepdims=True)], axis=1)
    n_seq = tgt.shape[0]
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, resamples, 1000):
        idx = rng.integers(0, n_seq, size=(min(1000, resamples - start), n_seq))
        with np.errstate(divide="ignore", invalid="ignore"):
            n = tgt[idx].sum(axis=-2)
            draws.append(np.where(n > 0, (loss_b[idx].sum(axis=-2) - loss_a[idx].sum(axis=-2)) / n, np.nan))
    return names, np.concatenate(draws)


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path("analysis/modal_1b"))
    parser.add_argument("--off", type=Path, default=None, help="off bucket-CE report (default: <dir>/off_bucket_ce.json)")
    parser.add_argument("--delta-min", type=float, default=0.005, help="minimum effect proposed before training (PROPOSAL.md)")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = {m: args.dir / f"{m}_bucket_ce.json" for m in ("eager", "lazy")}
    paths["off"] = args.off or args.dir / "off_bucket_ce.json"
    reports = {m: load_report(p) for m, p in paths.items()}
    pairs = [("eager", "lazy"), ("off", "eager"), ("off", "lazy")]  # Delta = CE_second - CE_first

    out = {
        "inputs": {m: str(p) for m, p in paths.items()},
        "off_backend": {k: reports["off"].get(k) for k in ("device", "dtype", "torch_version")},
        "resamples": args.resamples, "seed": args.seed, "delta_min": args.delta_min,
        "scope": "validation-set sampling only; one training seed per arm; not seed variability",
        "pairs": {}, "family": {},
    }
    family_labels, family_p = [], []
    for a_name, b_name in pairs:
        label = f"{b_name} - {a_name}"
        a, b = reports[a_name], reports[b_name]
        reference = paired_bootstrap(a, b, args.resamples, args.seed)  # also checks comparability
        names, draws = bootstrap_draws(a, b, args.resamples, args.seed)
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
                "delta": ref["delta"], "ci95": ref["ci95"], "ci90": [float(lo90), float(hi90)],
                "p_delta_lt_0": p_lt, "p_two_sided": min(1.0, 2 * min(p_lt, p_gt)),
                "inside_delta_min_90": bool(-args.delta_min < lo90 and hi90 < args.delta_min),
            }
            if name in FAMILY_BUCKETS:
                family_labels.append(f"{label}/{name}")
                family_p.append(entry[name]["p_two_sided"])
        out["pairs"][label] = entry
    for label, p, adj in zip(family_labels, family_p, holm(family_p)):
        out["family"][label] = {"p_two_sided": p, "p_holm": adj}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for label, entry in out["pairs"].items():
        t = entry["total"]
        print(f"{label:<14} total {t['delta']:+.6f}  90% [{t['ci90'][0]:+.6f}, {t['ci90'][1]:+.6f}]"
              f"  inside +-{args.delta_min}: {t['inside_delta_min_90']}")
    best = min(out["family"].items(), key=lambda kv: kv[1]["p_two_sided"])
    print(f"smallest two-sided p: {best[0]} p={best[1]['p_two_sided']:.4f}, Holm-adjusted {best[1]['p_holm']:.4f}")


if __name__ == "__main__":
    main()
