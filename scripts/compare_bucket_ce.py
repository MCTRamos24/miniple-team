"""Paired bootstrap of the validation-CE difference between two bucket-CE reports.

Input: two JSONs written by scripts/evaluate_bucket_ce.py (with "per_sequence" data).
Delta = CE_B - CE_A, for the total and for each target-frequency bucket, where each CE is the
ratio of sums over sequences (sum of loss / sum of targets). The 128 validation sequences are
resampled with replacement; the SAME sampled indices are applied to A and B (paired), and Delta
is recomputed. Reported: point Delta, 95% percentile interval, and P(Delta < 0).

SCOPE: this measures validation-set uncertainty only (which 128 sequences were drawn). It does
NOT measure seed/training variability (sigma_run): both reports come from one training run each.
A bucket with no targets is reported as null; a resample in which a bucket is empty is dropped
for that bucket (the count of valid resamples is reported).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PROVENANCE = ("validation_sha256", "token_counts_sha256", "thresholds", "sequences")


def load_report(path: Path) -> dict:
    report = json.loads(Path(path).read_text())
    ps = report.get("per_sequence")
    if not ps or "loss_sum" not in ps or "targets" not in ps:
        raise ValueError(f"{path}: no per_sequence data; re-run scripts/evaluate_bucket_ce.py")
    return report


def check_comparable(a: dict, b: dict) -> None:
    for key in PROVENANCE:
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError(f"reports differ in {key}: {a.get(key)!r} vs {b.get(key)!r}")
    if a["per_sequence"]["buckets"] != b["per_sequence"]["buckets"]:
        raise ValueError("per_sequence bucket names differ")
    n = np.array(a["per_sequence"]["loss_sum"]).shape[0]
    if n != a["sequences"] or np.array(b["per_sequence"]["loss_sum"]).shape[0] != n:
        raise ValueError("per_sequence row count does not match 'sequences'")
    if not np.array_equal(np.array(a["per_sequence"]["targets"]), np.array(b["per_sequence"]["targets"])):
        raise ValueError("per-sequence target counts differ: not the same validation targets")


def _delta(loss_a, tgt, loss_b):
    """Columns = buckets + total. Inputs (..., sequences, columns) summed over sequences."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = tgt.sum(axis=-2)
        return np.where(n > 0, (loss_b.sum(axis=-2) - loss_a.sum(axis=-2)) / n, np.nan)


def paired_bootstrap(a: dict, b: dict, resamples: int = 10000, seed: int = 1337) -> dict:
    check_comparable(a, b)
    names = list(a["per_sequence"]["buckets"]) + ["total"]

    def mats(report):
        loss = np.array(report["per_sequence"]["loss_sum"], dtype=np.float64)
        return np.concatenate([loss, loss.sum(axis=1, keepdims=True)], axis=1)

    loss_a, loss_b = mats(a), mats(b)
    t = np.array(a["per_sequence"]["targets"], dtype=np.int64)
    tgt = np.concatenate([t, t.sum(axis=1, keepdims=True)], axis=1).astype(np.float64)
    n_seq = tgt.shape[0]
    point = _delta(loss_a, tgt, loss_b)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, resamples, 1000):
        idx = rng.integers(0, n_seq, size=(min(1000, resamples - start), n_seq))  # shared by A and B
        draws.append(_delta(loss_a[idx], tgt[idx], loss_b[idx]))
    draws = np.concatenate(draws)
    out = {"resamples": resamples, "seed": seed, "sequences": n_seq,
           "scope": "validation-set sampling only; not seed variability (sigma_run)",
           "delta_definition": "CE_B - CE_A (ratio of sums over sequences)", "results": {}}
    for j, name in enumerate(names):
        col = draws[:, j]
        col = col[~np.isnan(col)]
        if tgt[:, j].sum() == 0 or col.size == 0:
            out["results"][name] = {"targets": 0, "delta": None, "ci95": None, "p_delta_lt_0": None,
                                    "valid_resamples": 0}
            continue
        lo, hi = np.percentile(col, [2.5, 97.5])
        out["results"][name] = {"targets": int(tgt[:, j].sum()), "delta": float(point[j]),
                                "ci95": [float(lo), float(hi)], "p_delta_lt_0": float((col < 0).mean()),
                                "valid_resamples": int(col.size)}
    return out


def format_table(result: dict) -> str:
    rows = [f"{'bucket':<10}{'targets':>10}{'delta':>13}{'95% CI':>28}{'P(d<0)':>9}"]
    for name, r in result["results"].items():
        if r["delta"] is None:
            rows.append(f"{name:<10}{r['targets']:>10}{'null':>13}")
        else:
            ci = f"[{r['ci95'][0]:+.6f}, {r['ci95'][1]:+.6f}]"
            rows.append(f"{name:<10}{r['targets']:>10}{r['delta']:>+13.6f}{ci:>28}{r['p_delta_lt_0']:>9.3f}")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    result = paired_bootstrap(load_report(args.a), load_report(args.b), args.resamples, args.seed)
    result.update({"a": str(args.a), "b": str(args.b)})
    print(f"Delta = CE_B - CE_A, A={args.a}, B={args.b}\n(validation-set uncertainty only; not seed variability)")
    print(format_table(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
