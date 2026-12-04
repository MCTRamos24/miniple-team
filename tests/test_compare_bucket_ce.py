"""CPU checks for scripts/compare_bucket_ce.py on synthetic per-sequence reports."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_bucket_ce as cbc

N, NAMES = 16, ["rare", "medium", "frequent", "unseen"]


def make_report(seed=0, shift=0.0):
    targets = np.random.default_rng(99).integers(0, 6, (N, 4))  # same validation targets for all arms
    targets[:, 3] = 0  # empty "unseen" bucket
    base = np.random.default_rng(seed).uniform(2, 4, (N, 4))
    loss = (base + shift) * targets
    return {"validation_sha256": "v", "token_counts_sha256": "t", "thresholds": [3, 9], "sequences": N,
            "per_sequence": {"buckets": NAMES, "loss_sum": loss.tolist(), "targets": targets.tolist()}}


class CompareTests(unittest.TestCase):
    def test_identical_inputs_give_zero_delta_and_zero_ci(self):
        a = make_report()
        res = cbc.paired_bootstrap(a, copy.deepcopy(a), resamples=200)
        for name in ("rare", "medium", "frequent", "total"):
            r = res["results"][name]
            self.assertEqual(r["delta"], 0.0)
            self.assertEqual(r["ci95"], [0.0, 0.0])
            self.assertEqual(r["p_delta_lt_0"], 0.0)
        self.assertIsNone(res["results"]["unseen"]["delta"])

    def test_constant_shift_is_recovered(self):
        a, b = make_report(), make_report(shift=0.25)  # same base draws, +0.25 per target
        res = cbc.paired_bootstrap(a, b, resamples=500)
        for name in ("rare", "medium", "frequent", "total"):
            r = res["results"][name]
            self.assertAlmostEqual(r["delta"], 0.25, places=9)
            self.assertAlmostEqual(r["ci95"][0], 0.25, places=9)
            self.assertAlmostEqual(r["ci95"][1], 0.25, places=9)
        self.assertEqual(res["results"]["total"]["p_delta_lt_0"], 0.0)

    def test_seed_reproducible_and_seed_matters(self):
        a, b = make_report(0), make_report(1)
        r1 = cbc.paired_bootstrap(a, b, 300, seed=5)
        self.assertEqual(r1, cbc.paired_bootstrap(a, b, 300, seed=5))
        self.assertNotEqual(r1["results"]["total"]["ci95"], cbc.paired_bootstrap(a, b, 300, seed=6)["results"]["total"]["ci95"])

    def test_mismatched_provenance_refused(self):
        a = make_report()
        for key, value in (("validation_sha256", "x"), ("token_counts_sha256", "x"),
                           ("thresholds", [1, 2]), ("sequences", N + 1)):
            b = copy.deepcopy(a)
            b[key] = value
            with self.assertRaises(ValueError, msg=key):
                cbc.paired_bootstrap(a, b, 10)
        b = copy.deepcopy(a)
        b["per_sequence"]["targets"][0][0] += 1
        with self.assertRaises(ValueError):
            cbc.paired_bootstrap(a, b, 10)

    def test_missing_per_sequence_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.json"
            path.write_text(json.dumps({"total": {}}))
            with self.assertRaises(ValueError):
                cbc.load_report(path)

    def test_resampling_is_paired(self):
        # A has loss only in sequence i, B the mirror: pairing makes delta depend on shared indices.
        a, b = make_report(0), make_report(0)
        a["per_sequence"]["loss_sum"] = (np.eye(N)[:, [0]] * np.ones((N, 4))).tolist()
        b["per_sequence"]["loss_sum"] = (np.eye(N)[:, [0]] * 3 * np.ones((N, 4))).tolist()
        res = cbc.paired_bootstrap(a, b, 400)["results"]["total"]
        # with shared indices B-A loss = 2*A loss, so Delta = 2 * CE_A in every resample (>= 0, never < 0).
        self.assertGreaterEqual(res["ci95"][0], 0.0)
        self.assertEqual(res["p_delta_lt_0"], 0.0)
        # direct check: the same index matrix is used for both arms
        seen = []
        orig = cbc._delta
        def spy(la, t, lb):
            seen.append((la.shape, lb.shape))
            return orig(la, t, lb)
        with patch.object(cbc, "_delta", spy):
            cbc.paired_bootstrap(a, b, 50)
        self.assertTrue(all(x == y for x, y in seen))

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            pa, pb, out = (Path(d) / n for n in ("a.json", "b.json", "o.json"))
            pa.write_text(json.dumps(make_report(0)))
            pb.write_text(json.dumps(make_report(1)))
            with patch.object(sys, "argv", ["c", str(pa), str(pb), "--resamples", "50", "--out", str(out)]):
                cbc.main()
            self.assertIn("total", json.loads(out.read_text())["results"])


if __name__ == "__main__":
    unittest.main()
