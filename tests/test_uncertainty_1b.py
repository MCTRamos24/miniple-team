"""Checks for scripts/uncertainty_1b.py (Holm adjustment, draw reproduction) and scripts/replicate_noise.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from uncertainty_1b import holm  # noqa: E402


class HolmTest(unittest.TestCase):
    def test_textbook_example(self):
        # m = 4: sorted p (0.01, 0.02, 0.03, 0.04) -> (0.04, 0.06, 0.06, 0.06), returned in input order.
        self.assertEqual([round(x, 10) for x in holm([0.03, 0.01, 0.04, 0.02])], [0.06, 0.04, 0.06, 0.06])

    def test_capped_at_one_and_monotone(self):
        adj = holm([0.5, 0.4, 0.9])
        self.assertTrue(all(a <= 1.0 for a in adj))
        self.assertEqual(adj, [1.0, 1.0, 1.0])


class CommittedEvidenceTest(unittest.TestCase):
    def run_script(self, script, out_name):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / out_name
            subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--out", str(out)],
                           cwd=ROOT, check=True, capture_output=True)
            return json.loads(out.read_text())

    def test_uncertainty_reproduces_committed_intervals(self):
        result = self.run_script("uncertainty_1b.py", "u.json")  # raises if 95% draws differ
        committed = json.loads((ROOT / "analysis/modal_1b/bootstrap_eager_vs_off.json").read_text())
        self.assertEqual(result["pairs"]["eager - off"]["total"]["ci95"], committed["results"]["total"]["ci95"])
        self.assertEqual(len(result["family"]), 12)

    def test_replicate_noise_uses_common_updates(self):
        result = self.run_script("replicate_noise.py", "r.json")
        updates = [row["update"] for row in result["per_update"]]
        self.assertEqual(updates, list(range(250, 3501, 250)))
        self.assertEqual(result["replicate_all"]["n"], 14)


if __name__ == "__main__":
    unittest.main()
