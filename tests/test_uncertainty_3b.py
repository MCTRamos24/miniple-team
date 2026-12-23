import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VAST = ROOT / "analysis" / "vast_3090_3b"


class TestUncertainty3B(unittest.TestCase):
    def test_committed_uncertainty_3b_reproduces(self):
        committed = json.loads((VAST / "uncertainty_3b.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "uncertainty_3b.json"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "uncertainty_3b.py"), "--out", str(out_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            recomputed = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(committed["pairs"], recomputed["pairs"])
        self.assertEqual(committed["secondary_pairs"], recomputed["secondary_pairs"])
        self.assertEqual(committed["family"], recomputed["family"])
        self.assertEqual(len(committed["family"]), 24)
        self.assertTrue(committed["pairs"]["lazy_wd005 - off"]["total"]["inside_delta_min_90"])
        self.assertTrue(committed["pairs"]["lazy_wd010 - off"]["total"]["inside_delta_min_90"])
        self.assertFalse(committed["pairs"]["eager_wd005 - off"]["total"]["inside_delta_min_90"])
        self.assertFalse(committed["pairs"]["eager_wd010 - off"]["total"]["inside_delta_min_90"])
        self.assertLess(committed["family"]["eager_wd010 - off/total"]["p_holm"], 0.05)


if __name__ == "__main__":
    unittest.main()
