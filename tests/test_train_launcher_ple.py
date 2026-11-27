"""T5: PLE_DECAY / PLE_WEIGHT_DECAY in scripts/train.sh, with inert stand-ins as in check_starter.py."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherPleDecayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="miniple-ple-launch-")
        self.addCleanup(self.tmp.cleanup)
        root = self.root = Path(self.tmp.name)
        (root / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/train.sh", root / "scripts/train.sh")
        bindir = root / ".venv/bin"
        bindir.mkdir(parents=True)
        (bindir / "python").write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
        (bindir / "nvidia-smi").write_text(
            '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n')
        (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
        for file in bindir.iterdir():
            file.chmod(0o755)
        reference = root / "baselines/validation"
        reference.mkdir(parents=True)
        (reference / "val_l2.bin").touch()
        (reference / "tokenizer.json").touch()
        data = root / "data/ultrafineweb_3b"
        data.mkdir(parents=True)
        (data / "metadata.json").write_text("{}")  # skip the (mocked) preparation step
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("PYTHON", "OUT_DIR", "DATA_DIR", "STAGE1_TOKENS", "DECAY_TOKENS",
                                 "MIX_START_TOKENS", "WARMUP_TOKENS", "GPU_ID", "SEED",
                                 "PLE_DECAY", "PLE_WEIGHT_DECAY", "PLE_TOKEN_COUNTS")}
        self.env["PATH"] = str(bindir) + os.pathsep + self.env["PATH"]
        self.runs = 0

    def train_argv(self, *extra, **env):
        self.runs += 1
        log = self.root / f"calls{self.runs}.jsonl"
        run_env = dict(self.env, CALL_LOG=str(log), OUT_DIR=f"runs/r{self.runs}", **env)
        subprocess.run(["bash", str(self.root / "scripts/train.sh"), *extra], env=run_env,
                       check=True, capture_output=True, text=True)
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        argv = next(c for c in calls if "train.py" in c and "--validate-data-only" not in c)
        argv[argv.index("--out-dir") + 1] = "OUT"  # each run needs its own OUT_DIR
        return argv

    def test_unset_and_off_keep_the_command_unchanged(self):
        baseline = self.train_argv()
        self.assertNotIn("--ple-decay", baseline)
        self.assertNotIn("--ple-weight-decay", baseline)
        self.assertEqual(self.train_argv(PLE_DECAY="off"), baseline)
        self.assertEqual(self.train_argv(PLE_DECAY="", PLE_WEIGHT_DECAY="0.5"), baseline)

    def test_flags_are_appended_before_resume(self):
        checkpoint = self.root / "ckpt.pt"
        checkpoint.touch()
        argv = self.train_argv("--resume", str(checkpoint), PLE_DECAY="lazy", PLE_WEIGHT_DECAY="0.05")
        self.assertEqual(argv[-2:], ["--resume", str(checkpoint)])
        self.assertEqual(argv[argv.index("--ple-decay") + 1], "lazy")
        self.assertEqual(argv[argv.index("--ple-weight-decay") + 1], "0.05")
        self.assertLess(argv.index("--ple-weight-decay"), argv.index("--resume"))

    def test_lambda_defaults_to_point_one(self):
        argv = self.train_argv(PLE_DECAY="eager")
        self.assertEqual(argv[argv.index("--ple-decay") + 1:argv.index("--ple-decay") + 4],
                         ["eager", "--ple-weight-decay", "0.1"])
        self.assertEqual(argv[-1], "0.1")  # nothing else follows without --resume

    def test_seed_defaults_to_1337_and_can_be_overridden(self):
        baseline = self.train_argv()
        self.assertEqual(baseline[baseline.index("--seed") + 1], "1337")
        repeat = self.train_argv(SEED="1338")
        self.assertEqual(repeat[repeat.index("--seed") + 1], "1338")
        repeat[repeat.index("--seed") + 1] = "1337"
        self.assertEqual(repeat, baseline)  # nothing else changes

    def test_token_counts_are_forwarded_in_any_mode(self):
        baseline = self.train_argv()
        self.assertNotIn("--ple-token-counts", baseline)
        off = self.train_argv(PLE_TOKEN_COUNTS="analysis/counts.npy")
        self.assertEqual(off[:len(baseline)], baseline)  # only appended, nothing else changes
        self.assertEqual(off[len(baseline):], ["--ple-token-counts", "analysis/counts.npy"])
        checkpoint = self.root / "ckpt.pt"
        checkpoint.touch()
        argv = self.train_argv("--resume", str(checkpoint), PLE_DECAY="eager", PLE_TOKEN_COUNTS="c.npy")
        self.assertEqual(argv[-4:], ["--ple-token-counts", "c.npy", "--resume", str(checkpoint)])


if __name__ == "__main__":
    unittest.main()
