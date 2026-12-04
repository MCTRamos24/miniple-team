"""CPU checks for scripts/evaluate_bucket_ce.py on a tiny model and synthetic validation tokens."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_bucket_ce as ebc
from model import MiniPLE, MiniPLEConfig
from ple_decay import frequency_buckets, ple_component_stats
from train import MemmapTokenLoader, evaluate

V, T, SEQS = 32, 8, 6
CPU = torch.device("cpu")


def tiny_model():
    torch.manual_seed(1337)
    model = MiniPLE(MiniPLEConfig(
        vocab_size=V, max_seq_len=T, n_layers=1, d_model=8, d_ff=16, n_heads=2, n_kv_heads=1,
        head_dim=4, local_window=4, attention_pattern="G", ple_dim=4,
        attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=7))
    return model.eval()


def tiny_counts():
    g = torch.Generator().manual_seed(7)
    counts = torch.randint(1, 1000, (V,), generator=g)
    counts[::5] = 0  # unseen tokens
    return counts


class BucketCETests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "val.bin"
        rng = np.random.default_rng(0)
        self.tokens = rng.integers(0, V, SEQS * T + 5).astype(np.uint16)
        self.tokens.tofile(self.path)
        self.model, self.counts = tiny_model(), tiny_counts()

    def run_report(self, batch_size=3, row_chunk=5):
        loader = MemmapTokenLoader(self.path, batch_size, T, CPU, seed=1387)
        return ebc.bucket_losses(self.model, loader, self.counts, SEQS, CPU, torch.float32, row_chunk)

    def test_buckets_sum_to_total_and_match_official(self):
        report = self.run_report()
        self.assertEqual(sum(b["targets"] for b in report["buckets"].values()), SEQS * T)
        self.assertEqual(report["total"]["targets"], SEQS * T)
        self.assertAlmostEqual(sum(b["loss_sum"] for b in report["buckets"].values()),
                               report["total"]["loss_sum"], places=9)
        loader = MemmapTokenLoader(self.path, 3, T, CPU, seed=1387)
        official = evaluate(self.model, loader, SEQS, CPU, torch.float32)
        self.assertLessEqual(abs(report["total"]["ce"] - official), 1e-6)

    def test_per_bucket_ce_matches_independent_full_logit_computation(self):
        report = self.run_report()
        x = torch.from_numpy(self.tokens[:SEQS * T].astype(np.int64)).reshape(SEQS, T)
        y = torch.from_numpy(self.tokens[1:SEQS * T + 1].astype(np.int64)).reshape(SEQS, T)
        with torch.no_grad():
            logits = self.model(x, return_logits=True)["logits"]
        ce = F.cross_entropy(logits.reshape(-1, V).double(), y.reshape(-1), reduction="none")
        _, masks = frequency_buckets(self.counts)
        for name, mask in masks.items():
            sel = mask[y.reshape(-1)]
            got = report["buckets"][name]
            self.assertEqual(got["targets"], int(sel.sum()))
            self.assertAlmostEqual(got["loss_sum"], float(ce[sel].sum()), places=4)
        self.assertGreater(report["buckets"]["unseen"]["targets"], 0)  # test is not vacuous
        self.assertGreater(report["buckets"]["rare"]["targets"], 0)

    def test_thresholds_equal_ple_component_stats(self):
        stats = ple_component_stats(self.model, self.counts)
        report = self.run_report()
        self.assertEqual(report["bucket_thresholds"], stats["bucket_thresholds"])
        _, masks = frequency_buckets(self.counts)
        self.assertEqual({k: int(masks[k].sum()) for k in stats["bucket_sizes"]}, stats["bucket_sizes"])
        self.assertEqual(int(masks["unseen"].sum()), stats["unseen_tokens"])

    def test_independent_of_batch_size_and_row_chunk(self):
        base = self.run_report(batch_size=1, row_chunk=3)
        for bs, rc in ((2, 5), (6, 48), (4, 2048)):
            other = self.run_report(batch_size=bs, row_chunk=rc)
            for name in ebc.BUCKETS:
                self.assertEqual(base["buckets"][name]["targets"], other["buckets"][name]["targets"])
                self.assertAlmostEqual(base["buckets"][name]["loss_sum"],
                                       other["buckets"][name]["loss_sum"], places=4)

    def test_per_sequence_sums_equal_totals_and_ignore_batch_size(self):
        report = self.run_report(batch_size=2)
        ps = report["per_sequence"]
        self.assertEqual(ps["buckets"], list(ebc.BUCKETS))
        loss, tgt = np.array(ps["loss_sum"]), np.array(ps["targets"])
        self.assertEqual(loss.shape, (SEQS, len(ebc.BUCKETS)))
        self.assertTrue((tgt.sum(axis=1) == T).all())  # every sequence has T targets
        for j, name in enumerate(ebc.BUCKETS):
            self.assertEqual(int(tgt[:, j].sum()), report["buckets"][name]["targets"])
            self.assertAlmostEqual(float(loss[:, j].sum()), report["buckets"][name]["loss_sum"], places=9)
        self.assertAlmostEqual(float(loss.sum()), report["total"]["loss_sum"], places=9)
        for bs, rc in ((1, 3), (4, 48), (6, 2048)):
            other = self.run_report(batch_size=bs, row_chunk=rc)["per_sequence"]
            self.assertEqual(other["targets"], ps["targets"])
            np.testing.assert_allclose(other["loss_sum"], ps["loss_sum"], atol=1e-4)

    def test_per_sequence_rows_match_independent_computation(self):
        ps = self.run_report(batch_size=4)["per_sequence"]
        x = torch.from_numpy(self.tokens[:SEQS * T].astype(np.int64)).reshape(SEQS, T)
        y = torch.from_numpy(self.tokens[1:SEQS * T + 1].astype(np.int64)).reshape(SEQS, T)
        with torch.no_grad():
            logits = self.model(x, return_logits=True)["logits"]
        ce = F.cross_entropy(logits.reshape(-1, V).double(), y.reshape(-1), reduction="none").reshape(SEQS, T)
        _, masks = frequency_buckets(self.counts)
        for j, name in enumerate(ebc.BUCKETS):
            sel = masks[name][y]
            np.testing.assert_allclose(np.array(ps["loss_sum"])[:, j], (ce * sel).sum(dim=1).numpy(), atol=1e-4)
            self.assertEqual(np.array(ps["targets"])[:, j].tolist(), sel.sum(dim=1).tolist())

    def test_bad_counts_rejected_before_the_model_runs(self):
        for name, array in {
            "shape": np.ones(V, dtype=np.int64),
            "dtype": np.ones(32768, dtype=np.float32),
            "negative": -np.ones(32768, dtype=np.int64),
        }.items():
            path = Path(self.dir.name) / f"{name}.npy"
            np.save(path, array)
            argv = ["evaluate_bucket_ce.py", "--checkpoint", str(Path(self.dir.name) / "missing.pt"),
                    "--token-counts", str(path)]
            with patch.object(sys, "argv", argv), patch.object(ebc.torch, "load") as load:
                with self.assertRaises(ValueError, msg=name):
                    ebc.main()
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
