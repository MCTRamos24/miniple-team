"""T6 (offline part): ple_component_stats and scripts/ple_diagnostics.py. CPU only."""
import contextlib
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import ple_diagnostics
from model import MiniPLE, MiniPLEConfig
from ple_decay import ple_component_stats

V, LAYERS, DIM, D_MODEL = 16, 2, 4, 8  # LAYERS * DIM == D_MODEL so proj can be the identity


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return MiniPLE(MiniPLEConfig(
        vocab_size=V, max_seq_len=8, n_layers=LAYERS, d_model=D_MODEL, d_ff=16,
        n_heads=2, n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="GL",
        ple_dim=DIM, attn_backend="sdpa", loss_backend="chunked"))


def reference(model):
    """Independent float64 NumPy implementation of spec section 10.2."""
    eps = model.cfg.rms_eps
    s = model.ple_embedding.weight.detach().double().numpy().reshape(V, LAYERS, DIM)
    t = model.token_embedding.weight.detach().double().numpy()
    g = model.ple_context_norm.weight.detach().double().numpy()
    w = model.ple_context_proj.weight.detach().double().numpy()  # (out, in)
    normed = t / np.sqrt((t ** 2).mean(axis=1, keepdims=True) + eps) * g
    c = (normed @ w.T).reshape(V, LAYERS, DIM)
    ratio = np.linalg.norm(s, axis=2) / np.maximum(np.linalg.norm(c, axis=2), 1e-12)
    return s, c, ratio


class ComponentStatsTests(unittest.TestCase):
    def check_against_reference(self, model, stats, rtol=1e-4):
        s, c, ratio = reference(model)
        self.assertAlmostEqual(stats["static_rms"], float(np.sqrt((s ** 2).mean())), delta=rtol * stats["static_rms"])
        self.assertAlmostEqual(stats["context_rms"], float(np.sqrt((c ** 2).mean())), delta=rtol * stats["context_rms"])
        for key, q in (("ratio_median", 50), ("ratio_p10", 10), ("ratio_p90", 90)):
            expected = float(np.percentile(ratio, q))
            self.assertAlmostEqual(stats[key], expected, delta=rtol * expected, msg=key)
        np.testing.assert_allclose(stats["ratio_median_by_layer"], np.median(ratio, axis=0), rtol=rtol)
        self.assertEqual(len(stats["ratio_median_by_layer"]), LAYERS)

    def test_hand_set_weights(self):
        model = tiny_model()
        with torch.no_grad():
            model.ple_context_proj.weight.copy_(torch.eye(D_MODEL))
            model.ple_context_norm.weight.fill_(1.0)
            model.token_embedding.weight.fill_(1.0)  # RMSNorm(1,...,1) = 1/sqrt(1+eps)
            for v in range(V):
                model.ple_embedding.weight[v].fill_(0.5 * (v + 1))
        stats = ple_component_stats(model)
        # ||S[v,l]|| = 0.5(v+1)*sqrt(4) = v+1 ; ||C[v,l]|| = sqrt(4)/sqrt(1+eps) ; ratio = (v+1)/2*sqrt(1+eps)
        k = np.sqrt(1 + model.cfg.rms_eps)
        self.assertAlmostEqual(stats["ratio_median"], float(np.median(np.arange(1, V + 1) / 2 * k)), places=5)
        self.assertAlmostEqual(stats["static_rms"], float(np.sqrt(np.mean((0.5 * np.arange(1, V + 1)) ** 2))), places=5)
        self.assertAlmostEqual(stats["context_rms"], 1 / k, places=5)
        self.check_against_reference(model, stats)

    def test_random_weights_match_direct_computation(self):
        for seed in (1, 2):
            model = tiny_model(seed)
            with torch.no_grad():  # make gain and projection non-trivial
                model.ple_context_norm.weight.uniform_(0.5, 2.0)
            self.check_against_reference(model, ple_component_stats(model))

    def test_deterministic_and_json_serialisable(self):
        model = tiny_model()
        first, second = ple_component_stats(model), ple_component_stats(model)
        self.assertEqual(first, second)
        json.dumps(first)
        self.assertEqual(set(first), {"static_rms", "context_rms", "ratio_median", "ratio_p10",
                                      "ratio_p90", "ratio_median_by_layer"})

    def test_no_side_effects_on_rng_grads_modes_or_weights(self):
        model = tiny_model()
        model.train()
        model.ple_embedding.weight.grad = torch.full_like(model.ple_embedding.weight, 0.25)
        before_state = {k: v.clone() for k, v in model.state_dict().items()}
        modes = [m.training for m in model.modules()]
        rng = torch.get_rng_state()
        ple_component_stats(model, torch.arange(V))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(torch.equal(model.ple_embedding.weight.grad, torch.full((V, LAYERS * DIM), 0.25)))
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if n != "ple_embedding.weight"))
        self.assertEqual([m.training for m in model.modules()], modes)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before_state[k]), k)

    def test_bf16_model_is_not_modified_and_gives_finite_float_result(self):
        model = tiny_model().to(torch.bfloat16)
        stats = ple_component_stats(model)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
        self.assertTrue(np.isfinite(stats["ratio_median"]))

    def test_bucket_keys_only_with_counts_and_match_numpy(self):
        model = tiny_model()
        self.assertNotIn("bucket_thresholds", ple_component_stats(model))
        counts = np.array([0, 0, 1, 1, 1, 2, 2, 2, 5, 5, 5, 9, 9, 9, 9, 9], dtype=np.int64)
        stats = ple_component_stats(model, torch.from_numpy(counts))
        _, _, ratio = reference(model)
        seen = counts > 0
        lo = np.percentile(counts[seen], 33, method="lower")
        hi = np.percentile(counts[seen], 67, method="lower")
        rare = seen & (counts <= lo)
        medium = seen & (counts > lo) & (counts <= hi)
        frequent = seen & (counts > hi)
        self.assertEqual(stats["bucket_thresholds"], [int(lo), int(hi)])
        self.assertEqual(stats["bucket_sizes"], {"rare": int(rare.sum()), "medium": int(medium.sum()),
                                                 "frequent": int(frequent.sum())})
        self.assertEqual(stats["unseen_tokens"], 2)
        self.assertEqual(stats["bucket_sizes"]["rare"] + stats["bucket_sizes"]["medium"]
                         + stats["bucket_sizes"]["frequent"], int(seen.sum()))
        for name, mask in (("rare", rare), ("medium", medium), ("frequent", frequent)):
            self.assertAlmostEqual(stats[f"ratio_median_{name}"], float(np.median(ratio[mask])),
                                   delta=1e-4 * float(np.median(ratio[mask])), msg=name)

    def test_all_unseen_counts_give_null_buckets(self):
        stats = ple_component_stats(tiny_model(), torch.zeros(V, dtype=torch.int64))
        self.assertEqual(stats["unseen_tokens"], V)
        self.assertEqual(stats["bucket_sizes"], {"rare": 0, "medium": 0, "frequent": 0})
        self.assertIsNone(stats["ratio_median_rare"])
        json.dumps(stats)

    def test_bad_token_counts_raise(self):
        model = tiny_model()
        for bad in (torch.zeros(V + 1, dtype=torch.int64), torch.zeros(V),  # shape / float dtype
                    torch.full((V,), -1, dtype=torch.int64), torch.zeros(V, 1, dtype=torch.int64)):
            with self.assertRaises(ValueError):
                ple_component_stats(model, bad)


class OfflineScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.model = tiny_model()
        self.ckpt = self.dir / "tiny.pt"
        torch.save({"model": self.model.state_dict(), "model_config": asdict(self.model.cfg), "step": 7}, self.ckpt)

    def test_writes_json_to_out_with_metadata(self):
        out = self.dir / "sub" / "stats.json"
        with contextlib.redirect_stdout(io.StringIO()):
            ple_diagnostics.main(["--checkpoint", str(self.ckpt), "--out", str(out)])
        report = json.loads(out.read_text())
        self.assertEqual(report["checkpoint"], str(self.ckpt))
        self.assertEqual(report["step"], 7)
        self.assertEqual(report["model_config"]["vocab_size"], V)
        expected = ple_component_stats(self.model)
        for key, value in expected.items():
            self.assertEqual(report[key], value, key)
        self.assertNotIn("bucket_thresholds", report)

    def test_prints_to_stdout_without_out_and_uses_token_counts(self):
        counts = np.arange(V, dtype=np.int64)
        np.save(self.dir / "counts.npy", counts)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            ple_diagnostics.main(["--checkpoint", str(self.ckpt), "--token-counts", str(self.dir / "counts.npy")])
        report = json.loads(buffer.getvalue())
        self.assertEqual(report["unseen_tokens"], 1)
        self.assertIn("bucket_thresholds", report)

    def test_missing_step_is_omitted_and_bad_counts_file_rejected(self):
        torch.save({"model": self.model.state_dict(), "model_config": asdict(self.model.cfg)}, self.ckpt)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            ple_diagnostics.main(["--checkpoint", str(self.ckpt)])
        self.assertNotIn("step", json.loads(buffer.getvalue()))
        np.save(self.dir / "bad.npy", np.zeros(V + 3, dtype=np.int64))
        with self.assertRaises(ValueError):
            ple_diagnostics.main(["--checkpoint", str(self.ckpt), "--token-counts", str(self.dir / "bad.npy")])


def tiny_config():
    return MiniPLEConfig(
        vocab_size=V, max_seq_len=8, n_layers=LAYERS, d_model=D_MODEL, d_ff=16,
        n_heads=2, n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="GL", ple_dim=DIM)


class FreshInitGuardTests(unittest.TestCase):
    """--fresh-init must build the train.py step-0 model and never touch a checkpoint."""

    def setUp(self):
        config_patch = mock.patch.object(ple_diagnostics, "MiniPLEConfig", tiny_config)
        load_patch = mock.patch.object(ple_diagnostics.torch, "load",
                                       side_effect=AssertionError("torch.load called"))
        config_patch.start()
        self.addCleanup(config_patch.stop)
        self.mocked = load_patch.start()  # the torch.load mock, for assert_not_called
        self.addCleanup(load_patch.stop)

    def run_cli(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            ple_diagnostics.main(argv)
        return json.loads(buffer.getvalue())

    def test_never_loads_and_is_labelled(self):
        report = self.run_cli(["--fresh-init"])
        self.mocked.assert_not_called()
        self.assertIsNone(report["checkpoint"])
        self.assertEqual(report["init"], "fresh")
        self.assertEqual(report["seed"], 1337)
        self.assertNotIn("step", report)
        self.assertEqual(report["model_config"]["vocab_size"], V)

    def test_stats_equal_train_py_seed_then_construct(self):
        report = self.run_cli(["--fresh-init"])
        torch.manual_seed(1337)  # train.py: seed, then MiniPLE(cfg) on CPU
        expected = ple_component_stats(MiniPLE(tiny_config()))
        for key, value in expected.items():
            self.assertEqual(report[key], value, key)

    def test_same_seed_identical_different_seed_differs(self):
        self.assertEqual(self.run_cli(["--fresh-init", "--seed", "3"]), self.run_cli(["--fresh-init", "--seed", "3"]))
        self.assertNotEqual(self.run_cli(["--fresh-init", "--seed", "3"])["static_rms"],
                            self.run_cli(["--fresh-init", "--seed", "4"])["static_rms"])

    def test_source_arguments_are_exclusive_and_checked_before_loading(self):
        for argv in ([], ["--checkpoint", "x.pt", "--fresh-init"], ["--checkpoint", "x.pt", "--seed", "1"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    ple_diagnostics.main(argv)
        self.mocked.assert_not_called()

    def test_token_counts_give_bucket_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.npy"
            np.save(path, np.arange(V, dtype=np.int64))  # token 0 unseen, the rest 1..V-1
            report = self.run_cli(["--fresh-init", "--token-counts", str(path)])
        self.mocked.assert_not_called()
        self.assertEqual(report["unseen_tokens"], 1)
        for key in ("bucket_thresholds", "bucket_sizes", "ratio_median_rare",
                    "ratio_median_medium", "ratio_median_frequent"):
            self.assertIn(key, report)
        self.assertEqual(sum(report["bucket_sizes"].values()), V - 1)


class CountTokensTests(unittest.TestCase):
    """--count-tokens on a tiny synthetic data dir: counts exactly the consumed prefixes."""

    VOCAB = 32768
    PREFIXES = {"stage1_l2.bin": 7, "decay_l2.bin": 5, "decay_l3_qa.bin": 3, "decay_l3_style.bin": 3}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.data = self.dir / "data"
        self.data.mkdir()
        (self.data / "metadata.json").write_text(json.dumps({"vocab_size": self.VOCAB}))
        rng = np.random.default_rng(0)
        self.files = {}
        for name, prefix in self.PREFIXES.items():  # prefix + 1 label + a tail that must not be counted
            tokens = rng.integers(0, 40, size=prefix + 4).astype(np.uint16)
            tokens[prefix:] = 32767  # tail-only id: proves the tail is excluded by default
            tokens.tofile(self.data / name)
            self.files[name] = tokens
        np.full(9, 5, dtype=np.uint16).tofile(self.data / "val_l2.bin")  # never counted
        self.metrics = self.dir / "metrics.jsonl"
        self.write_metrics(self.PREFIXES, self.PREFIXES)
        patcher = mock.patch.object(ple_diagnostics.torch, "load", side_effect=AssertionError("torch.load called"))
        self.load = patcher.start()
        self.addCleanup(patcher.stop)

    def write_metrics(self, *prefixes):
        events = [{"event": "start", "schedule": {"decay_required_tokens": p}} for p in prefixes]
        events.insert(1, {"event": "train", "step": 10, "loss": 9.0})
        self.metrics.write_text("".join(json.dumps(e) + "\n" for e in events))

    def run_cli(self, *extra):
        out = self.dir / "counts.npy"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            ple_diagnostics.main(["--count-tokens", str(self.data), "--metrics", str(self.metrics),
                                  "--out", str(out), *extra])
        return np.load(out), json.loads(buffer.getvalue())

    def test_counts_consumed_prefixes_only(self):
        counts, summary = self.run_cli()
        expected = np.bincount(np.concatenate([self.files[n][:p] for n, p in self.PREFIXES.items()]),
                               minlength=self.VOCAB)
        self.assertEqual((counts.dtype, counts.shape), (np.dtype(np.int64), (self.VOCAB,)))
        np.testing.assert_array_equal(counts, expected)
        self.assertEqual(counts[32767], 0)
        self.assertEqual(summary["total_tokens"], sum(self.PREFIXES.values()))
        self.assertEqual((summary["mode"], summary["files"]), ("consumed", self.PREFIXES))
        self.assertEqual(summary["unseen_tokens"], int((expected == 0).sum()))
        self.load.assert_not_called()

    def test_chunking_does_not_change_counts(self):
        whole, _ = self.run_cli()
        with mock.patch.object(ple_diagnostics, "CHUNK_TOKENS", 2):
            chunked, _ = self.run_cli()
        np.testing.assert_array_equal(whole, chunked)

    def test_whole_files_counts_every_training_token(self):
        counts, summary = self.run_cli("--whole-files")
        expected = np.bincount(np.concatenate(list(self.files.values())), minlength=self.VOCAB)
        np.testing.assert_array_equal(counts, expected)
        self.assertEqual(counts[32767], 4 * len(self.PREFIXES))
        self.assertEqual(summary["total_tokens"], sum(len(t) for t in self.files.values()))
        self.assertEqual(summary["mode"], "whole_files")

    def test_counts_feed_token_counts(self):
        counts, _ = self.run_cli()
        stats = ple_component_stats(MiniPLE(MiniPLEConfig(
            vocab_size=self.VOCAB, max_seq_len=8, n_layers=1, d_model=8, d_ff=16, n_heads=2, n_kv_heads=1,
            head_dim=4, local_window=4, attention_pattern="G", ple_dim=4)), torch.from_numpy(counts))
        self.assertEqual(stats["unseen_tokens"], int((counts == 0).sum()))

    def test_rejects_short_file_disagreeing_starts_and_out_of_vocab_ids(self):
        self.write_metrics({**self.PREFIXES, "decay_l2.bin": 9})  # file holds 9 tokens: no label left
        with self.assertRaises(ValueError):
            self.run_cli()
        self.write_metrics(self.PREFIXES, {**self.PREFIXES, "decay_l2.bin": 4})  # resumed run changed
        with self.assertRaises(ValueError):
            self.run_cli()
        self.write_metrics(self.PREFIXES)
        (self.data / "metadata.json").write_text(json.dumps({"vocab_size": 16}))
        with self.assertRaises(ValueError):
            self.run_cli()

    def test_argument_errors(self):
        for argv in (["--count-tokens", str(self.data)],  # no --out
                     ["--count-tokens", str(self.data), "--out", "x.npy", "--token-counts", "c.npy"],
                     ["--count-tokens", str(self.data), "--out", "x.npy", "--seed", "1"],
                     ["--fresh-init", "--whole-files"], ["--fresh-init", "--metrics", "m.jsonl"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    ple_diagnostics.main(argv)

    def test_default_metrics_is_the_baseline_budget(self):
        prefixes = ple_diagnostics.consumed_prefixes(ple_diagnostics.DEFAULT_METRICS)
        self.assertEqual(sum(prefixes.values()), 2_999_910_400)
        self.assertEqual(set(prefixes), set(self.PREFIXES))


if __name__ == "__main__":
    unittest.main()
