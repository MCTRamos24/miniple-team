"""T2-T4, T6, T7: PLE decay wiring in the training step, resume rules and diagnostics. CPU only."""
import contextlib
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ple_decay
import train
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW

V = 32


def tiny_config(**overrides):
    values = dict(vocab_size=V, max_seq_len=8, n_layers=2, d_model=8, d_ff=16, n_heads=2,
                  n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="GL", ple_dim=4,
                  attn_backend="sdpa", loss_backend="chunked")
    values.update(overrides)
    return MiniPLEConfig(**values)


def build(seed=0):
    torch.manual_seed(seed)
    model = MiniPLE(tiny_config())
    # Same construction as train.make_optimizer; AdamW LR != Muon LR on purpose.
    optimizer = MuonAdamW(model, lr=6e-3, muon_lr=8e-3, weight_decay=0.1, betas=(0.9, 0.95),
                          momentum=0.95, ns_steps=5, compile_ns=False)
    return model, optimizer


def batches(step, microbatches=4, low=0, high=V):
    g = torch.Generator().manual_seed(1000 + step)
    return [torch.randint(low, high, (2, 9), generator=g) for _ in range(microbatches)]


def lr_factor(step):
    return 1.0 if step < 3 else 1.0 - 0.1 * (step - 2)  # changes the LR as the WSD schedule does


def train_step(model, optimizer, step, mode=None, lam=0.1, data=None, before_hook=None):
    """train.py's step sequence. mode=None runs the unmodified code path (no hook lines at all)."""
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lr_factor(step)
    data = batches(step) if data is None else data
    for tokens in data:
        loss = model(tokens[:, :-1], tokens[:, 1:]) / len(data)
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    scaler.step(optimizer)
    rows = 0
    if mode is not None and mode != "off":
        scale_before = scaler.get_scale() if scaler.is_enabled() else None
    scaler.update()
    if mode is not None and mode != "off":
        if scale_before is None or scaler.get_scale() >= scale_before:
            if before_hook is not None:
                before_hook(model)
            rows = ple_decay.decay_after_optimizer_step(model, optimizer, mode, lam)
    optimizer.zero_grad(set_to_none=True)
    return rows


def params_equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


def optimizer_states_equal(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    tensors_a = [t for s in (sa["state"], sa["adamw"]["state"]) for v in s.values() for t in v.values()
                 if torch.is_tensor(t)]
    tensors_b = [t for s in (sb["state"], sb["adamw"]["state"]) for v in s.values() for t in v.values()
                 if torch.is_tensor(t)]
    return len(tensors_a) == len(tensors_b) and all(torch.equal(x, y) for x, y in zip(tensors_a, tensors_b))


class CliTests(unittest.TestCase):  # T2
    def parse(self, *flags):
        with mock.patch.object(sys, "argv", ["train.py", "--data-dir", "unused", *flags]):
            return train.parse_args()

    def test_defaults_keep_baseline_behaviour(self):
        args = self.parse()
        self.assertEqual((args.ple_decay, args.ple_weight_decay), ("off", 0.1))
        self.assertEqual(ple_decay.DEFAULT_WEIGHT_DECAY, args.ple_weight_decay)

    def test_flags_parse_and_unknown_mode_is_rejected(self):
        args = self.parse("--ple-decay", "lazy", "--ple-weight-decay", "0.05")
        self.assertEqual((args.ple_decay, args.ple_weight_decay), ("lazy", 0.05))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.parse("--ple-decay", "sometimes")

    def test_startup_validation(self):
        for mode in ple_decay.MODES:
            ple_decay.validate_settings(mode, 0.0)
            ple_decay.validate_settings(mode, 0.1)
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=bad):
                ple_decay.validate_settings("eager", bad)
        with self.assertRaises(ValueError):
            ple_decay.validate_settings("sometimes", 0.1)

    def test_negative_lambda_stops_main_before_the_model_is_built(self):
        args = self.parse("--ple-weight-decay", "-1")
        with mock.patch.object(train, "parse_args", return_value=args), \
                mock.patch.object(train, "load_metadata", return_value={}), \
                mock.patch.object(train, "validate_prepared_data"), \
                mock.patch.object(train, "MiniPLE", side_effect=AssertionError("model built")):
            with self.assertRaisesRegex(ValueError, "ple-weight-decay"):
                train.main()

    def test_startup_line_wording(self):
        self.assertEqual(ple_decay.summary_line("off", 0.1), "ple decay: off")
        self.assertEqual(ple_decay.summary_line("eager", 0.1), "ple decay: eager, lambda=0.1")
        self.assertEqual(ple_decay.summary_line("lazy", 0.05), "ple decay: lazy, lambda=0.05")


class HookTests(unittest.TestCase):  # T3
    def test_eager_one_step_matches_manual_computation(self):
        model, optimizer = build()
        reference, ref_opt = build()
        reference.load_state_dict(model.state_dict())
        self.assertEqual(train_step(model, optimizer, 0, "eager", 0.1), V)
        train_step(reference, ref_opt, 0)  # Adam/Muon step only
        eta = optimizer.param_groups[1]["lr"]
        self.assertNotEqual(eta, optimizer.param_groups[0]["lr"])  # the AdamW LR is the one used
        expected = reference.ple_embedding.weight * (1.0 - eta * 0.1)
        self.assertTrue(torch.equal(model.ple_embedding.weight, expected))
        for (name, p), q in zip(model.named_parameters(), reference.parameters()):
            if name != "ple_embedding.weight":
                self.assertTrue(torch.equal(p, q), name)

    def test_lazy_mask_covers_all_microbatches(self):
        model, optimizer = build()
        reference, ref_opt = build()
        reference.load_state_dict(model.state_dict())
        # Microbatches use disjoint token ranges: the mask must include rows from both.
        data = [torch.randint(0, 8, (2, 9)), torch.randint(16, 24, (2, 9))]
        seen = {}

        def capture(m):
            seen["rows"] = (m.ple_embedding.weight.grad != 0).any(dim=1).clone()

        rows = train_step(model, optimizer, 0, "lazy", 0.1, data=data, before_hook=capture)
        train_step(reference, ref_opt, 0, data=data)
        touched = seen["rows"]
        self.assertEqual(rows, int(touched.sum()))
        self.assertTrue(touched[:8].any() and touched[16:24].any())
        self.assertFalse(touched[8:16].any() or touched[24:].any())
        factor = 1.0 - optimizer.param_groups[1]["lr"] * 0.1
        new, old = model.ple_embedding.weight, reference.ple_embedding.weight
        self.assertTrue(torch.equal(new[~touched], old[~touched]))
        self.assertTrue(torch.equal(new[touched], old[touched] * factor))

    def test_hook_reads_the_scheduled_adamw_lr(self):
        model, optimizer = build()
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * 0.25
        self.assertEqual(ple_decay.adamw_lr(optimizer, model.ple_embedding.weight), 6e-3 * 0.25)

    def test_hook_must_run_before_zero_grad(self):
        model, optimizer = build()
        seen = {}
        train_step(model, optimizer, 0, "lazy", 0.1,
                   before_hook=lambda m: seen.setdefault("grad", m.ple_embedding.weight.grad))
        self.assertIsNotNone(seen["grad"])
        # After zero_grad(set_to_none=True) the mask is gone: lazy would decay nothing.
        self.assertIsNone(model.ple_embedding.weight.grad)
        self.assertEqual(ple_decay.decay_after_optimizer_step(model, optimizer, "lazy", 0.1), 0)

    def test_wrong_optimizer_layout_is_rejected(self):
        model, optimizer = build()
        other = torch.nn.Parameter(torch.zeros(2, 2))
        with self.assertRaises(RuntimeError):
            ple_decay.adamw_lr(optimizer, other)


class ResumeTests(unittest.TestCase):  # T4
    def test_compatibility_rules(self):
        check = ple_decay.check_resume_compatible
        for current in ("lazy", "off"):
            with self.assertRaises(ValueError):
                check({"ple_decay": "eager", "ple_weight_decay": 0.1}, current, 0.1)
        with self.assertRaises(ValueError):  # baseline checkpoint (no keys) is "off"
            check({"weight_decay": 0.1}, "eager", 0.1)
        check({"weight_decay": 0.1}, "off", 0.1)
        check({}, "off", 0.5)  # lambda is not compared when off
        check({"ple_decay": "off", "ple_weight_decay": 0.3}, "off", 0.1)
        with self.assertRaises(ValueError):
            check({"ple_decay": "eager", "ple_weight_decay": 0.1}, "eager", 0.05)
        with self.assertRaises(ValueError):  # missing lambda means the default 0.1
            check({"ple_decay": "lazy"}, "lazy", 0.2)
        check({"ple_decay": "lazy"}, "lazy", 0.1)

    def test_save_load_in_the_middle_is_bit_identical(self):
        for mode in ("eager", "lazy"):
            model, optimizer = build()
            for step in range(6):
                train_step(model, optimizer, step, mode)
            first, first_opt = build()
            for step in range(3):
                train_step(first, first_opt, step, mode)
            buffer = io.BytesIO()
            torch.save({"model": first.state_dict(), "optimizer": first_opt.state_dict()}, buffer)
            buffer.seek(0)
            state = torch.load(buffer, weights_only=False)
            resumed, resumed_opt = build(seed=99)  # different init, overwritten by the checkpoint
            resumed.load_state_dict(state["model"])
            resumed_opt.load_state_dict(state["optimizer"])
            for step in range(3, 6):
                train_step(resumed, resumed_opt, step, mode)
            self.assertTrue(params_equal(model, resumed), mode)
            self.assertTrue(optimizer_states_equal(optimizer, resumed_opt), mode)


class FractionTests(unittest.TestCase):  # T6 (rows_decayed_fraction, spec 10.4)
    def window(self, mode):
        model, optimizer = build()
        rows = sum(train_step(model, optimizer, step, mode, data=batches(step, low=0, high=12))
                   for step in range(3))
        return ple_decay.rows_decayed_fraction(rows, 3, V)

    def test_fraction_by_mode(self):
        self.assertEqual(self.window("off"), 0.0)
        self.assertEqual(self.window("eager"), 1.0)
        lazy = self.window("lazy")
        self.assertTrue(0.0 < lazy < 1.0, lazy)
        self.assertEqual(ple_decay.rows_decayed_fraction(5, 0, V), 0.0)


class FlagOffEquivalenceTests(unittest.TestCase):  # T7.1
    def test_fifty_steps_off_is_bit_identical_to_unmodified_step(self):
        a, opt_a = build()
        b, opt_b = build()
        for step in range(50):
            train_step(a, opt_a, step % 6)                # unmodified sequence
            train_step(b, opt_b, step % 6, mode="off")    # with the hook wiring, mode off
        self.assertTrue(params_equal(a, b))
        self.assertTrue(optimizer_states_equal(opt_a, opt_b))


class TokenCountsFileTests(unittest.TestCase):  # Lacuna 1: --ple-token-counts loader
    def write(self, array):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "counts.npy"
        np.save(path, array)
        return path

    def test_valid_file_is_read_as_int64(self):
        array = np.arange(V, dtype=np.uint32)
        counts = ple_decay.load_token_counts(self.write(array), V)
        self.assertEqual(counts.dtype, torch.int64)
        self.assertEqual(counts.tolist(), array.tolist())

    def test_bad_files_are_rejected(self):
        bad = {"wrong length": np.zeros(V - 1, dtype=np.int64),
               "2-D": np.zeros((V, 1), dtype=np.int64),
               "float": np.zeros(V, dtype=np.float32),
               "negative": np.full(V, -1, dtype=np.int64)}
        for name, array in bad.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "--ple-token-counts"):
                ple_decay.load_token_counts(self.write(array), V)


@dataclasses.dataclass
class TrainerTinyConfig(MiniPLEConfig):
    n_layers: int = 2
    d_model: int = 16
    d_ff: int = 32
    n_heads: int = 2
    n_kv_heads: int = 1
    head_dim: int = 8
    local_window: int = 16
    attention_pattern: str = "GL"
    ple_dim: int = 8


class TrainerLevelTests(unittest.TestCase):  # T3/T4/T6 through train.main() on CPU
    """Real train.main() with the frozen validation/tokenizer and tiny random training streams."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        data = cls.root / "data"
        data.mkdir()
        shutil.copy(ROOT / "baselines/validation/val_l2.bin", data / "val_l2.bin")
        shutil.copy(ROOT / "baselines/validation/tokenizer.json", data / "tokenizer.json")
        rng = np.random.default_rng(0)
        files = {}
        for name in ("stage1_l2.bin", "decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin"):
            tokens = rng.integers(0, 2048, size=20_000, dtype=np.uint16)
            tokens.tofile(data / name)
            files[name] = len(tokens)
        files["val_l2.bin"] = (data / "val_l2.bin").stat().st_size // 2
        (data / "metadata.json").write_text(json.dumps({
            "format_version": 2, "packing": {"split_documents_across_output_files": False},
            "vocab_size": 32768,
            "tokenizer": {"local_file": "tokenizer.json",
                          "sha256": hashlib.sha256((data / "tokenizer.json").read_bytes()).hexdigest()},
            "files": files,
            "curriculum": {
                "stable_l3_mix": {"Ultra-FineWeb L2": 0.75, "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                                  "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125},
                "decay_l3_mix": {"Ultra-FineWeb L2": 0.5, "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
                                 "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25}},
            "mix_start_tokens": 512}))
        cls.common = ["--data-dir", str(data), "--stage1-tokens", "1536", "--decay-tokens", "512",
                      "--mix-start-tokens", "512", "--micro-batch", "2", "--grad-accum", "4",
                      "--seq-len", "32", "--warmup-tokens", "256", "--device", "cpu", "--dtype", "fp32",
                      "--attn", "sdpa", "--loss-backend", "chunked", "--log-interval", "1",
                      "--eval-interval", "4", "--eval-sequences", "2", "--save-interval", "4"]
        cls.runs = {mode: cls.train_run(f"full_{mode}", "--ple-decay", mode) for mode in ("eager", "lazy")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def train_run(cls, name, *flags):
        out = cls.root / name
        argv = ["train.py", *cls.common, "--out-dir", str(out), *flags]
        stdout = io.StringIO()
        with mock.patch.object(train, "MiniPLEConfig", TrainerTinyConfig), \
                mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            train.main()
        return out, stdout.getvalue()

    def events(self, out, kind):
        return [r for r in map(json.loads, (out / "metrics.jsonl").read_text().splitlines())
                if r["event"] == kind]

    def test_bounded_run_saves_resumable_checkpoint_without_changing_schedule(self):
        out, _ = self.train_run("bounded_eager", "--ple-decay", "eager", "--stop-after-steps", "3")
        self.assertEqual(self.events(out, "stopped")[0]["step"], 3)
        self.assertEqual(self.events(out, "diagnostic_validation")[0]["step"], 3)
        self.assertFalse((out / "final_l3_mix.pt").exists())
        resumed, _ = self.train_run("bounded_resume", "--ple-decay", "eager", "--resume", str(out / "latest.pt"))
        expected = torch.load(self.runs["eager"][0] / "final_l3_mix.pt", weights_only=False)["model"]
        actual = torch.load(resumed / "final_l3_mix.pt", weights_only=False)["model"]
        self.assertEqual(expected.keys(), actual.keys())
        self.assertTrue(all(torch.equal(expected[key], actual[key]) for key in expected))

    def test_startup_line_and_diagnostics_events(self):
        for mode, expected in (("eager", 1.0), ("lazy", None)):
            out, log = self.runs[mode]
            self.assertIn(f"ple decay: {mode}, lambda=0.1\n", log)
            records = self.events(out, "ple_diagnostics")
            self.assertEqual([r["step"] for r in records], [4, 8])
            for r in records:
                for key in ("tokens", "static_rms", "context_rms", "ratio_median", "ratio_p10", "ratio_p90",
                            "ratio_median_by_layer", "ple_decay", "ple_weight_decay", "rows_decayed_fraction"):
                    self.assertIn(key, r)
                self.assertEqual(len(r["ratio_median_by_layer"]), TrainerTinyConfig.n_layers)
                if expected is None:
                    self.assertTrue(0.0 < r["rows_decayed_fraction"] < 1.0)
                else:
                    self.assertEqual(r["rows_decayed_fraction"], expected)

    def test_fraction_is_per_window_and_reset_after_each_log(self):
        real, calls = ple_decay.decay_after_optimizer_step, []

        def counted(*args):
            real(*args)
            calls.append(None)
            return len(calls)  # known per-step counts 1, 2, ..., 8

        with mock.patch.object(ple_decay, "decay_after_optimizer_step", side_effect=counted):
            out, _ = self.train_run("counted", "--ple-decay", "eager")
        vocab = 32768
        fractions = [r["rows_decayed_fraction"] for r in self.events(out, "ple_diagnostics")]
        self.assertEqual(len(calls), 8)
        self.assertEqual(fractions, [(1 + 2 + 3 + 4) / (4 * vocab), (5 + 6 + 7 + 8) / (4 * vocab)])

    def test_resume_is_bit_identical_and_mode_changes_are_refused(self):
        out, _ = self.runs["lazy"]
        resumed, _ = self.train_run("resumed_lazy", "--ple-decay", "lazy", "--resume", str(out / "mix_start.pt"))
        a = torch.load(out / "final_l3_mix.pt", weights_only=False)["model"]
        b = torch.load(resumed / "final_l3_mix.pt", weights_only=False)["model"]
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        for flags in (["--ple-decay", "eager"], [], ["--ple-decay", "lazy", "--ple-weight-decay", "0.2"]):
            with self.assertRaisesRegex(ValueError, "Resume PLE", msg=flags):
                self.train_run("refused", *flags, "--resume", str(out / "mix_start.pt"))

    def counts_file(self, name, array):
        path = self.root / name
        np.save(path, array)
        return path

    def test_token_counts_add_buckets_and_leave_training_unchanged(self):
        counts = np.random.default_rng(1).integers(1, 50, size=32768).astype(np.int64)
        counts[:100] = 0  # some unseen tokens
        path = self.counts_file("counts.npy", counts)
        out, log = self.train_run("counts_eager", "--ple-decay", "eager", "--ple-token-counts", str(path))
        reference, _ = self.runs["eager"]
        a = torch.load(reference / "final_l3_mix.pt", weights_only=False)["model"]
        ckpt = torch.load(out / "final_l3_mix.pt", weights_only=False)
        self.assertTrue(all(torch.equal(a[k], ckpt["model"][k]) for k in a))  # logging only

        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertIn(f"(sha256 {sha})", log)
        self.assertEqual(self.events(out, "start")[0]["ple_token_counts_sha256"], sha)
        self.assertNotIn("ple_token_counts_sha256", self.events(reference, "start")[0])
        records = self.events(out, "ple_diagnostics")
        self.assertEqual([r["step"] for r in records], [4, 8])
        for r in records:
            self.assertEqual(r["unseen_tokens"], 100)
            self.assertEqual(sum(r["bucket_sizes"].values()), 32768 - 100)
        for r in self.events(reference, "ple_diagnostics"):
            self.assertNotIn("ratio_median_frequent", r)

        # The last event is computed on the final weights: recompute it independently of the trainer.
        model = MiniPLE(MiniPLEConfig.from_checkpoint(ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        expected = ple_decay.ple_component_stats(model, torch.from_numpy(counts))
        for key in ("ratio_median_rare", "ratio_median_medium", "ratio_median_frequent",
                    "bucket_thresholds", "ratio_median"):
            self.assertEqual(records[-1][key], expected[key], msg=key)

    def test_bad_token_counts_fail_before_training(self):
        path = self.counts_file("short.npy", np.zeros(100, dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "--ple-token-counts"):
            self.train_run("bad_counts", "--ple-token-counts", str(path))
        self.assertFalse((self.root / "bad_counts" / "metrics.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
