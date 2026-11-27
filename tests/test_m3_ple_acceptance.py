"""Independent Member 3 acceptance test suite for selective static PLE weight decay.

Derived strictly from the public contract in docs/member2_spec.md and Table 8 of
the team strategy, without inspecting Member 2's self-check tests.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
import ple_decay
from train import save_checkpoint


def make_tiny_config(vocab_size: int = 32, max_seq_len: int = 16) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        n_layers=2,
        d_model=16,
        d_ff=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=4,
        local_window=8,
        attention_pattern="GL",
        ple_dim=4,
        attn_backend="sdpa",
        loss_backend="chunked",
        ce_chunk_size=16,
    )


class ArchitectureAndOptimizerContractTests(unittest.TestCase):
    def test_full_model_parameter_count_and_optimizer_groups_unchanged(self):
        model = MiniPLE()
        self.assertEqual(model.num_parameters(), 146_496_016)
        opt = MuonAdamW(
            model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["kind"], "muon")
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.1)
        self.assertEqual(opt.param_groups[1]["kind"], "adamw")
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        ple_weight = model.ple_embedding.weight
        self.assertTrue(any(p is ple_weight for p in opt.param_groups[1]["params"]))
        self.assertFalse(any(p is ple_weight for p in opt.param_groups[0]["params"]))


class ApplyPleDecayContractTests(unittest.TestCase):
    def test_off_and_zero_lambda_leave_weight_bit_identical(self):
        torch.manual_seed(0)
        w = torch.randn(12, 8, dtype=torch.float32, requires_grad=True)
        grad = torch.randn_like(w)
        before = w.detach().clone()
        ptr = w.data_ptr()

        for mode, wd in (("off", 0.1), ("eager", 0.0), ("lazy", 0.0)):
            n = ple_decay.apply_ple_decay(w, grad, lr=0.05, weight_decay=wd, mode=mode)
            self.assertEqual(n, 0)
            self.assertTrue(torch.equal(w.detach(), before))
            self.assertEqual(w.data_ptr(), ptr)
            self.assertEqual(w.dtype, torch.float32)

    def test_eager_decays_all_rows_in_place_without_autograd(self):
        torch.manual_seed(1)
        w = torch.randn(10, 12, dtype=torch.float32, requires_grad=True)
        expected = w.detach().clone().mul_(1.0 - 0.02 * 0.15)
        ptr = w.data_ptr()

        n = ple_decay.apply_ple_decay(w, None, lr=0.02, weight_decay=0.15, mode="eager")
        self.assertEqual(n, 10)
        self.assertEqual(w.data_ptr(), ptr)
        self.assertIsNone(w.grad_fn)
        self.assertTrue(torch.equal(w.detach(), expected))

    def test_lazy_uses_full_row_mask_and_preserves_zero_grad_rows(self):
        torch.manual_seed(2)
        v, width = 8, 16
        w = torch.randn(v, width, dtype=torch.float32)
        before = w.clone()

        # None grad -> no rows decayed.
        self.assertEqual(ple_decay.apply_ple_decay(w, None, 0.05, 0.2, "lazy"), 0)
        self.assertTrue(torch.equal(w, before))

        # Only row 1 (first col) and row 6 (very last col) have non-zero grad.
        grad = torch.zeros_like(w)
        grad[1, 0] = 1e-7
        grad[6, width - 1] = -3.5

        n = ple_decay.apply_ple_decay(w, grad, lr=0.05, weight_decay=0.2, mode="lazy")
        self.assertEqual(n, 2)
        factor = 1.0 - 0.05 * 0.2
        for row in range(v):
            if row in (1, 6):
                self.assertTrue(torch.equal(w[row], before[row] * factor))
            else:
                self.assertTrue(torch.equal(w[row], before[row]))

    def test_invalid_arguments_raise_value_error(self):
        w = torch.ones(4, 6)
        g = torch.ones(4, 6)
        with self.assertRaises(ValueError):
            ple_decay.apply_ple_decay(w, g, 0.01, 0.1, "unknown")
        with self.assertRaises(ValueError):
            ple_decay.apply_ple_decay(w, g, 0.01, -0.01, "eager")
        with self.assertRaises(ValueError):
            ple_decay.apply_ple_decay(w, g, 0.01, float("nan"), "eager")
        with self.assertRaises(ValueError):
            ple_decay.apply_ple_decay(w, torch.ones(4, 5), 0.01, 0.1, "lazy")
        with self.assertRaises(ValueError):
            ple_decay.apply_ple_decay(w, g, 2.0, 1.0, "eager")  # factor < 0
        with self.assertRaises(ValueError):
            ple_decay.apply_ple_decay(w, g, float("nan"), 0.1, "eager")


class TrainingHookAndEquivalenceTests(unittest.TestCase):
    def _pair_models(self, lr: float = 0.02, muon_lr: float = 0.5):
        torch.manual_seed(1337)
        cfg = make_tiny_config()
        m_a = MiniPLE(cfg)
        m_b = MiniPLE(cfg)
        m_b.load_state_dict(m_a.state_dict())
        opt_a = MuonAdamW(m_a, lr=lr, muon_lr=muon_lr, weight_decay=0.1, betas=(0.9, 0.95))
        opt_b = MuonAdamW(m_b, lr=lr, muon_lr=muon_lr, weight_decay=0.1, betas=(0.9, 0.95))
        return m_a, opt_a, m_b, opt_b

    def test_eager_hook_affects_only_ple_and_uses_adamw_lr(self):
        lr_adamw, lr_muon, lam = 0.02, 0.5, 0.25
        m_ref, opt_ref, m_eager, opt_eager = self._pair_models(lr=lr_adamw, muon_lr=lr_muon)
        x = torch.randint(0, 32, (2, 12))
        y = torch.randint(0, 32, (2, 12))

        for m, opt, apply_hook in ((m_ref, opt_ref, False), (m_eager, opt_eager, True)):
            opt.zero_grad(set_to_none=True)
            loss = m(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if apply_hook:
                n = ple_decay.decay_after_optimizer_step(m, opt, "eager", lam)
                self.assertEqual(n, m.cfg.vocab_size)
            opt.zero_grad(set_to_none=True)

        for (name, p_ref), (_, p_eag) in zip(
            m_ref.named_parameters(), m_eager.named_parameters()
        ):
            if name == "ple_embedding.weight":
                expected_adamw = p_ref.detach().clone().mul_(1.0 - lr_adamw * lam)
                wrong_muon = p_ref.detach().clone().mul_(1.0 - lr_muon * lam)
                self.assertTrue(torch.equal(p_eag.detach(), expected_adamw))
                self.assertFalse(torch.equal(p_eag.detach(), wrong_muon))
            else:
                self.assertTrue(torch.equal(p_ref.detach(), p_eag.detach()), f"Mismatch in {name}")

    def test_lazy_hook_covers_all_accumulated_microbatches_and_skips_momentum_only_rows(self):
        lr_adamw, lam = 0.01, 0.2
        m_ref, opt_ref, m_lazy, opt_lazy = self._pair_models(lr=lr_adamw, muon_lr=0.05)

        # Step 1: train on token 5 so AdamW builds non-zero momentum for row 5.
        x1 = torch.full((2, 8), 5, dtype=torch.long)
        y1 = torch.full((2, 8), 6, dtype=torch.long)
        opt_lazy.zero_grad(set_to_none=True)
        m_lazy(x1, y1).backward()
        torch.nn.utils.clip_grad_norm_(m_lazy.parameters(), 1.0)
        opt_lazy.step()
        ple_decay.decay_after_optimizer_step(m_lazy, opt_lazy, "lazy", lam)
        opt_lazy.zero_grad(set_to_none=True)

        # Synchronize m_ref/opt_ref to enter Step 2 in the exact same state.
        m_ref.load_state_dict(copy.deepcopy(m_lazy.state_dict()))
        opt_ref.load_state_dict(copy.deepcopy(opt_lazy.state_dict()))
        row5_before_step2 = m_lazy.ple_embedding.weight[5].detach().clone()

        # Step 2: 4 accumulated microbatches touching only tokens {1, 2, 7}.
        # Token 5 has zero grad now (but non-zero momentum); token 31 was never seen.
        microbatches = [
            (torch.full((2, 8), 1, dtype=torch.long), torch.full((2, 8), 3, dtype=torch.long)),
            (torch.full((2, 8), 2, dtype=torch.long), torch.full((2, 8), 3, dtype=torch.long)),
            (torch.full((2, 8), 2, dtype=torch.long), torch.full((2, 8), 3, dtype=torch.long)),
            (torch.full((2, 8), 7, dtype=torch.long), torch.full((2, 8), 3, dtype=torch.long)),
        ]
        for m, opt, do_lazy in ((m_ref, opt_ref, False), (m_lazy, opt_lazy, True)):
            opt.zero_grad(set_to_none=True)
            for xb, yb in microbatches:
                (m(xb, yb) / len(microbatches)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if do_lazy:
                g = m.ple_embedding.weight.grad
                self.assertTrue((g[5] == 0).all())
                self.assertTrue((g[31] == 0).all())
            opt.step()
            if do_lazy:
                decayed = ple_decay.decay_after_optimizer_step(m, opt, "lazy", lam)
                self.assertEqual(decayed, 3)
            opt.zero_grad(set_to_none=True)

        # Confirm token 5 actually moved via AdamW momentum, yet was NOT decayed by lazy hook.
        self.assertFalse(torch.equal(m_ref.ple_embedding.weight[5].detach(), row5_before_step2))
        factor = 1.0 - lr_adamw * lam
        for tok in range(m_ref.cfg.vocab_size):
            ref_row = m_ref.ple_embedding.weight[tok].detach()
            lazy_row = m_lazy.ple_embedding.weight[tok].detach()
            if tok in (1, 2, 7):
                self.assertTrue(torch.equal(lazy_row, ref_row.clone().mul_(factor)))
            else:
                self.assertTrue(torch.equal(lazy_row, ref_row), f"Untouched token {tok} changed")

    def test_flag_off_50_steps_bit_identical_including_rng_and_diagnostics(self):
        m_base, opt_base, m_off, opt_off = self._pair_models(lr=6e-4, muon_lr=8e-4)
        torch.manual_seed(999)
        batches = [
            (torch.randint(0, 32, (2, 12)), torch.randint(0, 32, (2, 12)))
            for _ in range(50)
        ]

        torch.manual_seed(42)
        for xb, yb in batches:
            opt_base.zero_grad(set_to_none=True)
            m_base(xb, yb).backward()
            torch.nn.utils.clip_grad_norm_(m_base.parameters(), 1.0)
            opt_base.step()
            opt_base.zero_grad(set_to_none=True)
        rng_base = torch.get_rng_state()

        torch.manual_seed(42)
        for step, (xb, yb) in enumerate(batches, 1):
            opt_off.zero_grad(set_to_none=True)
            m_off(xb, yb).backward()
            torch.nn.utils.clip_grad_norm_(m_off.parameters(), 1.0)
            opt_off.step()
            # Mode off never invokes the hook; diagnostics still run at validation points.
            opt_off.zero_grad(set_to_none=True)
            if step % 10 == 0:
                _ = ple_decay.ple_component_stats(m_off)
        rng_off = torch.get_rng_state()

        self.assertTrue(torch.equal(rng_base, rng_off))
        for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_off.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.equal(p1.detach(), p2.detach()), f"Param drift in {n1}")


class ResumeCompatibilityAndContinuityTests(unittest.TestCase):
    def test_resume_compatibility_rules(self):
        # Missing keys = legacy/baseline checkpoint -> treated as "off".
        ple_decay.check_resume_compatible({}, "off", 0.1)
        ple_decay.check_resume_compatible({}, "off", 0.5)  # lambda ignored when off
        with self.assertRaises(ValueError):
            ple_decay.check_resume_compatible({}, "eager", 0.1)
        with self.assertRaises(ValueError):
            ple_decay.check_resume_compatible({}, "lazy", 0.1)

        # Saved eager refuses lazy, off, or different lambda.
        saved_eager = {"ple_decay": "eager", "ple_weight_decay": 0.1}
        ple_decay.check_resume_compatible(saved_eager, "eager", 0.1)
        for mode, wd in (("lazy", 0.1), ("off", 0.1), ("eager", 0.2)):
            with self.assertRaises(ValueError):
                ple_decay.check_resume_compatible(saved_eager, mode, wd)

    def test_mid_run_save_and_resume_continuity_eager_and_lazy(self):
        for mode in ("eager", "lazy"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(2026)
                cfg = make_tiny_config()
                batches = [
                    (torch.randint(0, 32, (2, 10)), torch.randint(0, 32, (2, 10)))
                    for _ in range(6)
                ]

                def run_steps(m, opt, start, end):
                    for xb, yb in batches[start:end]:
                        opt.zero_grad(set_to_none=True)
                        m(xb, yb).backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                        ple_decay.decay_after_optimizer_step(m, opt, mode, 0.1)
                        opt.zero_grad(set_to_none=True)

                torch.manual_seed(7)
                m_full = MiniPLE(cfg)
                opt_full = MuonAdamW(m_full, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
                run_steps(m_full, opt_full, 0, 6)

                torch.manual_seed(7)
                m_part = MiniPLE(cfg)
                opt_part = MuonAdamW(m_part, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
                scaler = torch.amp.GradScaler("cpu", enabled=False)
                run_steps(m_part, opt_part, 0, 3)

                saved_args = SimpleNamespace(ple_decay=mode, ple_weight_decay=0.1)
                ckpt_path = Path(tmp) / "mid.pt"
                save_checkpoint(ckpt_path, m_part, opt_part, 2, {}, saved_args, {}, scaler)

                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                ple_decay.check_resume_compatible(ckpt["args"], mode, 0.1)
                m_res = MiniPLE(MiniPLEConfig.from_checkpoint(ckpt["model_config"]))
                m_res.load_state_dict(ckpt["model"], strict=True)
                opt_res = MuonAdamW(m_res, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
                opt_res.load_state_dict(ckpt["optimizer"])
                run_steps(m_res, opt_res, 3, 6)

                for (n, p_f), (_, p_r) in zip(m_full.named_parameters(), m_res.named_parameters()):
                    self.assertTrue(torch.equal(p_f.detach(), p_r.detach()), f"Resume drift ({mode}) in {n}")


class DiagnosticsAndOfflineScriptTests(unittest.TestCase):
    def test_ple_component_stats_matches_independent_formula_and_is_non_invasive(self):
        cfg = make_tiny_config(vocab_size=6, max_seq_len=8)
        torch.manual_seed(123)
        model = MiniPLE(cfg)
        # Put model in train mode, attach a dummy grad, and test BF16 weights too.
        model.train()
        model.to(torch.bfloat16)
        model.ple_embedding.weight.grad = torch.ones_like(model.ple_embedding.weight)
        rng_before = torch.get_rng_state()

        stats1 = ple_decay.ple_component_stats(model)
        stats2 = ple_decay.ple_component_stats(model)
        self.assertEqual(stats1, stats2)
        self.assertTrue(model.training)
        self.assertEqual(model.ple_embedding.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(model.ple_embedding.weight.grad, torch.ones_like(model.ple_embedding.weight)))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

        # Independent reference calculation in float32.
        s = model.ple_embedding.weight.detach().float().view(6, 2, 4)
        t = model.token_embedding.weight.detach().float()
        g = model.ple_context_norm.weight.detach().float()
        rms = torch.sqrt(t.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_eps)
        t_norm = (t / rms) * g
        c = F.linear(t_norm, model.ple_context_proj.weight.detach().float()).view(6, 2, 4)

        s_norm = torch.linalg.vector_norm(s, dim=-1)
        c_norm = torch.linalg.vector_norm(c, dim=-1).clamp_min(1e-12)
        ratios = s_norm / c_norm

        self.assertAlmostEqual(stats1["static_rms"], math.sqrt(float(s.pow(2).mean())), places=6)
        self.assertAlmostEqual(stats1["context_rms"], math.sqrt(float(c.pow(2).mean())), places=6)
        self.assertAlmostEqual(stats1["ratio_median"], float(torch.quantile(ratios.flatten(), 0.5)), places=6)
        self.assertAlmostEqual(stats1["ratio_p10"], float(torch.quantile(ratios.flatten(), 0.1)), places=6)
        self.assertAlmostEqual(stats1["ratio_p90"], float(torch.quantile(ratios.flatten(), 0.9)), places=6)
        self.assertEqual(len(stats1["ratio_median_by_layer"]), 2)
        for layer in range(2):
            self.assertAlmostEqual(
                stats1["ratio_median_by_layer"][layer],
                float(torch.quantile(ratios[:, layer], 0.5)),
                places=6,
            )

        # Bucketed stats with 1 unseen token (id 0) and 5 seen tokens.
        counts = torch.tensor([0, 1, 2, 10, 20, 100], dtype=torch.int64)
        bstats = ple_decay.ple_component_stats(model, counts)
        self.assertEqual(bstats["unseen_tokens"], 1)
        self.assertEqual(sum(bstats["bucket_sizes"].values()), 5)
        for key in ("ratio_median_rare", "ratio_median_medium", "ratio_median_frequent"):
            self.assertIsInstance(bstats[key], float)

        with self.assertRaises(ValueError):
            ple_decay.ple_component_stats(model, torch.tensor([1, 2, 3], dtype=torch.int64))
        with self.assertRaises(ValueError):
            ple_decay.ple_component_stats(model, torch.tensor([-1, 1, 2, 3, 4, 5], dtype=torch.int64))

    def test_offline_script_checkpoint_and_count_tokens_prefix_vs_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_tiny_config(vocab_size=16, max_seq_len=8)
            torch.manual_seed(11)
            model = MiniPLE(cfg)
            opt = MuonAdamW(model, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
            scaler = torch.amp.GradScaler("cpu", enabled=False)

            saved_args = SimpleNamespace(ple_decay="off", ple_weight_decay=0.1)
            ckpt = root / "tiny.pt"
            save_checkpoint(ckpt, model, opt, 41, {}, saved_args, {}, scaler)

            # Build tiny synthetic corpus with unconsumed tails (token 15 appears ONLY in tails).
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "metadata.json").write_text(json.dumps({"vocab_size": 16}))
            streams = {
                "stage1_l2.bin": ([1, 1, 2, 3], [15, 15, 15]),
                "decay_l2.bin": ([2, 4], [15, 15]),
                "decay_l3_qa.bin": ([5], [15]),
                "decay_l3_style.bin": ([6], [15]),
            }
            for name, (prefix, tail) in streams.items():
                np.asarray(prefix + tail, dtype=np.uint16).tofile(data_dir / name)

            metrics = root / "metrics.jsonl"
            metrics.write_text(json.dumps({
                "event": "start",
                "schedule": {"decay_required_tokens": {k: len(v[0]) for k, v in streams.items()}},
            }) + "\n")

            counts_path = root / "counts_consumed.npy"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/ple_diagnostics.py"),
                 "--count-tokens", str(data_dir), "--metrics", str(metrics),
                 "--out", str(counts_path)],
                check=True, capture_output=True, text=True,
            )
            counts = np.load(counts_path)
            self.assertEqual(counts.dtype, np.int64)
            self.assertEqual(counts.shape, (16,))
            self.assertEqual(int(counts.sum()), 8)
            self.assertEqual(int(counts[1]), 2)
            self.assertEqual(int(counts[15]), 0)  # tail token excluded

            counts_whole_path = root / "counts_whole.npy"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/ple_diagnostics.py"),
                 "--count-tokens", str(data_dir), "--metrics", str(metrics),
                 "--whole-files", "--out", str(counts_whole_path)],
                check=True, capture_output=True, text=True,
            )
            counts_whole = np.load(counts_whole_path)
            self.assertEqual(int(counts_whole[15]), 7)  # all tail tokens counted

            out_json = root / "diag.json"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/ple_diagnostics.py"),
                 "--checkpoint", str(ckpt), "--token-counts", str(counts_path),
                 "--out", str(out_json)],
                check=True, capture_output=True, text=True,
            )
            report = json.loads(out_json.read_text())
            self.assertEqual(report["step"], 41)
            self.assertEqual(report["unseen_tokens"], 10)  # 16 - 6 distinct consumed ids
            expected = ple_decay.ple_component_stats(model, torch.from_numpy(counts))
            for k in ("static_rms", "context_rms", "ratio_median", "ratio_median_rare"):
                self.assertAlmostEqual(report[k], expected[k], places=6)


class CliAndLauncherContractTests(unittest.TestCase):
    def test_validate_settings_and_summary_line(self):
        ple_decay.validate_settings("off", 0.1)
        ple_decay.validate_settings("lazy", 0.0)
        with self.assertRaises(ValueError):
            ple_decay.validate_settings("eager", -0.1)
        with self.assertRaises(ValueError):
            ple_decay.validate_settings("eager", float("inf"))
        with self.assertRaises(ValueError):
            ple_decay.validate_settings("bad", 0.1)

        self.assertEqual(ple_decay.summary_line("off", 0.1), "ple decay: off")
        self.assertEqual(ple_decay.summary_line("eager", 0.1), "ple decay: eager, lambda=0.1")
        self.assertEqual(ple_decay.summary_line("lazy", 0.25), "ple decay: lazy, lambda=0.25")
        self.assertEqual(ple_decay.rows_decayed_fraction(0, 0, 32768), 0.0)
        self.assertAlmostEqual(ple_decay.rows_decayed_fraction(32768 * 5, 5, 32768), 1.0)

    def test_launcher_forwards_ple_env_vars_before_resume_only_when_active(self):
        with tempfile.TemporaryDirectory(prefix="m3-launcher-") as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/train.sh", root / "scripts/train.sh")
            (root / "baselines/validation").mkdir(parents=True)
            (root / "baselines/validation/val_l2.bin").touch()
            (root / "baselines/validation/tokenizer.json").touch()
            (root / "data/ultrafineweb_3b").mkdir(parents=True)
            (root / "data/ultrafineweb_3b/metadata.json").write_text("{}")

            bindir = root / ".venv/bin"
            bindir.mkdir(parents=True)
            (bindir / "python").write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "with open(os.environ['CALL_LOG'], 'a') as f:\n"
                "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            )
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n'
            )
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for f in bindir.iterdir():
                f.chmod(0o755)

            base_env = dict(os.environ)
            for k in ("PYTHON", "OUT_DIR", "DATA_DIR", "PLE_DECAY", "PLE_WEIGHT_DECAY", "GPU_ID"):
                base_env.pop(k, None)
            log = root / "calls.jsonl"
            base_env.update(PATH=str(bindir) + os.pathsep + base_env["PATH"], CALL_LOG=str(log))

            def run_launcher(out_name, extra_env=None, extra_args=()):
                env = dict(base_env, OUT_DIR=out_name)
                if extra_env:
                    env.update(extra_env)
                subprocess.run(
                    ["bash", str(root / "scripts/train.sh"), *extra_args],
                    env=env, check=True, capture_output=True, text=True,
                )
                return json.loads(log.read_text().splitlines()[-1])

            cmd_unset = run_launcher("runs/m3_unset")
            self.assertNotIn("--ple-decay", cmd_unset)
            self.assertNotIn("--ple-weight-decay", cmd_unset)

            cmd_off = run_launcher("runs/m3_off", {"PLE_DECAY": "off", "PLE_WEIGHT_DECAY": "0.5"})
            self.assertNotIn("--ple-decay", cmd_off)
            self.assertNotIn("--ple-weight-decay", cmd_off)

            ckpt = root / "runs/m3_lazy/latest.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.touch()
            cmd_lazy = run_launcher(
                "runs/m3_lazy",
                {"PLE_DECAY": "lazy", "PLE_WEIGHT_DECAY": "0.25"},
                extra_args=("--resume", str(ckpt)),
            )
            self.assertEqual(cmd_lazy[-2:], ["--resume", str(ckpt)])
            ple_idx = cmd_lazy.index("--ple-decay")
            wd_idx = cmd_lazy.index("--ple-weight-decay")
            res_idx = cmd_lazy.index("--resume")
            self.assertEqual(cmd_lazy[ple_idx + 1], "lazy")
            self.assertEqual(cmd_lazy[wd_idx + 1], "0.25")
            self.assertLess(ple_idx, res_idx)
            self.assertLess(wd_idx, res_idx)


if __name__ == "__main__":
    unittest.main()