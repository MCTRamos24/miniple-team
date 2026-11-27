"""T1: apply_ple_decay contract (spec section 5/6). CPU only, no data needed."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ple_decay import MODES, apply_ple_decay

V, W = 6, 8  # tiny table: 6 tokens, 8 values per row


def make_table(dtype=torch.float32):
    torch.manual_seed(0)
    return torch.nn.Parameter(torch.randn(V, W, dtype=dtype))


def make_grad(rows):
    """Gradient that is non-zero in exactly one element of each listed row."""
    grad = torch.zeros(V, W)
    for r in rows:
        grad[r, W - 1] = 0.5  # only the LAST element: the mask must use the whole row
    return grad


class ApplyPleDecayTests(unittest.TestCase):
    def test_modes_constant(self):
        self.assertEqual(MODES, ("off", "eager", "lazy"))

    def test_off_and_zero_decay_leave_weight_bit_identical(self):
        grad = make_grad([1, 3])
        for mode, wd in (("off", 0.1), ("eager", 0.0), ("lazy", 0.0)):
            weight = make_table()
            before = weight.detach().clone()
            ptr, version = weight.data_ptr(), weight._version
            self.assertEqual(apply_ple_decay(weight, grad, 1e-3, wd, mode), 0)
            self.assertTrue(torch.equal(weight.detach(), before))
            self.assertEqual(weight.data_ptr(), ptr)
            self.assertEqual(weight._version, version, "weight must not even be rewritten")

    def test_eager_scales_every_row_exactly_in_fp32(self):
        weight = make_table()
        before = weight.detach().clone()
        lr, wd = 6e-4, 0.1
        n = apply_ple_decay(weight, None, lr, wd, "eager")  # eager ignores grad
        self.assertEqual(n, V)
        factor = torch.tensor(1.0 - lr * wd, dtype=torch.float32)
        self.assertTrue(torch.equal(weight.detach(), before * factor))

    def test_lazy_scales_only_rows_with_nonzero_gradient(self):
        weight = make_table()
        before = weight.detach().clone()
        lr, wd = 6e-4, 0.1
        n = apply_ple_decay(weight, make_grad([1, 4]), lr, wd, "lazy")
        self.assertEqual(n, 2)
        factor = torch.tensor(1.0 - lr * wd, dtype=torch.float32)
        for r in range(V):
            expected = before[r] * factor if r in (1, 4) else before[r]
            self.assertTrue(torch.equal(weight.detach()[r], expected), f"row {r}")

    def test_lazy_mask_is_union_over_accumulated_microbatches(self):
        # The grad seen by the hook is the SUM of 4 microbatches; a row touched
        # in any one of them is non-zero in the sum.
        micro = [make_grad([0]), make_grad([2]), make_grad([2]), make_grad([5])]
        total = sum(micro)
        weight = make_table()
        self.assertEqual(apply_ple_decay(weight, total, 1e-3, 0.1, "lazy"), 3)

    def test_lazy_without_gradient_or_with_all_zero_gradient(self):
        weight = make_table()
        before = weight.detach().clone()
        self.assertEqual(apply_ple_decay(weight, None, 1e-3, 0.1, "lazy"), 0)
        self.assertEqual(apply_ple_decay(weight, torch.zeros(V, W), 1e-3, 0.1, "lazy"), 0)
        self.assertTrue(torch.equal(weight.detach(), before))

    def test_dtype_storage_and_autograd_state_preserved(self):
        for dtype in (torch.float32, torch.bfloat16):
            weight = make_table(dtype)
            ptr = weight.data_ptr()
            apply_ple_decay(weight, make_grad([0]).to(dtype), 1e-3, 0.1, "lazy")
            apply_ple_decay(weight, None, 1e-3, 0.1, "eager")
            self.assertEqual(weight.dtype, dtype)
            self.assertEqual(weight.device.type, "cpu")
            self.assertEqual(weight.data_ptr(), ptr)
            self.assertTrue(weight.requires_grad)
            self.assertIsNone(weight.grad_fn)  # no autograd graph was recorded
            self.assertTrue(weight.is_leaf)

    def test_works_on_a_plain_tensor_too(self):
        weight = torch.ones(V, W)
        self.assertEqual(apply_ple_decay(weight, None, 0.5, 0.5, "eager"), V)
        self.assertTrue(torch.equal(weight, torch.full((V, W), 0.75)))

    def test_invalid_arguments_raise_value_error(self):
        weight = make_table()
        with self.assertRaises(ValueError):
            apply_ple_decay(weight, None, 1e-3, 0.1, "Eager")
        with self.assertRaises(ValueError):
            apply_ple_decay(weight, None, 1e-3, -0.1, "eager")
        with self.assertRaises(ValueError):
            apply_ple_decay(weight, None, 1e-3, float("nan"), "eager")
        with self.assertRaises(ValueError):
            apply_ple_decay(weight, torch.zeros(V, W + 1), 1e-3, 0.1, "lazy")
        with self.assertRaises(ValueError):  # shape is checked in every mode
            apply_ple_decay(weight, torch.zeros(V + 1, W), 1e-3, 0.1, "off")
        with self.assertRaises(ValueError):  # validation happens before the "off" shortcut
            apply_ple_decay(weight, None, 1e-3, -1.0, "off")

    def test_negative_decay_factor_raises_and_leaves_weight_untouched(self):
        weight = make_table()
        before = weight.detach().clone()
        for mode, grad in (("eager", None), ("lazy", make_grad([1])), ("lazy", None)):
            with self.assertRaises(ValueError):  # 1 - 2.0 * 1.0 = -1 < 0
                apply_ple_decay(weight, grad, 2.0, 1.0, mode)
        self.assertTrue(torch.equal(weight, before))
        # Boundary: factor exactly 0 is allowed (rows are zeroed, not sign-flipped).
        self.assertEqual(apply_ple_decay(weight, None, 1.0, 1.0, "eager"), V)
        self.assertTrue(torch.equal(weight, torch.zeros(V, W)))
        # "off" never decays, so lr * weight_decay is irrelevant there.
        self.assertEqual(apply_ple_decay(make_table(), None, 2.0, 1.0, "off"), 0)


if __name__ == "__main__":
    unittest.main()
