"""CPU-only checks of the half-decay campaign and shared budget accounting."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train


def load_campaign():
    stubs = {} if importlib.util.find_spec('modal') else {'modal': MagicMock()}
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location('modal_600m_under_test', ROOT / 'scripts/modal_600m.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class HalfDecayCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.campaign = load_campaign()

    def test_exact_budget_and_sequential_arm_order(self):
        self.assertEqual(self.campaign.MODES, ('off', 'eager', 'lazy'))
        self.assertEqual(self.campaign.TOKENS, 599982080)
        self.assertEqual(self.campaign.STOP_STEPS, 3662)

    def test_only_ple_coefficient_and_stop_change_from_original_recipe(self):
        for mode in self.campaign.MODES:
            old = self.campaign.reference.build_command(mode, '/data/runs/check')
            new = self.campaign.build_command(mode, '/data/runs/check')
            differences = [(a, b) for a, b in zip(old, new) if a != b]
            self.assertEqual(differences, [('0.1', '0.05'), ('6103', '3662')])

    def test_all_commands_parse_with_original_optimizer_decay_and_seed(self):
        for mode in self.campaign.MODES:
            command = self.campaign.build_command(mode, '/data/runs/check')
            with patch.object(sys, 'argv', ['train.py'] + command[3:]):
                args = train.parse_args()
            self.assertEqual((args.ple_decay, args.ple_weight_decay), (mode, .05))
            self.assertEqual(args.weight_decay, .1)
            self.assertEqual((args.seed, args.stop_after_steps), (1337, 3662))
            self.assertEqual((args.micro_batch, args.grad_accum, args.seq_len), (20, 4, 2048))
            self.assertIsNone(args.resume)

    def test_operating_window_keeps_reserve_inside_authorized_budget(self):
        seconds = self.campaign.budget_seconds(11)
        cost = seconds * self.campaign.RESOURCE_USD_PER_SECOND + self.campaign.RESERVE_USD
        self.assertLessEqual(cost, 11)
        self.assertLessEqual(11 - cost, self.campaign.RESOURCE_USD_PER_SECOND)
        self.assertLess(seconds, 29000)

    def test_invalid_budget_or_unknown_arm_rejected(self):
        for budget in (0, -.1, .6, math.nan, math.inf, 100):
            with self.assertRaises(ValueError):
                self.campaign.budget_seconds(budget)
        with self.assertRaises(ValueError):
            self.campaign.build_command('unexpected', '/data/runs/check')


if __name__ == '__main__':
    unittest.main()
