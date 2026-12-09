"""CPU checks that the 1B Modal arms differ only in --ple-decay and parse with train.parse_args."""
from pathlib import Path
import importlib.util
import io
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train


def load_modal_1b():
    """Import scripts/modal_1b.py; stub the `modal` package when it is not installed (never used here)."""
    stubs = {} if importlib.util.find_spec("modal") else {"modal": MagicMock()}
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("modal_1b_under_test", ROOT / "scripts/modal_1b.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class Modal1BArgsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_modal_1b()

    def argv(self, mode):
        return self.m.build_command(mode, "/data/runs/x")

    def test_arms_differ_only_in_ple_decay_value(self):
        base = self.argv("eager")
        i = base.index("--ple-decay")
        for mode in ("off", "lazy"):
            other = self.argv(mode)
            self.assertEqual(len(other), len(base))
            diff = [k for k, (x, y) in enumerate(zip(base, other)) if x != y]
            self.assertEqual(diff, [i + 1], mode)
            self.assertEqual(other[i + 1], mode)

    def test_fixed_protocol_values(self):
        for mode in ("off", "eager", "lazy"):
            a = self.argv(mode)
            get = lambda flag: a[a.index(flag) + 1]
            self.assertEqual(get("--seed"), "1337")
            self.assertEqual(get("--stop-after-steps"), "6103")
            self.assertEqual((get("--save-interval"), get("--eval-interval")), ("250", "250"))
            self.assertEqual(get("--ple-weight-decay"), "0.1")

    def test_argv_accepted_by_train_parse_args(self):
        for mode in ("off", "eager", "lazy"):
            with patch.object(sys, "argv", ["train.py"] + self.argv(mode)[3:]):
                args = train.parse_args()
            self.assertEqual(args.ple_decay, mode)
            self.assertEqual((args.seed, args.stop_after_steps), (1337, 6103))

    def recorded(self, mode):
        path = ROOT / f"analysis/modal_1b/{mode}_training_config.json"
        return json.loads(path.read_text())["command"]

    def test_generated_argv_matches_commands_that_produced_the_1b_checkpoints(self):
        for mode in ("eager", "lazy"):
            record = self.recorded(mode)
            run = record[record.index("--out-dir") + 1]  # only the run path is substituted
            self.assertEqual(self.m.build_command(mode, run), record, mode)

    def test_off_arm_differs_from_recorded_eager_only_in_ple_decay(self):
        record = self.recorded("eager")
        off = self.m.build_command("off", record[record.index("--out-dir") + 1])
        self.assertEqual(len(off), len(record))
        diff = [(a, b) for a, b in zip(record, off) if a != b]
        self.assertEqual(diff, [("eager", "off")])
        self.assertEqual(off[off.index("--ple-decay") + 1], "off")

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.m.build_command("both", "/r")

    def test_mode_selection(self):
        self.assertEqual(self.m.DEFAULT_MODES, ("eager", "lazy"))  # default unchanged
        self.assertEqual(self.m.parse_modes("eager,lazy"), ("eager", "lazy"))
        self.assertEqual(self.m.parse_modes("off"), ("off",))
        for bad in ("", "off,off", "foo"):
            with self.assertRaises(ValueError, msg=bad):
                self.m.parse_modes(bad)

    def test_completed_subprocess_is_logged_without_signalling_it(self):
        process = MagicMock(pid=321)
        process.stdout = io.StringIO('step completed\n')
        process.wait.return_value = 0
        process.poll.return_value = 0
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch.object(self.m.subprocess, 'Popen', return_value=process) as popen, \
                    patch.object(self.m.os, 'killpg') as kill:
                self.assertEqual(self.m.run_training_process(['trainer'], run), 0)
            kill.assert_not_called()
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            self.assertEqual((run / 'train.log').read_text(), 'step completed\n')
            self.assertEqual(json.loads((run / 'execution.json').read_text())['status'], 'exited')

    def test_interruption_stops_only_owned_group_and_records_partial_execution(self):
        class InterruptedOutput:
            def __iter__(self):
                yield 'last complete step\n'
                raise KeyboardInterrupt()

            def close(self):
                pass

        process = MagicMock(pid=321)
        process.stdout = InterruptedOutput()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired('trainer', 20), -9]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch.object(self.m.subprocess, 'Popen', return_value=process), \
                    patch.object(self.m.os, 'killpg') as kill:
                with self.assertRaises(KeyboardInterrupt):
                    self.m.run_training_process(['trainer'], run)
            self.assertEqual(kill.call_args_list[0].args, (321, signal.SIGTERM))
            self.assertEqual(kill.call_args_list[1].args, (321, signal.SIGKILL))
            execution = json.loads((run / 'execution.json').read_text())
            self.assertIsNone(execution['exit_code'])
            self.assertEqual(execution['status'], 'interrupted')
            self.assertIn('last complete step', (run / 'train.log').read_text())

    def test_process_budget_stops_real_child_and_records_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch.object(self.m, 'REMOTE', run):
                with self.assertRaises(TimeoutError):
                    self.m.run_training_process(
                        [sys.executable, '-u', '-c', 'import time; time.sleep(30)'],
                        run, timeout_seconds=.1)
            execution = json.loads((run / 'execution.json').read_text())
            self.assertEqual(execution['status'], 'budget_timeout')
            self.assertNotEqual(execution['exit_code'], 0)


if __name__ == "__main__":
    unittest.main()
