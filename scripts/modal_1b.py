"""Run matched 999,915,520-token eager/lazy scratch experiments on Modal.

Retains the 3B schedule; these are bounded diagnostic runs, not full Track A results."""

from pathlib import Path
import hashlib
import json
import math
import os
import signal
import subprocess
import threading
import time
import uuid

import modal

REMOTE = Path('/root/miniple')
local_root = Path(__file__).resolve().parents[1]
ROOT = local_root if (local_root / 'train.py').exists() else REMOTE
volume = modal.Volume.from_name('miniple-data')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.8.0', index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('numpy>=1.26,<3', 'einops==0.8.2', 'liger-kernel==0.8.4')
    .pip_install('https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/'
                 'flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl',
                 extra_options='--no-deps')
    .add_local_dir(ROOT / 'baselines/validation', remote_path=str(REMOTE / 'baselines/validation'))
)
for name in ('train.py', 'model.py', 'muon.py', 'ple_decay.py', 'sampled_softmax.py',
             'data_progress.py', 'validation_reference.py', 'attention_sinks.py'):
    image = image.add_local_file(ROOT / name, remote_path=str(REMOTE / name))

image = (image
    .add_local_file(ROOT / 'baselines/3b/data.sha256', remote_path=str(REMOTE / 'baselines/3b/data.sha256'))
    .add_local_file(ROOT / 'scripts/verify_artifacts.py', remote_path=str(REMOTE / 'scripts/verify_artifacts.py')))
app = modal.App('miniple-1b-comparison')
STOP_STEPS = 6103
TOKENS_PER_STEP = 163840
ALL_MODES = ('eager', 'lazy', 'off')   # 'off' is the decay-off control arm
DEFAULT_MODES = ('eager', 'lazy')      # default launch behaviour is unchanged


def build_command(mode: str, run, *, stop_steps: int = STOP_STEPS, ple_weight_decay: float = 0.1) -> list:
    """train.py argv for one arm. The arms differ ONLY in the --ple-decay value."""
    if mode not in ALL_MODES:
        raise ValueError('Expected eager, lazy or off')
    if not isinstance(stop_steps, int) or not 0 < stop_steps < 18310:
        raise ValueError('stop_steps must be a positive update before the full 3B endpoint')
    if not math.isfinite(ple_weight_decay) or ple_weight_decay < 0:
        raise ValueError('PLE weight decay must be finite and nonnegative')
    return [
        'python', '-u', 'train.py', '--data-dir', '/data/ultrafineweb_3b', '--out-dir', str(run),
        '--stage1-tokens', '2100000000', '--decay-tokens', '900000000', '--mix-start-tokens', '1500000000',
        '--micro-batch', '20', '--grad-accum', '4', '--seq-len', '2048', '--lr', '6e-4',
        '--muon-lr', '8e-4', '--warmup-tokens', '10000000', '--attn', 'flash', '--loss-backend', 'liger',
        '--dtype', 'bf16', '--sampled-softmax', 'pr360', '--full-softmax-at-decay', '--compile',
        '--compile-mode', 'max-autotune-no-cudagraphs', '--log-interval', '10', '--eval-interval', '250',
        '--eval-sequences', '128', '--save-interval', '250', '--seed', '1337', '--ple-decay', mode,
        '--ple-weight-decay', str(ple_weight_decay), '--stop-after-steps', str(stop_steps),
    ]


def parse_modes(text: str) -> tuple:
    modes = tuple(m.strip() for m in text.split(',') if m.strip())
    if not modes or len(set(modes)) != len(modes) or any(m not in ALL_MODES for m in modes):
        raise ValueError(f'--modes must be distinct values from {ALL_MODES}, comma separated')
    return modes

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_training_process(command, run, *, timeout_seconds=None):
    """Stream one owned subprocess and close it before leaving a cancelled input."""
    started = time.monotonic()
    process = None
    code = None
    expired = threading.Event()
    shutdown_lock = threading.Lock()
    watchdog = None

    def stop_owned_process():
        with shutdown_lock:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()

    def expire():
        if process.poll() is None:
            expired.set()
            stop_owned_process()

    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError('No authorized process time remains')
    try:
        with (run / 'train.log').open('w') as log:
            process = subprocess.Popen(
                command, cwd=REMOTE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, start_new_session=True,
                env={**os.environ, 'OMP_NUM_THREADS': '4', 'TORCHINDUCTOR_COMPILE_THREADS': '4'})
            try:
                if timeout_seconds is not None:
                    watchdog = threading.Timer(timeout_seconds, expire)
                    watchdog.daemon = True
                    watchdog.start()
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            finally:
                if watchdog is not None:
                    watchdog.cancel()
                # This group belongs to this input; never kill unrelated jobs.
                stop_owned_process()
                process.stdout.close()
        if expired.is_set():
            raise TimeoutError('Training stopped at the authorized process time limit')
        return code
    finally:
        elapsed = time.monotonic() - started
        (run / 'execution.json').write_text(json.dumps({
            'exit_code': code,
            'status': 'budget_timeout' if expired.is_set() else 'interrupted' if code is None else 'exited',
            'elapsed_seconds': elapsed, 'allocated_gpu_hours': elapsed / 3600}, indent=2))


@app.function(image=image, gpu='A10', cpu=4, memory=16384,
              volumes={'/data': volume}, timeout=28800, retries=0, single_use_containers=True)
def train_arm(mode: str, comparison_id: str):
    if mode not in ALL_MODES:
        raise ValueError('Expected eager, lazy or off')
    # Each input gets a fresh mount/container. Never reload while a cancelled
    # invocation's child might still hold the training memmaps open.
    run = Path('/data/runs') / f'compare_1b_{mode}_{comparison_id}'
    run.mkdir(parents=True, exist_ok=False)
    command = build_command(mode, run)
    gpu = subprocess.run(['nvidia-smi'], text=True, capture_output=True, check=True).stdout
    packages = subprocess.run(['python', '-m', 'pip', 'freeze'], text=True, capture_output=True, check=True).stdout
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in REMOTE.glob('*.py')}
    (run / 'run_config.json').write_text(json.dumps({'command': command, 'gpu': gpu,
                                                    'source_sha256': source_hashes,
                                                    'starting_condition': 'scratch', 'seed': 1337,
                                                    'planned_tokens': STOP_STEPS * TOKENS_PER_STEP,
                                                    'schedule': 'unchanged 3B schedule, bounded prefix',
                                                    'packages': packages.splitlines()}, indent=2))
    print(f'Starting {mode}: {run}\n{gpu}', flush=True)
    try:
        code = run_training_process(command, run)
    finally:
        volume.commit()
    if code:
        raise RuntimeError(f'{mode} run failed with exit code {code}; logs at {run}')
    events = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    stopped = [event for event in events if event.get('event') == 'stopped']
    if not stopped or stopped[-1]['tokens'] != STOP_STEPS * TOKENS_PER_STEP:
        raise RuntimeError(f'Run exited without the expected token endpoint; inspect {run}')
    (run / 'checkpoint.sha256').write_text(file_sha256(run / 'latest.pt') + '  latest.pt\n')
    volume.commit()
    print(f'Completed {mode}: {run}', flush=True)
    return str(run)


@app.function(image=image, timeout=60000, cpu=0.125, memory=256,
              volumes={'/data': volume}, retries=0, single_use_containers=True)
def run_comparison(comparison_id: str, modes: tuple = DEFAULT_MODES):
    preflight.remote()
    paths = {mode: train_arm.remote(mode, comparison_id) for mode in modes}  # sequential, in order
    volume.reload()
    summary = Path('/data/runs') / f'compare_1b_{comparison_id}.json'
    summary.write_text(json.dumps({'status': 'completed', **paths}, indent=2))
    volume.commit()
    print('Completed arms: ' + ', '.join(paths.values()))


@app.function(image=image, volumes={'/data': volume}, timeout=1800, cpu=2, memory=4096)
def preflight():
    verify_prepared_data()


def verify_prepared_data():
    """Shared CPU-only reference and canonical-stream checks; never allocates CUDA."""
    commands = [
        ['python', 'scripts/verify_artifacts.py', '--checkpoints', 'none'],
        ['python', 'train.py', '--data-dir', '/data/ultrafineweb_3b', '--validate-data-only'],
        ['sha256sum', '--check', str(REMOTE / 'baselines/3b/data.sha256')],
    ]
    for command in commands:
        subprocess.run(command, cwd='/data/ultrafineweb_3b' if command[0] == 'sha256sum' else REMOTE,
                       check=True)
    print('PASS: frozen references, prepared metadata and canonical stream hashes; no GPU used')


@app.local_entrypoint()
def main(check_only: bool = False, modes: str = ','.join(DEFAULT_MODES), budget_usd: float = 25.0,
         previous_attempt: str = ''):
    if check_only:
        preflight.remote()
    else:
        if not math.isfinite(budget_usd) or budget_usd <= 0:
            raise ValueError('--budget-usd must be finite and positive; it records the authorized allocation')
        selected = parse_modes(modes)
        comparison_id = uuid.uuid4().hex[:12]
        call = run_comparison.spawn(comparison_id, selected)
        record = {'comparison_id': comparison_id, 'function_call_id': call.object_id,
                  'budget_usd': budget_usd, 'per_arm_timeout_seconds': 28800, 'modes': list(selected),
                  'previous_attempt': previous_attempt or None,
                  'budget_scope': 'shared with previous attempt' if previous_attempt else 'this comparison',
                  **{mode: f'/runs/compare_1b_{mode}_{comparison_id}' for mode in selected}}
        destination = ROOT / 'analysis/modal_1b' / f'launch_{comparison_id}.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record, indent=2))
        print(f'Submitted. Local receipt: {destination}. Use modal run --detach to survive CLI exit.')
        # Keep streaming logs while attached. The spawned cloud coordinator owns
        # both arms, so disconnecting this local waiter does not lose the lazy arm.
        call.get()
