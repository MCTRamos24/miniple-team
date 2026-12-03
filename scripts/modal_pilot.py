"""Bounded scratch-training compatibility pilot on one Modal A10 GPU."""

from pathlib import Path
import json
import os
import signal
import subprocess
import time
import uuid

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/root/miniple')
volume = modal.Volume.from_name('miniple-data')
app = modal.App('miniple-pilot')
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


@app.function(image=image, gpu='A10', cpu=4, memory=16384,
              volumes={'/data': volume}, timeout=900)
def pilot(mode: str):
    if mode not in ('off', 'eager', 'lazy'):
        raise ValueError('Unsupported PLE mode')
    run = Path('/data/runs') / f'pilot_{mode}_{uuid.uuid4().hex[:12]}'
    run.mkdir(parents=True, exist_ok=False)
    command = [
        'python', '-u', 'train.py', '--data-dir', '/data/ultrafineweb_3b',
        '--out-dir', str(run), '--stage1-tokens', '2100000000', '--decay-tokens', '900000000',
        '--mix-start-tokens', '1500000000', '--micro-batch', '20', '--grad-accum', '4',
        '--seq-len', '2048', '--lr', '6e-4', '--muon-lr', '8e-4', '--warmup-tokens', '10000000',
        '--attn', 'flash', '--loss-backend', 'liger', '--dtype', 'bf16',
        '--sampled-softmax', 'pr360', '--full-softmax-at-decay', '--compile',
        '--compile-mode', 'max-autotune-no-cudagraphs', '--log-interval', '1',
        '--eval-interval', '250', '--eval-sequences', '128', '--save-interval', '1000',
        '--seed', '1337', '--ple-decay', mode,
    ]
    info = subprocess.run(['nvidia-smi'], text=True, capture_output=True, check=True).stdout
    print(info, flush=True)
    (run / 'pilot.json').write_text(json.dumps({'command': command, 'gpu': info,
                                               'training_timeout_seconds': 600}, indent=2))
    print(f'Pilot output: {run}; training limit: 600 seconds', flush=True)
    started = time.monotonic()
    with (run / 'train.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=REMOTE, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True,
                                env={**os.environ, 'OMP_NUM_THREADS': '4',
                                     'TORCHINDUCTOR_COMPILE_THREADS': '4'})
        try:
            code = proc.wait(timeout=600)
            outcome = f'exited with code {code}'
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            outcome = 'stopped at the 600-second pilot limit'
    elapsed = time.monotonic() - started
    print((run / 'train.log').read_text(errors='replace'), flush=True)
    print(f'Pilot {outcome}; elapsed {elapsed:.1f} seconds. Results: {run}', flush=True)
    volume.commit()
    if proc.returncode != 0 and not outcome.startswith('stopped'):
        raise RuntimeError(f'Training failed: {outcome}')


@app.local_entrypoint()
def main(mode: str = 'off'):
    pilot.remote(mode)
