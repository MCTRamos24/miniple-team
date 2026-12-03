"""Run matched 299,991,040-token off/eager experiments sequentially on Modal."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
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

app = modal.App('miniple-300m-comparison')
OFF_CHECKPOINT = '/data/runs/compare_300m_off_1ada60eee743/latest.pt'
OFF_CHECKPOINT_SHA256 = 'd37acfdf9866807da868925f45ce58b91b2c14f603ba7da8a48015034cc9ccf0'


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@app.function(image=image, volumes={'/data': volume}, cpu=2, memory=8192, timeout=600)
def check_off_checkpoint():
    import torch

    path = Path(OFF_CHECKPOINT)
    actual_hash = file_sha256(path)
    if actual_hash != OFF_CHECKPOINT_SHA256:
        raise ValueError(f'Checkpoint SHA256 mismatch: {actual_hash}')
    previous = json.loads((path.parent / 'run_config.json').read_text())
    current_sources = {p.name: file_sha256(p) for p in REMOTE.glob('*.py')}
    if current_sources != previous['source_sha256']:
        raise ValueError('Training source differs from the interrupted run; review before resuming')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['step'] != 499 or checkpoint['args']['ple_decay'] != 'off':
        raise ValueError('Checkpoint is not the expected off run at step 500')
    print('PASS: trusted off checkpoint, step 500, SHA256 and training sources verified', flush=True)


@app.function(image=image, gpu='A10', cpu=4, memory=16384,
              volumes={'/data': volume}, timeout=10800)
def train_arm(mode: str, resume: bool = False):
    if mode not in ('off', 'eager'):
        raise ValueError('Expected off or eager')
    if resume and mode != 'off':
        raise ValueError('The verified checkpoint belongs only to the off run')
    run = Path('/data/runs') / f'compare_300m_{mode}_{uuid.uuid4().hex[:12]}'
    run.mkdir(parents=True, exist_ok=False)
    command = [
        'python', '-u', 'train.py', '--data-dir', '/data/ultrafineweb_3b', '--out-dir', str(run),
        '--stage1-tokens', '2100000000', '--decay-tokens', '900000000', '--mix-start-tokens', '1500000000',
        '--micro-batch', '20', '--grad-accum', '4', '--seq-len', '2048', '--lr', '6e-4',
        '--muon-lr', '8e-4', '--warmup-tokens', '10000000', '--attn', 'flash', '--loss-backend', 'liger',
        '--dtype', 'bf16', '--sampled-softmax', 'pr360', '--full-softmax-at-decay', '--compile',
        '--compile-mode', 'max-autotune-no-cudagraphs', '--log-interval', '10', '--eval-interval', '250',
        '--eval-sequences', '128', '--save-interval', '250', '--seed', '1337', '--ple-decay', mode,
        '--stop-after-steps', '1831',
    ]
    if resume:
        if file_sha256(OFF_CHECKPOINT) != OFF_CHECKPOINT_SHA256:
            raise ValueError('Checkpoint changed after preflight')
        command.extend(['--resume', OFF_CHECKPOINT])
    gpu = subprocess.run(['nvidia-smi'], text=True, capture_output=True, check=True).stdout
    packages = subprocess.run(['python', '-m', 'pip', 'freeze'], text=True, capture_output=True, check=True).stdout
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in REMOTE.glob('*.py')}
    (run / 'run_config.json').write_text(json.dumps({'command': command, 'gpu': gpu,
                                                    'source_sha256': source_hashes,
                                                    'resume_checkpoint_sha256': OFF_CHECKPOINT_SHA256 if resume else None,
                                                    'packages': packages.splitlines()}, indent=2))
    print(f'Starting {mode}: {run}\n{gpu}', flush=True)
    started = time.monotonic()
    with (run / 'train.log').open('w') as log:
        process = subprocess.Popen(command, cwd=REMOTE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, env={**os.environ, 'OMP_NUM_THREADS': '4',
                                                              'TORCHINDUCTOR_COMPILE_THREADS': '4'})
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    (run / 'execution.json').write_text(json.dumps({'exit_code': code,
                                                   'elapsed_seconds': time.monotonic() - started}, indent=2))
    volume.commit()
    if code:
        raise RuntimeError(f'{mode} run failed with exit code {code}; logs at {run}')
    print(f'Completed {mode}: {run}', flush=True)
    return str(run)


@app.function(image=image, timeout=21600)
def run_comparison(resume_off: bool = False):
    if resume_off:
        check_off_checkpoint.remote()
    off = train_arm.remote('off', resume_off)
    eager = train_arm.remote('eager')
    print(f'Completed both arms: {off}, {eager}')


@app.function(image=image, volumes={'/data': volume}, timeout=300)
def smoke_check():
    import torch
    assert (REMOTE / 'train.py').is_file(), 'Missing remote training source'
    assert (REMOTE / 'baselines/validation/manifest.json').is_file(), 'Missing frozen references'
    assert Path('/data/ultrafineweb_3b/metadata.json').is_file(), 'Missing dataset metadata'
    print(f'PASS: remote imports, source and Volume available; torch {torch.__version__}; no GPU used')


@app.local_entrypoint()
def main(smoke: bool = False, resume_off: bool = False):
    if smoke:
        if resume_off:
            raise ValueError('--smoke and --resume-off are separate checks')
        smoke_check.remote()
    else:
        run_comparison.remote(resume_off)
