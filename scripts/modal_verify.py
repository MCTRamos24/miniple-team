"""Verify the prepared Modal Volume on CPU: modal run scripts/modal_verify.py."""

from pathlib import Path
import subprocess

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path('/root/miniple')
DATA_DIR = Path('/data/ultrafineweb_3b')
volume = modal.Volume.from_name('miniple-data')
app = modal.App('miniple-verify')

# Only ship files needed for validation, not the local training corpus or checkpoints.
image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.8.0', index_url='https://download.pytorch.org/whl/cpu')
    .pip_install('numpy>=1.26,<3')
    .add_local_dir(ROOT / 'baselines/validation', remote_path=str(REMOTE_ROOT / 'baselines/validation'))
    .add_local_file(ROOT / 'baselines/3b/data.sha256', remote_path=str(REMOTE_ROOT / 'baselines/3b/data.sha256'))
    .add_local_file(ROOT / 'scripts/verify_artifacts.py', remote_path=str(REMOTE_ROOT / 'scripts/verify_artifacts.py'))
)
for name in ('train.py', 'model.py', 'muon.py', 'ple_decay.py', 'sampled_softmax.py',
             'data_progress.py', 'validation_reference.py', 'attention_sinks.py'):
    image = image.add_local_file(ROOT / name, remote_path=str(REMOTE_ROOT / name))


@app.function(image=image, volumes={'/data': volume}, timeout=1800, cpu=2, memory=4096)
def verify():
    commands = [
        ['python', 'scripts/verify_artifacts.py', '--checkpoints', 'none'],
        ['python', 'train.py', '--data-dir', str(DATA_DIR), '--validate-data-only'],
        ['sha256sum', '--check', str(REMOTE_ROOT / 'baselines/3b/data.sha256')],
    ]
    for command in commands:
        print('Running:', ' '.join(command), flush=True)
        subprocess.run(command, cwd=DATA_DIR if command[0] == 'sha256sum' else REMOTE_ROOT, check=True)
    print('PASS: reference artifacts, prepared data, and all six canonical hashes', flush=True)


@app.local_entrypoint()
def main():
    verify.remote()
