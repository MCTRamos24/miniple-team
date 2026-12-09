"""Three fresh ~600M-token off/eager/lazy arms, PLE lambda=0.05, one A10 sequentially.

Uses the original 3B schedule as a bounded prefix. A shared absolute deadline
limits resource time; --budget-usd records authorization, not a billing cap.
"""
from pathlib import Path
import json
import math
import subprocess
import sys
import time
import uuid

import modal

REMOTE = Path('/root/miniple')
local_root = Path(__file__).resolve().parents[1]
ROOT = local_root if (local_root / 'train.py').exists() else REMOTE
sys.path.insert(0, str(ROOT))
from scripts import modal_1b as reference

MODES = ('off', 'eager', 'lazy')
STOP_STEPS = 3662
PLE_WEIGHT_DECAY = 0.05
TOKENS = STOP_STEPS * reference.TOKENS_PER_STEP
RESERVE_USD = 0.60
# Modal public base prices checked 2026-12-08. CPU and memory are capped below.
# Include the waiting coordinator; reserve covers startup, preflight and teardown.
PRICE_BASIS = {'gpu_a10_per_second': 0.000275, 'cpu_core_per_second': 0.0000131,
               'ram_gib_per_second': 0.00000222, 'source': 'https://modal.com/pricing',
               'checked_date': '2026-12-08'}
RESOURCE_USD_PER_SECOND = (PRICE_BASIS['gpu_a10_per_second']
                          + 4 * PRICE_BASIS['cpu_core_per_second']
                          + 16 * PRICE_BASIS['ram_gib_per_second']
                          + .125 * PRICE_BASIS['cpu_core_per_second']
                          + .25 * PRICE_BASIS['ram_gib_per_second'])
volume = reference.volume
image = reference.image.add_local_file(
    ROOT / 'scripts/modal_1b.py', remote_path=str(REMOTE / 'scripts/modal_1b.py'))
image = image.add_local_file(
    ROOT / 'scripts/modal_600m.py', remote_path=str(REMOTE / 'scripts/modal_600m.py'))
app = modal.App('miniple-600m-wd005')


def budget_seconds(budget_usd):
    if not math.isfinite(budget_usd) or budget_usd <= RESERVE_USD:
        raise ValueError(f'Provide an authorized --budget-usd above the ${RESERVE_USD} reserve')
    seconds = math.floor((budget_usd - RESERVE_USD) / RESOURCE_USD_PER_SECOND)
    if seconds > 29000:
        raise ValueError('This bounded campaign supports at most 29000 seconds; review larger allocations')
    return seconds


def build_command(mode, run):
    if mode not in MODES:
        raise ValueError('Expected off, eager or lazy')
    return reference.build_command(mode, run, stop_steps=STOP_STEPS,
                                   ple_weight_decay=PLE_WEIGHT_DECAY)


@app.function(image=image, volumes={'/data': volume}, timeout=1800,
              cpu=(2, 2), memory=(4096, 4096), retries=0, single_use_containers=True)
def preflight():
    reference.verify_prepared_data()


@app.function(image=image, gpu='A10', cpu=(4, 4), memory=(16384, 16384),
              volumes={'/data': volume}, timeout=29000, retries=0,
              max_containers=1, single_use_containers=True)
def train_arm(mode: str, campaign_id: str, deadline_unix: float):
    if time.time() >= deadline_unix:
        raise TimeoutError('Shared campaign deadline reached before training')
    run = Path('/data/runs') / f'compare_600m_wd005_{mode}_{campaign_id}'
    # Refuse reuse after infrastructure re-invocation. Never restart or resume silently.
    run.mkdir(parents=True, exist_ok=False)
    command = build_command(mode, run)
    gpu = subprocess.run(['nvidia-smi'], text=True, capture_output=True, check=True).stdout
    packages = subprocess.run(['python', '-m', 'pip', 'freeze'], text=True,
                              capture_output=True, check=True).stdout
    config = {'command': command, 'gpu': gpu, 'packages': packages.splitlines(),
              'source_sha256': {p.name: reference.file_sha256(p) for p in REMOTE.glob('*.py')},
              'launcher_sha256': {p.name: reference.file_sha256(p) for p in
                                  (REMOTE / 'scripts/modal_1b.py', REMOTE / 'scripts/modal_600m.py')},
              'seed': 1337, 'starting_condition': 'scratch', 'planned_tokens': TOKENS,
              'ple_decay': mode, 'ple_weight_decay': PLE_WEIGHT_DECAY,
              'schedule': 'unchanged 3B schedule, bounded prefix',
              'deadline_unix': deadline_unix, 'price_basis': PRICE_BASIS,
              'cpu_ram_caps': '4 CPU cores, 16 GiB RAM', 'resume': None}
    (run / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'Starting {mode}: {run}; target {TOKENS:,} tokens\n{gpu}', flush=True)
    try:
        remaining = deadline_unix - time.time()
        code = reference.run_training_process(command, run, timeout_seconds=remaining)
    finally:
        volume.commit()
    if code:
        raise RuntimeError(f'{mode} failed with code {code}; preserved logs at {run}')
    events = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    stop = next((e for e in reversed(events) if e['event'] == 'stopped'), None)
    if stop is None or (stop['step'], stop['tokens']) != (STOP_STEPS, TOKENS):
        raise RuntimeError(f'{mode} exited without the exact endpoint; inspect {run}')
    (run / 'checkpoint.sha256').write_text(reference.file_sha256(run / 'latest.pt') + '  latest.pt\n')
    volume.commit()
    print(f'Completed {mode}: {run}', flush=True)
    return str(run)


@app.function(image=image, timeout=30000, cpu=(.125, .125), memory=(256, 256),
              volumes={'/data': volume}, retries=0, single_use_containers=True)
def run_campaign(campaign_id: str, deadline_unix: float, budget_usd: float):
    summary_path = Path('/data/runs') / f'compare_600m_wd005_{campaign_id}.json'
    # A coordinator restart must not replay completed arms or reset the budget clock.
    if summary_path.exists():
        raise RuntimeError('Campaign already has a record; inspect it rather than replaying arms')
    summary = {'status': 'running', 'budget_usd': budget_usd, 'reserve_usd': RESERVE_USD,
               'deadline_unix': deadline_unix, 'price_basis': PRICE_BASIS,
               'resource_usd_per_second': RESOURCE_USD_PER_SECOND, 'completed_arms': {}}
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    volume.commit()
    try:
        if time.time() >= deadline_unix:
            raise TimeoutError('Campaign deadline reached before preflight')
        preflight.remote()
        for mode in MODES:
            if time.time() >= deadline_unix:
                raise TimeoutError('Campaign deadline reached; no further GPU arm launched')
            path = train_arm.remote(mode, campaign_id, deadline_unix)
            volume.reload()
            summary['completed_arms'][mode] = path
            summary_path.write_text(json.dumps(summary, indent=2) + '\n')
            volume.commit()
        summary['status'] = 'completed'
    except BaseException as error:
        summary['status'] = 'incomplete'
        summary['error'] = str(error)
        raise
    finally:
        summary_path.write_text(json.dumps(summary, indent=2) + '\n')
        volume.commit()
    print('Completed all three 600M arms: ' + json.dumps(summary['completed_arms']), flush=True)
    return summary


@app.local_entrypoint()
def main(budget_usd: float = 0.0, check_only: bool = False):
    if check_only:
        preflight.remote()
        return
    seconds = budget_seconds(budget_usd)
    campaign_id = uuid.uuid4().hex[:12]
    # Set once and pass by value: infrastructure retries cannot renew the clock.
    deadline_unix = time.time() + seconds
    call = run_campaign.spawn(campaign_id, deadline_unix, budget_usd)
    receipt = {'campaign_id': campaign_id, 'function_call_id': call.object_id,
               'budget_usd': budget_usd, 'reserve_usd': RESERVE_USD,
               'max_campaign_seconds': seconds, 'deadline_unix': deadline_unix,
               'modes': list(MODES), 'seed': 1337, 'tokens_per_arm': TOKENS,
               'ple_weight_decay': PLE_WEIGHT_DECAY,
               'paths': {m: f'/runs/compare_600m_wd005_{m}_{campaign_id}' for m in MODES}}
    output = ROOT / 'analysis/modal_600m_wd005' / f'launch_{campaign_id}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)
    print('Submitted. With --detach the cloud coordinator survives CLI disconnect.', flush=True)
    call.get()


if __name__ == '__main__':
    print('Use: modal run --detach scripts/modal_600m.py --budget-usd <authorized amount>')
