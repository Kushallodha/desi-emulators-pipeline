"""Tests of camb/training_isitide.sh, run as an array task with srun and sleep stubbed (no Julia runs) and $SCRATCH in a temporary
directory: a save directory that already holds weights is refused before anything is written to it."""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NETWORKS = ['PP', 'pk_cb', 'pk_now', 'background', 'rdrag', 'sigma8', 'thetastar']


def train(tmp_path, task, existing):
    """Array task *task* of training_isitide.sh for IDEModel1 pilot, its save directory holding the files *existing* first;
    returns the finished process, the save directory and the arguments of each srun call."""
    stubs, calls = tmp_path / 'stubs', tmp_path / 'srun_calls.txt'
    stubs.mkdir()
    (stubs / 'srun').write_text(f'#!/bin/bash\necho "$@" >> {calls}\n')
    (stubs / 'sleep').write_text('#!/bin/bash\n')
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    engine = 'isitide_idemodel1_cmb' if task == 0 else 'isitide_idemodel1'
    save_directory = tmp_path / 'scratch' / 'ide_emulator' / 'pilot_IDEModel1' / 'emulators' / engine / NETWORKS[task]
    for name in existing:
        save_directory.mkdir(parents=True, exist_ok=True)
        (save_directory / name).write_bytes(b'old')
    env = os.environ | {'PATH': f'{stubs}:{os.environ["PATH"]}', 'SCRATCH': str(tmp_path / 'scratch'), 'ISITIDE_DIR': str(tmp_path),
                        'SLURM_ARRAY_TASK_ID': str(task), 'SLURM_CPUS_PER_TASK': '8'}
    process = subprocess.run(['bash', 'camb/training_isitide.sh', 'IDEModel1', 'pilot'], cwd=REPO, env=env, capture_output=True, text=True)
    return process, save_directory, calls.read_text().splitlines() if calls.is_file() else []


@pytest.mark.parametrize('task', [0, 1, 6])  # Capse PP, the pk_cb and thetastar leaves
def test_refuses_saved_weights(tmp_path, task):
    """A rerun into a save directory with weights would replace them at its first improvement (the trainers start from new random
    weights): refused, exit 2, nothing run and nothing written."""
    existing = ['weights.npy', 'nn_setup.json', 'inminmax.npy'] + (['postprocessing.py'] if task == 0 else [])
    process, save_directory, calls = train(tmp_path, task, existing)
    assert process.returncode == 2, process.stdout + process.stderr
    assert 'already holds weights' in process.stderr and str(save_directory) in process.stderr
    assert not calls
    assert sorted(path.name for path in save_directory.iterdir()) == sorted(existing)
    assert all((save_directory / name).read_bytes() == b'old' for name in existing)


@pytest.mark.parametrize('task', [0, 1])
@pytest.mark.parametrize('existing', [[], ['postprocessing.py', 'inminmax.npy', 'nn_setup.json']])  # none, or left before any weights
def test_trains_without_weights(tmp_path, task, existing):
    process, save_directory, calls = train(tmp_path, task, existing)
    assert process.returncode == 0, process.stdout + process.stderr
    assert len(calls) == 1 and f'--save_directory={save_directory}' in calls[0].split()
