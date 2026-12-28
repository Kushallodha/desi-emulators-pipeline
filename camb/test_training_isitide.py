"""camb/training_isitide.sh does not overwrite a trained network (srun and sleep stubbed)."""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('trained', [True, False])
@pytest.mark.parametrize('task, network', [(0, 'isitide_idemodel1_cmb/PP'), (6, 'isitide_idemodel1/thetastar')])
def test_trained_network_is_kept(tmp_path, task, network, trained):
    for name in ['srun', 'sleep']:
        (tmp_path / name).write_text(f'#!/bin/bash\necho {name} >> {tmp_path}/calls\n')
        (tmp_path / name).chmod(0o755)
    save_directory = tmp_path / 'ide_emulator' / 'pilot_IDEModel1' / 'emulators' / network
    if trained:
        save_directory.mkdir(parents=True)
        (save_directory / 'weights.npy').touch()
    env = os.environ | {'PATH': f'{tmp_path}:{os.environ["PATH"]}', 'SCRATCH': str(tmp_path), 'ISITIDE_DIR': str(tmp_path),
                        'SLURM_ARRAY_TASK_ID': str(task), 'SLURM_CPUS_PER_TASK': '8'}
    process = subprocess.run(['bash', 'camb/training_isitide.sh', 'IDEModel1', 'pilot'], cwd=REPO, env=env)
    assert process.returncode == (2 if trained else 0)
    assert ('srun' in (tmp_path / 'calls').read_text()) != trained
