"""Tests of camb/prepare_isitide.py. test_n_workers_is_serial prepares 6 IDEModel1 production samples twice (cosmoprimo's isitide
fiducial runs isitide once in each process): run it on a compute node, in the isitide env (isitide_env.sh)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PILOT = Path(os.environ.get('SCRATCH', '/nonexistent')) / 'ide_emulator' / 'production_IDEModel1' / 'samples'  # read only


@pytest.mark.slow
@pytest.mark.skipif(not PILOT.is_dir(), reason=f'no pilot samples in {PILOT}')
def test_n_workers_is_serial(tmp_path):
    root = tmp_path / 'R'
    shutil.copytree(f'{PILOT}_grids', f'{root}_grids')
    for path in sorted(PILOT.iterdir())[:6]:
        shutil.copytree(path, root / path.name)
    for n_workers in (1, 4):
        subprocess.run([sys.executable, 'camb/prepare_isitide.py', str(root), str(tmp_path / f'P{n_workers}'),
                        '--n_workers', str(n_workers)], check=True, cwd=REPO)
    files = sorted(path.relative_to(tmp_path / 'P1') for path in (tmp_path / 'P1').rglob('*') if path.is_file())
    assert files == sorted(path.relative_to(tmp_path / 'P4') for path in (tmp_path / 'P4').rglob('*') if path.is_file())
    assert {path.parts[0] for path in files} >= {'pk_cb', 'pk_now', 'background', 'rdrag', 'sigma8', 'thetastar'}
    for path in files:  # byte for byte: every leaf array and json, pk_now (the parallel part) included
        assert (tmp_path / 'P1' / path).read_bytes() == (tmp_path / 'P4' / path).read_bytes(), path


@pytest.mark.parametrize('cpus', [16, 2, 1])
def test_job_runs_one_worker_per_core(tmp_path, cpus):
    """camb/prepare_isitide.sh (srun stubbed, $SCRATCH in tmp_path) runs prepare with one no-wiggle worker per core of the job, two
    hardware threads each: --n_workers = SLURM_CPUS_PER_TASK / 2, at least 1."""
    stubs, calls = tmp_path / 'stubs', tmp_path / 'srun_calls.txt'
    stubs.mkdir()
    (stubs / 'srun').write_text(f'#!/bin/bash\necho "$@" >> {calls}\n')
    (stubs / 'srun').chmod(0o755)
    env = os.environ | {'PATH': f'{stubs}:{os.environ["PATH"]}', 'SCRATCH': str(tmp_path / 'scratch'), 'ISITIDE_DIR': str(tmp_path),
                        'SLURM_CPUS_PER_TASK': str(cpus)}
    process = subprocess.run(['bash', 'camb/prepare_isitide.sh', 'IDEModel1', 'pilot'], cwd=REPO, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    (call,) = calls.read_text().splitlines()
    assert 'camb/prepare_isitide.py' in call.split() and f'--n_workers={max(cpus // 2, 1)}' in call.split()
