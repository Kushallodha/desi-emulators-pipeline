#!/bin/bash
# Source from the repo root, in a Python env with desilike (ide-ace) and cosmoprimo, with julia 1.12.1 (the Manifest's) on PATH
export PYTHONPATH=${ISITIDE_DIR:?export ISITIDE_DIR, the isitIDE checkout}:${PYTHONPATH}

export PYTHON=$(which python)
export JULIA_DEPOT_PATH=${SCRATCH}/ide_emulator/julia_depot
export JULIA_PROJECT=$PWD
export JULIA_WORKER_TIMEOUT=600
export LC_ALL=C
export LANG=C
