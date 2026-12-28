#!/bin/bash
# Submits the isitide chain for <config> <run> of camb/isitide_config.sh, each job starting when the previous one succeeded:
# generation -> prepare -> training (array of 7 networks) -> finalize (TT, TE, EE trained there) + validation.
# Usage: bash camb/submit_isitide.sh <config> <run>, e.g. bash camb/submit_isitide.sh IDEModel1 pilot

set -euo pipefail
cd "$(dirname "$0")/.."
source camb/isitide_config.sh "$1" "$2"  # stops on an unknown <config> or <run> before anything is submitted
if [[ -e $root_dir ]]; then
  echo "$root_dir exists: the generation refuses it" >&2
  exit 1
fi

generation=$(sbatch --parsable --time=$generation_time camb/data_generation_isitide.sh "$1" "$2")
prepare=$(sbatch --parsable --dependency=afterok:$generation --time=$prepare_time camb/prepare_isitide.sh "$1" "$2")
training=$(sbatch --parsable --dependency=afterok:$prepare --time=$training_time camb/training_isitide.sh "$1" "$2")
validation=$(sbatch --parsable --dependency=afterok:$training --time=$validation_time camb/finalize_validate_isitide.sh "$1" "$2")
echo "$1 $2: generation $generation, prepare $prepare, training $training (array), finalize + validation $validation"
echo "outputs in $run_dir, logs in $PWD/slurm-<job id>.out"
