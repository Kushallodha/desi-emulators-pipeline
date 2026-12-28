#!/bin/bash
#SBATCH --account=desi
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH --job-name=prepare_isitide
#SBATCH --time=16:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

# camb/prepare_isitide.py for <config> <run> of camb/isitide_config.sh: held-out samples, pk_now, PCA and the leaves' training sets.
# The no-wiggle spectra are filtered by one worker per core (--n_workers; byte-identical to the serial ones), ~0.6 GB each on
# IDE samples, plus its share of the samples.
# Usage: sbatch camb/prepare_isitide.sh <config> <run> (or camb/submit_isitide.sh).

source isitide_env.sh
source camb/isitide_config.sh "$1" "$2"
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))  # one thread per core (2 hardware threads each)

srun -n1 -c $SLURM_CPUS_PER_TASK --cpu-bind=cores python camb/prepare_isitide.py "$root_dir" "$prepared_dir" \
  --test_fraction=$test_fraction --test_seed=$test_seed --n_workers=$(( SLURM_CPUS_PER_TASK > 1 ? SLURM_CPUS_PER_TASK / 2 : 1 ))
