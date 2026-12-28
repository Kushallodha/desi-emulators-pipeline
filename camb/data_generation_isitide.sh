#!/bin/bash
#SBATCH --account=desi
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH --job-name=datageneration_isitide
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=2
#SBATCH --mem=470G

# Joint isitide generation (Capse spectra, P_cb(k, z), background table, derived.json) for <config> <run> of camb/isitide_config.sh:
# 128 single-thread workers, one per core. Usage: sbatch camb/data_generation_isitide.sh <config> <run> (or camb/submit_isitide.sh).

source isitide_env.sh
source camb/isitide_config.sh "$1" "$2"
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JULIA_TOTAL_TASKS=$(
  scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | grep -m1 '^NumTasks=' | cut -d= -f2
)
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK  # read by the workers' srun (SlurmClusterManager), which takes no -c
mkdir -p "$run_dir"

# The main process in its own step, as camb/data_generation.sh; SLURM_CPU_BIND, set inside that step (whose own value is none),
# makes the workers' srun bind each worker to a core
srun -N1 -n1 --mpi=none --cpu-bind=none --overlap env SLURM_CPU_BIND=cores julia --project=$JULIA_PROJECT camb/data_generation_isitide.jl \
  --emulator_type=joint --dark_energy_model="$model" --H0_window=$h0_window --parameters="$parameters" \
  --lower_bounds="$lower_bounds" --upper_bounds="$upper_bounds" --n_samples=$n_samples --random_seed=$random_seed --root_dir="$root_dir"
mv "${root_dir}/.dataset_metadata.json" "${root_dir}_metadata.json"  # the training reads every entry of root_dir as a sample
echo "$config $run: $(ls "$root_dir" | wc -l) samples, $(ls "${root_dir}_failed" | wc -l) failed"
