#!/bin/bash
#SBATCH --account=desi
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH --job-name=finalize_validate_isitide
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G

# Finalizes the trained networks of <config> <run> of camb/isitide_config.sh for desilike's ACECosmology: the isitide leaves, then TT, TE and
# EE (trained here, a few minutes each, as they need thetastar) and PP with the early_cdm settings of the samples. Then validates them on the held-out samples (<run_dir>/validation.json).
# Usage: sbatch camb/finalize_validate_isitide.sh <config> <run> (or camb/submit_isitide.sh).

source isitide_env.sh
source camb/isitide_config.sh "$1" "$2"
set -e
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
python_run="srun -n1 -c $SLURM_CPUS_PER_TASK --cpu-bind=cores python"

$python_run camb/finalize_isitide.py "$prepared_dir" "${base_dir}/${engine}"
for spectrum in TT TE EE; do
  [[ -e ${base_dir}/${cmb_engine}/${spectrum}/weights.npy ]] || $python_run camb/training_cmb_isitide.py "$root_dir" "$prepared_dir" "${base_dir}/${engine}" "${base_dir}/${cmb_engine}" $spectrum
done
$python_run camb/finalize_capse.py "${base_dir}/${cmb_engine}" --samples "$root_dir"
$python_run camb/validate_isitide.py "$root_dir" "$base_dir" "$engine" "$cmb_engine" --out "${run_dir}/validation.json"
