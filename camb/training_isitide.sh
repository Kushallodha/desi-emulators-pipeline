#!/bin/bash
#SBATCH --account=desi
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH --job-name=training_isitide
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-6

# Trains one network per array task for <config> <run> of camb/isitide_config.sh: the Capse spectrum PP, then the isitide leaves.
# TT, TE and EE need the finalized thetastar: camb/finalize_validate_isitide.sh. All hold out prepare's test samples.
# Usage: sbatch camb/training_isitide.sh <config> <run> (or camb/submit_isitide.sh).

sleep $((SLURM_ARRAY_TASK_ID * 30))

source isitide_env.sh
source camb/isitide_config.sh "$1" "$2"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

NETWORKS=(PP pk_cb pk_now background rdrag sigma8 thetastar)
network=${NETWORKS[$SLURM_ARRAY_TASK_ID]}
# one Julia thread per core (2 hardware threads each), bound
julia_run="srun -n1 -c $SLURM_CPUS_PER_TASK --cpu-bind=cores julia -t $((SLURM_CPUS_PER_TASK / 2))"
options=(--network_architecture_path="$network_architecture_path" --batchsize=$batchsize --n_epoch=$n_epoch --n_run=$n_run
         --learning_rates="$learning_rates" --test_samples="${prepared_dir}/test_samples.json")
save_directory="${base_dir}/${engine}/${network}"
[[ $network == PP ]] && save_directory="${base_dir}/${cmb_engine}/${network}"
# The trainers do not resume: a rerun would replace the trained network, even with a worse one
if [[ -e $save_directory/weights.npy ]]; then
  echo "camb/training_isitide.sh: $save_directory already holds weights (weights.npy): move it aside to retrain $network" >&2
  exit 2
fi

if [[ $network == PP ]]; then
  mkdir -p "$save_directory"
  # PP is only rescaled by As (no tau factor), so it has its own postprocessing
  cp class_velocileptors/supporting_files/Capse/postprocessing_PP.py "${save_directory}/postprocessing.py"
  cp class_velocileptors/supporting_files/Capse/postprocessing_PP.jl "${save_directory}/postprocessing.jl"
  $julia_run camb/training_capse.jl --spectrum="$network" --n_nodes=$n_nodes --lmax=$lmax --dataset_directory="$root_dir" \
    --save_directory="$save_directory" "${options[@]}"
else
  $julia_run camb/training_isitide.jl --leaf_directory="${prepared_dir}/${network}" --save_directory="$save_directory" "${options[@]}"
fi
