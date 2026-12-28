#!/bin/bash
#SBATCH --account=desi
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH --job-name=smoke_isitide
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=2
#SBATCH --mem=470G

# Whole chain on N_SAMPLES (24) IDEModel1 samples, plus 2 IDEModel1thaw ones (generation only); sbatch, or serially with bash

source isitide_env.sh
set -eo pipefail
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  export JULIA_TOTAL_TASKS=$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | grep -m1 '^NumTasks=' | cut -d= -f2)
  export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
  launch="srun -N1 -n1 --mpi=none --cpu-bind=none --overlap env SLURM_CPU_BIND=cores"  # see camb/data_generation_isitide.sh
else
  unset JULIA_TOTAL_TASKS
  export OMP_NUM_THREADS=8
  launch=""
fi

out_dir=${1:-${SCRATCH}/ide_emulator/smoke_${SLURM_JOB_ID:-local}}
lmax=9500
n_nodes=64
mkdir -p "${out_dir}"

run_generation() {
  local model=$1 parameters=$2 lower=$3 upper=$4 n_samples=$5 root_dir=$6
  local start=$(date +%s)
  $launch julia --project=$JULIA_PROJECT camb/data_generation_isitide.jl --emulator_type=joint --dark_energy_model="$model" \
    --H0_window=54.5,77 --parameters="$parameters" --lower_bounds="$lower" --upper_bounds="$upper" \
    --n_samples=$n_samples --random_seed=0 --root_dir="$root_dir"
  mv "${root_dir}/.dataset_metadata.json" "${root_dir}_metadata.json"  # the training reads every entry of root_dir as a sample
  echo "${model}: $(ls "$root_dir" | wc -l) samples, $(ls "${root_dir}_failed" | wc -l) failed, $(( $(date +%s) - start )) s"
}

# 1. IDEModel1, and the thawing path; 100 theta_* in the production band
run_generation IDEModel1 "ln10As,ns,thetastar,ombh2,omch2_early,tau,beta" "3.0,0.96,1.0390,0.019,0.114,0.05,-0.5" \
  "3.1,0.98,1.0430,0.025,0.125,0.08,0.3" "${N_SAMPLES:-24}" "${out_dir}/samples"
run_generation IDEModel1thaw "ln10As,ns,thetastar,ombh2,omch2_early,tau,beta,w0,wp" "3.0,0.96,1.0390,0.019,0.114,0.05,-0.6,-1,0" \
  "3.1,0.98,1.0430,0.025,0.125,0.08,-0.2,-0.5,30" 2 "${out_dir}/samples_thaw"
export OMP_NUM_THREADS=8

# 2. prepare (a larger held-out fraction than production's 0.1, for a few validation samples)
python camb/prepare_isitide.py "${out_dir}/samples" "${out_dir}/prepared" --test_fraction=0.2

# 3. a few epochs per network
save_directory="${out_dir}/emulators/isitide_model1_cmb/PP"
mkdir -p "${save_directory}"
cp class_velocileptors/supporting_files/Capse/postprocessing_PP.py "${save_directory}/postprocessing.py"
cp class_velocileptors/supporting_files/Capse/postprocessing_PP.jl "${save_directory}/postprocessing.jl"
julia -t 8 camb/training_capse.jl --spectrum=PP --n_nodes=${n_nodes} --lmax=${lmax} --dataset_directory="${out_dir}/samples" \
  --save_directory="${save_directory}" --network_architecture_path=nn_setup_64x5.json --batchsize=8 \
  --n_epoch=100 --n_run=1 --learning_rates=1e-3 --test_samples="${out_dir}/prepared/test_samples.json"
for leaf in pk_cb pk_now background rdrag sigma8 thetastar; do
  julia -t 8 camb/training_isitide.jl --leaf_directory="${out_dir}/prepared/${leaf}" --save_directory="${out_dir}/emulators/isitide_model1/${leaf}" \
    --network_architecture_path=nn_setup_64x5.json --batchsize=16 --n_epoch=1000 --n_run=1 --learning_rates=1e-3 \
    --test_samples="${out_dir}/prepared/test_samples.json"
done

# 4. finalize, with the TT, TE and EE trainings in between
python camb/finalize_isitide.py "${out_dir}/prepared" "${out_dir}/emulators/isitide_model1"
for spectrum in TT TE EE; do  # these need thetastar
  python camb/training_cmb_isitide.py "${out_dir}/samples" "${out_dir}/prepared" "${out_dir}/emulators/isitide_model1" "${out_dir}/emulators/isitide_model1_cmb" ${spectrum} --steps 1000
done
python camb/finalize_capse.py "${out_dir}/emulators/isitide_model1_cmb" --samples "${out_dir}/samples"

# 5. validation on the held-out samples
python camb/validate_isitide.py "${out_dir}/samples" "${out_dir}/emulators" isitide_model1 isitide_model1_cmb --out "${out_dir}/validation.json"
