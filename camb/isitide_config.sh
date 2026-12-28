# Settings of the isitide emulator runs, sourced by the camb/*isitide*.sh job scripts as: source camb/isitide_config.sh <config> <run>
# <config>: IDEModel1-3 (beta), IDEModel1-3_w0wa (beta, w0, wa) or IDEModel1-3thaw (beta, w0, wp; w_b = 0.5), all with omch2_early (option B)
# <run>: pilot or production; n_samples counts draws before the failed ones (no omch2 today, w0 + wa >= 0, no H0 in the window) are dropped

# Training boxes "low,high" in pipeline names, <config>:<name> overriding <name>; 100 theta_* (thetastar) is drawn in place of H0
declare -A box=(
  [ln10As]=2.98,3.14 [ns]=0.945,0.995 [ombh2]=0.019,0.025 [tau]=0.02,0.11 [omch2_early]=0.113,0.126 [thetastar]=1.0390,1.0430
  [IDEModel1:beta]=-0.9,1
  [IDEModel1_w0wa:beta]=-0.9,1 [IDEModel1_w0wa:w0]=-1.8,0.35 [IDEModel1_w0wa:wa]=-3,1.4
  [IDEModel2:beta]=-0.03,0.03
  [IDEModel2_w0wa:beta]=-0.1,0.04 [IDEModel2_w0wa:w0]=-1.8,0.35 [IDEModel2_w0wa:wa]=-3,1.4
  [IDEModel3:beta]=-1,1
  [IDEModel3_w0wa:beta]=-1,1 [IDEModel3_w0wa:w0]=-1.8,0.35 [IDEModel3_w0wa:wa]=-3,1.4
  [IDEModel1thaw:beta]=-0.9,1 [IDEModel1thaw:w0]=-1,1 [IDEModel1thaw:wp]=0,30
  [IDEModel2thaw:beta]=-0.08,0.03 [IDEModel2thaw:w0]=-1,1 [IDEModel2thaw:wp]=0,30
  [IDEModel3thaw:beta]=-1,1 [IDEModel3thaw:w0]=-1,1 [IDEModel3thaw:wp]=0,30
)
h0_window=54.5,77  # H0 range in which each sample's H0 is solved: a sample whose thetastar needs an H0 outside it is dropped

config=$1
run=$2
model=${config%_w0wa}
parameters=ln10As,ns,thetastar,ombh2,omch2_early,tau,beta
[[ $config == *_w0wa ]] && parameters+=,w0,wa
[[ $model == *thaw ]] && parameters+=,w0,wp
lower_bounds=""
upper_bounds=""
for name in ${parameters//,/ }; do
  range=${box[$config:$name]:-${box[$name]:-}}
  if [[ ! $range =~ ^[-+.0-9eE]+,[-+.0-9eE]+$ ]]; then
    echo "camb/isitide_config.sh: no box for $name of $config ('$range')" >&2
    exit 1
  fi
  lower_bounds+=${lower_bounds:+,}${range%,*}
  upper_bounds+=${upper_bounds:+,}${range#*,}
done

# Capse: 512 Chebyshev-Lobatto nodes over 2 <= ell <= lmax (EE: dense 2..19 below them); held-out samples: whole cosmologies
lmax=9500
n_nodes=512
test_fraction=0.1
test_seed=0
network_architecture_path=nn_setup_64x5.json
case $run in
  pilot)
    n_samples=500; random_seed=1; generation_time=02:00:00; prepare_time=02:00:00; training_time=04:00:00; validation_time=02:00:00
    batchsize=128; n_epoch=1000; n_run=10; learning_rates=1e-4,3e-5,1e-5,3e-6 ;;
  production)  # the training schedule of camb/training_capse.sh (P(k) leaves ~13 h, the others less, on 4 cores)
    declare -A production_samples=([IDEModel1_w0wa]=15000 [IDEModel2]=9000 [IDEModel2_w0wa]=28000 [IDEModel2thaw]=11000)  # ~5000 kept: the H0 window and w0 + wa >= 0 drop ~65% of Model 1 w0wa draws, the theta_* band 43/82/55% of Model 2
    n_samples=${production_samples[$config]:-5000}; random_seed=2; generation_time=06:00:00; prepare_time=16:00:00; training_time=48:00:00; validation_time=04:00:00
    batchsize=1024; n_epoch=2000; n_run=30; learning_rates=1e-4,3e-5,1e-5,3e-6,1e-6,3e-7 ;;
  *)
    echo "camb/isitide_config.sh: <run> must be pilot or production, got '$run'" >&2
    exit 1 ;;
esac

run_dir=${SCRATCH}/ide_emulator/${run}_${config}
root_dir=${run_dir}/samples
prepared_dir=${run_dir}/prepared
base_dir=${run_dir}/emulators
engine=isitide_${config,,}
cmb_engine=${engine}_cmb
