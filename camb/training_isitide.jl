using Pkg
Pkg.activate(".")
using DataFrames
using ArgParse
using NPZ
using JSON
include(joinpath(@__DIR__, "..", "training_engine.jl"))

# Trains one leaf prepared by camb/prepare_isitide.py (inputs.npy, inputs.json, targets.npy) with the shared training engine,
# holding out (as the test set) every row of the samples in prepare's test_samples.json (samples.json: the sample of each row).
config = ArgParseSettings()
@add_arg_table config begin
    "--leaf_directory"
    help = "Specify the folder written by camb/prepare_isitide.py for this leaf."
    arg_type = String
    required = true
    "--save_directory"
    help = "Specify the directory where the emulator results will be stored (created if needed)."
    arg_type = String
    required = true
    "--network_architecture_path"
    help = "Specify the file path where the neural network architecture is specified."
    arg_type = String
    required = true
    "--batchsize"
    help = "Specify the batch size for computing the gradients."
    arg_type = Int
    required = true
    "--n_epoch"
    help = "Specify the number of epochs per run (for each run results are updated in file)."
    arg_type = Int
    required = true
    "--n_run"
    help = "Specify the number of runs for each learning rate."
    arg_type = Int
    required = true
    "--learning_rates"
    help = "Specify (comma separated) the different learning rates to iterate through."
    arg_type = String
    required = true
    "--test_samples"
    help = "Specify the held-out samples file written by camb/prepare_isitide.py (<prepared_dir>/test_samples.json)."
    arg_type = String
    required = true
end
parsed_args = parse_args(config)
leaf_directory = parsed_args["leaf_directory"]
save_directory = parsed_args["save_directory"]
learning_rates = parse.(Float64, split(parsed_args["learning_rates"], ","))
mkpath(save_directory)

# the grids and the PCA go with the weights, so that a later prepare cannot pair them with another basis
for name in readdir(leaf_directory)
    endswith(name, ".npy") && !(name in ("inputs.npy", "targets.npy")) && cp(joinpath(leaf_directory, name), joinpath(save_directory, name); force=true)
end
row_samples = String.(JSON.parsefile(joinpath(leaf_directory, "samples.json")))
test_rows = held_out_rows(row_samples, parsed_args["test_samples"], save_directory)
input_names = String.(JSON.parsefile(joinpath(leaf_directory, "inputs.json")))
inputs = npzread(joinpath(leaf_directory, "inputs.npy"))
targets = npzread(joinpath(leaf_directory, "targets.npy"))
constant = [j for j in 1:size(targets, 2) if minimum(targets[:, j]) == maximum(targets[:, j])]
isempty(constant) || error("target columns $(constant) are the same in every row: the min-max normalisation would divide by zero")
df = DataFrame(inputs, input_names)
df.observable = [targets[i, :] for i in 1:size(targets, 1)]

# PCA leaves: one shared output min/max (per-coefficient min/max over-weights the near-noise coefficients)
run_training(df, save_directory, parsed_args["network_architecture_path"], learning_rates, parsed_args["n_run"],
             parsed_args["n_epoch"], parsed_args["batchsize"]; test_rows=test_rows,
             common_out_minmax=isfile(joinpath(leaf_directory, "pca_projection.npy")))
