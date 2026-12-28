using EmulatorsTrainer
using JSON
using SimpleChains
using NPZ 
using AbstractCosmologicalEmulators



function held_out_rows(row_samples, test_samples_path, folder_output)
    """
    Marks the rows of the held-out samples listed in test_samples_path (written by camb/prepare_isitide.py), so that every row
    of one sample lands in the same split, and copies that file next to the weights.

    Arguments:
        'row_samples' -> The sample (directory name) of each row.
        'test_samples_path' -> The file listing the held-out samples.
        'folder_output' -> The folder path where the training weights and information will be stored.
    """
    test_samples = Set(String.(JSON.parsefile(test_samples_path)["samples"]))
    missing_samples = setdiff(test_samples, Set(row_samples))
    isempty(missing_samples) || error("$(length(missing_samples)) held-out samples of $(test_samples_path) are not in the training data")
    rows = [sample in test_samples for sample in row_samples]
    (any(rows) && !all(rows)) || error("$(test_samples_path) leaves no training or no test rows")
    cp(test_samples_path, joinpath(folder_output, "test_samples.json"); force=true)
    return rows
end


function run_training(df, folder_output, nn_setup_path, lr_list, n_run, n_epoch, batchsize; test_rows=nothing, common_out_minmax=false)
    """
    Takes in the dataframe of input parameters and output statistics along with other details,
    and runs the training, continuously saving the updated weights to file each time the test loss improves.
    
    Arguments:
        'df' -> The dataframe containing the input parameters and outputs (labelled "observable").
        'folder_output' -> The folder path where the training weights and information will be stored.
        'nn_setup_path' -> The file path containing the neural network architecture.
        'lr_list' -> The list of learning rates.
        'n_run' -> The number of repetitions of a given number of epochs for a fixed learning rate.
        'n_epoch' -> The number of epochs for each of the above runs.
        'batchsize' -> The batchsize for calculating gradients.
        'test_rows' -> The test rows (e.g. from held_out_rows); if nothing, a random 20% of the rows.
        'common_out_minmax' -> One min/max for all outputs (PCA coefficients: the loss is then the MSE of the decoded output).
    """ 

    # extracts parameter labels
    array_pars_in = names(df, Not(:observable))
    # extracts min/max input and output information and saves to file, then performs normalization
    in_array, out_array = EmulatorsTrainer.extract_input_output_df(df)
    in_minmax = EmulatorsTrainer.get_minmax_in(df, array_pars_in)
    out_minmax = EmulatorsTrainer.get_minmax_out(out_array)
    common_out_minmax && (out_minmax .= [minimum(out_minmax[:, 1]) maximum(out_minmax[:, 2])])
    npzwrite(joinpath(folder_output, "inminmax.npy"), in_minmax)
    npzwrite(joinpath(folder_output, "outminmax.npy"), out_minmax)
    EmulatorsTrainer.maximin_df!(df, in_minmax, out_minmax)
    # reads in the file specifying the neural network architecture and saves modified version to file
    NN_dict = JSON.parsefile(nn_setup_path)
    NN_dict["n_input_features"] = length(array_pars_in)
    NN_dict["n_output_features"] = length(df[!, "observable"][1])
    # records the input parameter names (in order) so that the emulator can be loaded without knowing them
    get!(NN_dict, "emulator_description", Dict{String, Any}())["parameters"] = join(array_pars_in, ", ")
    open(joinpath(folder_output, "nn_setup.json"), "w") do io
        JSON.print(io, NN_dict)
    end

    # initializes the minimization and calculates initial training/test losses
    mlpd = AbstractCosmologicalEmulators._get_nn_simplechains(NN_dict)
    if test_rows === nothing
        X, Y, Xtest, Ytest = EmulatorsTrainer.getdata(df)
    else
        X, Y = EmulatorsTrainer.extract_input_output_df(df[.!test_rows, :])
        Xtest, Ytest = EmulatorsTrainer.extract_input_output_df(df[test_rows, :])
        X, Y, Xtest, Ytest = Float64.(X), Float64.(Y), Float64.(Xtest), Float64.(Ytest)  # as getdata
    end
    p = SimpleChains.init_params(mlpd)
    G = SimpleChains.alloc_threaded_grad(mlpd)
    mlpdloss = SimpleChains.add_loss(mlpd, SquaredLoss(Y))
    mlpdtest = SimpleChains.add_loss(mlpd, SquaredLoss(Ytest))
    report = p -> begin
        train = mlpdloss(X, p)
        test = mlpdtest(Xtest, p)
        @info "Loss:" train test
    end
    test_loss = mlpdtest(Xtest, p)
    println("Initial Test Loss: ", test_loss)
    # iterates through the different learning rates performs a certain number of separate runs per number of epochs specified 
    # and continually saves progress (if test loss improves) as you go
    for lr in lr_list
        for i in 1:n_run
            @time SimpleChains.train_batched!(G, p, mlpdloss, X, SimpleChains.ADAM(lr), n_epoch; batchsize=batchsize)
            report(p)
            test = mlpdtest(Xtest, p)
            npzwrite(joinpath(folder_output, "current_iteration.npy"), Array([test, lr, i]))
            if test_loss > test
                npzwrite(joinpath(folder_output, "weights.npy"), p)
                npzwrite(joinpath(folder_output, "best_test_loss.npy"), Array([test, lr, i])) # keeps track of best test loss so far (and which run it occurred)
                test_loss = test
                @info "New best test loss: $test (Saved weights)"
            end
        end
    end
end