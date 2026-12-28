using Distributed
using SlurmClusterManager
using ArgParse
using Random
using EmulatorsTrainer
using PyCall
using NPZ
using JSON3
using LinearAlgebra



# camb/data_generation.jl for isitide, plus derived.json, the failed samples, option B (omch2_early; thetastar for H0) and 'joint'



# Argument parsing
config = ArgParseSettings()
@add_arg_table config begin
    "--emulator_type"
    help = "Specify which emulator type to create: 'capse', or 'joint' (capse + P_cb(k, z) + background table)."
    arg_type = String
    required = true
    "--z_pk"
    help = "Specify (comma separated) the min, max and number of the linear redshifts of P_cb ('joint' only)."
    arg_type = String
    default = "0.1,2.1,21"
    "--k_pk"
    help = "Specify (comma separated) the min, max (in h/Mpc) and number of the log-spaced wavenumbers of P_cb ('joint' only; cubic interpolation of 200 points errs by 1.5e-3 at BAO scales, of 1000 by 8e-6)."
    arg_type = String
    default = "1e-4,10,1000"
    "--z_bg"
    help = "Specify (comma separated) the max and number of the redshifts of the background table, log-spaced in 1+z from z = 0 ('joint' only; fkptjax-IDE needs z > 51)."
    arg_type = String
    default = "55,200"
    "--dark_energy_model"
    help = "Specify the isitide dark energy model (e.g. 'IDEModel1')."
    arg_type = String
    default = "IDEModel1"
    "--H0_window"
    help = "Specify (comma separated) the H0 range of a 'thetastar' box, in which each sample's H0 is solved (required with 'thetastar' only)."
    arg_type = String
    default = nothing
    "--parameters"
    help = "Specify (comma separated) the labels for the parameters of the emulator."
    arg_type = String
    required = true
    "--lower_bounds"
    help = "Specify (comma separated) the lower bounds for each of the parameters."
    arg_type = String
    required = true
    "--upper_bounds"
    help = "Specify (comma separated) the upper bounds for each of the parameters."
    arg_type = String
    required = true
    "--n_samples"
    help = "Specify the raw (before filtering) number of data samples to generate."
    arg_type = Int64
    required = true
    "--random_seed"
    help = "Specify (if desired) the random seed so the data samples can be reproduced exactly."
    arg_type = Int64
    default = nothing
    "--root_dir"
    help = "Specify the directory where the data samples will be stored."
    arg_type = String
    required = true
end
parsed_args = parse_args(config)
emulator_type = parsed_args["emulator_type"]
dark_energy_model = parsed_args["dark_energy_model"]
parameters = parsed_args["parameters"]
lower_bounds = parsed_args["lower_bounds"]
upper_bounds = parsed_args["upper_bounds"]
n_samples = parsed_args["n_samples"]
random_seed = parsed_args["random_seed"]
root_dir = parsed_args["root_dir"]
parameters = String.(split(parameters, ","))
lower_bounds = parse.(Float64, split(lower_bounds, ","))
upper_bounds = parse.(Float64, split(upper_bounds, ","))
emulator_type in ["capse", "joint"] || error("--emulator_type must be 'capse' or 'joint', got '$(emulator_type)'")
thaw = endswith(dark_energy_model, "thaw")
thaw && !("wp" in parameters) && error("$(dark_energy_model) needs the parameter 'wp' (isitide's default w_p = 0 differs from the chains')")
!thaw && "wp" in parameters && error("'wp' is for the 'IDEModel*thaw' models only")
thaw && "wa" in parameters && error("$(dark_energy_model) has no free wa (isitide sets it for halofit from w0)")
"omch2_early" in parameters && "omch2" in parameters && error("give 'omch2_early' or 'omch2', not both")
"thetastar" in parameters && !("omch2_early" in parameters) && error("'thetastar' needs 'omch2_early' (option B)")
("thetastar" in parameters) == (parsed_args["H0_window"] === nothing) && error("--H0_window goes with a 'thetastar' box, and only with it")
thetastar_index = findfirst(==("thetastar"), parameters)
theta_band = thetastar_index === nothing ? nothing : Dict("thetastar" => [lower_bounds[thetastar_index], upper_bounds[thetastar_index]],
                                                          "H0" => parse.(Float64, split(parsed_args["H0_window"], ",")))
thetastar_path = joinpath(@__DIR__, "isitide_thetastar.py")
z_pk_min, z_pk_max, n_z_pk = split(parsed_args["z_pk"], ",")
z_pk = collect(range(parse(Float64, z_pk_min), parse(Float64, z_pk_max), length=parse(Int, n_z_pk)))
k_pk_min, k_pk_max, n_k_pk = split(parsed_args["k_pk"], ",")
k_pk = exp10.(range(log10(parse(Float64, k_pk_min)), log10(parse(Float64, k_pk_max)), length=parse(Int, n_k_pk)))
z_bg_max, n_z_bg = split(parsed_args["z_bg"], ",")
z_bg = expm1.(range(0, log1p(parse(Float64, z_bg_max)), length=parse(Int, n_z_bg)))
failed_dir = root_dir * "_failed"
mkpath(failed_dir)



# Sets up Slurm workers
distributed = haskey(ENV, "JULIA_TOTAL_TASKS")
if distributed
    ENV["SLURM_NTASKS"] = ENV["JULIA_TOTAL_TASKS"]
    mgr = SlurmManager(;launch_timeout = 600.0, srun_post_exit_sleep = 2.0)
    addprocs(mgr)
end

@everywhere begin
    using Random, EmulatorsTrainer, PyCall, NPZ, JSON3, LinearAlgebra
end

@everywhere begin
    random_seed = $random_seed
    n_samples = $n_samples
    parameters = $parameters
    lower_bounds = $lower_bounds
    upper_bounds = $upper_bounds
    emulator_type = $emulator_type
    dark_energy_model = $dark_energy_model
    thaw = $thaw
    theta_band = $theta_band
    thetastar_path = $thetastar_path
    root_dir = $root_dir
    failed_dir = $failed_dir
    z_pk = $z_pk
    k_pk = $k_pk
    z_bg = $z_bg
end

@everywhere begin
    # Generates the latin hypercube samples
    if random_seed != nothing
        Random.seed!(random_seed)
    end
    samples = create_training_dataset(n_samples, lower_bounds, upper_bounds)

    # Filters out bad unphysical samples with w0+wa>0 (if exist)
    if "w0" in parameters && "wa" in parameters
        w0_ind = findfirst(==("w0"), parameters)
        wa_ind = findfirst(==("wa"), parameters)
        w0wa_cond = (samples[w0_ind, :] .+ samples[wa_ind, :]) .< 0
        samples = samples[:, w0wa_cond]
    end

    # Imports necessary python packages from PyCall
    np = pyimport("numpy")
    camb = pyimport("isitide")  # isitide keeps CAMB's python API
    if "omch2_early" in parameters
        # desilike's early-CDM module, from its file: importing the desilike package would start MPI in every worker
        importlib_util = pyimport("importlib.util")
        early_path = joinpath(importlib_util.find_spec("desilike").submodule_search_locations[1], "theories", "ide_early_cdm.py")
        early_spec = importlib_util.spec_from_file_location("ide_early_cdm", early_path)
        early_module = importlib_util.module_from_spec(early_spec)
        early_spec.loader.exec_module(early_module)
    end
    if "thetastar" in parameters
        thetastar_spec = importlib_util.spec_from_file_location("isitide_thetastar", thetastar_path)
        thetastar_module = importlib_util.module_from_spec(thetastar_spec)
        thetastar_spec.loader.exec_module(thetastar_module)
    end


    function camb_script(cosmo_dict, root_path)
        """
        Function to generate the necessary data samples for the given set of cosmological parameters.

        Arguments:
            'cosmo_dict' -> The dictionary of cosmological parameters associated with the particular data sample.
            'root_path' -> The folder path where the data samples will be stored.
        """
        pars = nothing
        results = nothing
        cmb = nothing
        lens = nothing
        rand_str = randstring(10)
        try
            sample_path = root_path * "/" * rand_str # creates folder path for this particular data sample

            # Extracts the cosmological parameters from the dictionary
            h = haskey(cosmo_dict, "H0") ? cosmo_dict["H0"] / 100 : nothing  # a thetastar box: solved below
            ombh2 = cosmo_dict["ombh2"]
            ln10As = haskey(cosmo_dict, "ln10As") ? cosmo_dict["ln10As"] : 3.044
            ns = haskey(cosmo_dict, "ns") ? cosmo_dict["ns"] : 0.9649
            w0 = haskey(cosmo_dict, "w0") ? cosmo_dict["w0"] : -1 # fixes w0, wa = -1, 0 if not varied in model
            wa = haskey(cosmo_dict, "wa") ? cosmo_dict["wa"] : 0
            beta = haskey(cosmo_dict, "beta") ? cosmo_dict["beta"] : 0
            wp = haskey(cosmo_dict, "wp") ? cosmo_dict["wp"] : nothing  # the thawing models only
            Mnu_in_dict = haskey(cosmo_dict, "Mnu")
            Mnu = Mnu_in_dict ? cosmo_dict["Mnu"] : 0.06 # sum of neutrino mass
            N_ncdm = Mnu_in_dict ? 3 : 1
            tau = haskey(cosmo_dict, "tau") ? cosmo_dict["tau"] : nothing
            dark_energy = Dict(:dark_energy_model => dark_energy_model, :w => w0, :wa => wa, :beta => beta)
            thaw && merge!(dark_energy, Dict(:wp => wp, :wb => 0.5))
            # the background and recombination besides H0, ombh2, omch2 and the dark energy (also those of the thetastar solve)
            background_settings = Dict(:omk => 0, :neutrino_hierarchy => "degenerate", :num_massive_neutrinos => N_ncdm, :mnu => Mnu, :nnu => 3.044,
                                       :TCMB => 2.7255, :bbn_predictor => "PRIMAT_Yp_DH_ErrorMC_2021.dat",  # Y_He from omega_b (user choice)
                                       :recombination_model => "CosmoRec")
            if haskey(cosmo_dict, "omch2_early")
                # the early_cdm settings: all arguments of omega_cdm_early held fixed here, which desilike reads from the emulators
                early_cdm = Dict{String, Any}("dark_energy_model" => dark_energy_model, "z_e" => 1100.0, "T_cmb" => 2.7255,
                                              "N_eff" => 3.044, "num_massive_neutrinos" => N_ncdm)
                Mnu_in_dict || (early_cdm["m_ncdm"] = Float64(Mnu))
                haskey(cosmo_dict, "w0") || (early_cdm["w0"] = Float64(w0))
                thaw || haskey(cosmo_dict, "wa") || (early_cdm["wa"] = Float64(wa))
                thaw && (early_cdm["wb"] = 0.5)
                early_kwargs = merge(Dict(:w0 => Float64(w0), :wa => Float64(wa), :wp => wp, :m_ncdm => Float64(Mnu)),
                                     Dict(Symbol(key) => value for (key, value) in early_cdm))
                if h === nothing
                    # the H0 of the drawn 100 theta_*, within the window; capse_dict.json then holds H0, the network input
                    H0 = thetastar_module.solve_H0(cosmo_dict["thetastar"], theta_band["H0"], cosmo_dict["omch2_early"], ombh2,
                                                   early_module.omega_cdm_today, early_kwargs; background_settings..., dark_energy...)
                    thetastar_drawn = pop!(cosmo_dict, "thetastar")
                    cosmo_dict["H0"] = H0
                    h = H0 / 100
                end
                omch2 = early_module.omega_cdm_today(cosmo_dict["omch2_early"], ombh2, h, beta; xtol=1e-12, early_kwargs...)
            else
                omch2 = cosmo_dict["omch2"]
            end

            # DESI CMB baseline precision, as camb/data_generation.jl (isitide, CAMB 1.6, calls lens_output_margin lens_margin)
            lmax = 10000
            # z = 0 (CAMB's default) is kept for sigma8; CAMB wants the redshifts decreasing
            redshifts = emulator_type == "joint" ? Dict(:redshifts => sort(unique(vcat(z_pk, 0.0)), rev=true)) : Dict()
            pars = camb.set_params(H0=h*100, ombh2=ombh2, omch2=omch2,
                                   As=np.exp(ln10As)*1e-10, ns=ns, pivot_scalar=0.05, tau=tau,
                                   NonLinear=camb.model.NonLinear_both, halofit_version="mead2020",
                                   kmax=10, k_per_logint=130, lens_potential_accuracy=8,
                                   AccuracyBoost=1, lSampleBoost=1, lAccuracyBoost=1.2, min_l_logl_sampling=6000,
                                   DoLateRadTruncation=false, lmax=lmax, lens_margin=2050; background_settings..., dark_energy..., redshifts...)
            results = camb.get_results(pars)


            # Computes and saves statistics
            if emulator_type in ["capse", "joint"]
                # Computes the temperature, polarization, lensing angular CMB power spectra quantities
                cmb = results.get_lensed_scalar_cls(CMB_unit="muK", raw_cl=true)
                lens = results.get_lens_potential_cls(lmax=lmax, raw_cl=true)
                ell_full = np.arange(lmax+1)
                mask = ell_full .>= 2
                dl = ell_full .* (ell_full .+ 1) ./ (2 * np.pi)
                pp_factor = (ell_full .* (ell_full .+ 1)) .^ 2 ./ (2 * np.pi)
                tt = (cmb[1:lmax+1, 1] .* dl)[mask]
                te = (cmb[1:lmax+1, 4] .* dl)[mask]
                ee = (cmb[1:lmax+1, 2] .* dl)[mask]
                pp = (lens[1:lmax+1, 1] .* pp_factor)[mask]
                if any(isnan, tt) || any(isnan, te) || any(isnan, ee) || any(isnan, pp)
                    error("nan values in the spectra")
                end
                if emulator_type == "joint"
                    # Linear P_cb on z_pk x k_pk (h/Mpc, (Mpc/h)^3); background rows E, D_M (Mpc/h), Omega_cdm, Omega_de, f_Q on z_bg
                    pk_interp = results.get_matter_power_interpolator(nonlinear=false, var1="delta_nonu", var2="delta_nonu",
                                                                      hubble_units=true, k_hunit=true)
                    pk_cb = pk_interp.P(z_pk, k_pk, grid=true)
                    background = permutedims(hcat(results.hubble_parameter(z_bg) ./ (100 * h),
                                                  results.angular_diameter_distance(z_bg) .* (1 .+ z_bg) .* h,
                                                  results.get_Omega("cdm", z=z_bg), results.get_Omega("de", z=z_bg),
                                                  results.get_fQ_growth_rate_from_ODE(z_bg)))
                    if any(isnan, pk_cb) || any(isnan, background)
                        error("nan values in P_cb or the background")
                    end
                end
                derived = results.get_derived_params()
                derived_dict = Dict{String, Any}("sigma8" => results.get_sigma8_0(), "thetastar" => derived["thetastar"], "rdrag" => derived["rdrag"])
                thaw && (derived_dict["wb"] = 0.5)
                if haskey(cosmo_dict, "omch2_early")
                    z_e = early_cdm["z_e"]
                    omch2_early_isitide = results.get_Omega("cdm", z=z_e) * (results.hubble_parameter(z_e) / 100)^2 / (1 + z_e)^3
                    merge!(derived_dict, Dict("omch2" => omch2, "omch2_early_isitide" => omch2_early_isitide, "early_cdm" => early_cdm))
                end
                theta_band === nothing || merge!(derived_dict, Dict("thetastar_drawn" => thetastar_drawn, "theta_band" => theta_band))
                mkdir(sample_path)
                npzwrite(sample_path * "/TT.npy", tt)
                npzwrite(sample_path * "/TE.npy", te)
                npzwrite(sample_path * "/EE.npy", ee)
                npzwrite(sample_path * "/PP.npy", pp)
                if emulator_type == "joint"
                    npzwrite(sample_path * "/pk_cb.npy", pk_cb)
                    npzwrite(sample_path * "/background.npy", background)
                end
                open(sample_path * "/capse_dict.json", "w") do io
                    JSON3.write(io, cosmo_dict)
                end
                open(sample_path * "/derived.json", "w") do io
                    JSON3.write(io, derived_dict)
                end
            end
        catch e
            println("Something went wrong during calculation!")
            println(cosmo_dict)
            open(failed_dir * "/" * rand_str * ".json", "w") do io
                JSON3.write(io, Dict("params" => cosmo_dict, "error" => sprint(showerror, e)))
            end
        finally
            pars = nothing
            results = nothing
            cmb = nothing
            lens = nothing
            GC.gc()
            pyimport("gc").collect()
        end
    end
end


# Runs code. The grids go next to the samples, as the training reads every entry of root_dir as a sample.
if emulator_type == "joint"
    # compute_dataset refuses an existing root_dir: check first, so that a rerun does not rewrite the grids of old samples
    ispath(root_dir) && error("$(root_dir) exists: its samples were made with the grids in $(root_dir)_grids")
    mkpath(root_dir * "_grids")
    npzwrite(root_dir * "_grids/z_pk.npy", z_pk)
    npzwrite(root_dir * "_grids/k_pk.npy", k_pk)
    npzwrite(root_dir * "_grids/z_bg.npy", z_bg)
end
EmulatorsTrainer.compute_dataset(samples, parameters, root_dir, camb_script, distributed ? :distributed : :serial)
