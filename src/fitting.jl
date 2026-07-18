"""
    AbstractModelFit

Abstract type for a model fit object.
"""
abstract type AbstractModelFit end


"""
    ModelParameters

A struct to hold model parameters.

## Fields

- `parameters`: an `OrderedDict` (see [DataStructures.jl](https://juliacollections.github.io/DataStructures.jl/stable/)) of model parameters
- `transformations`: an `OrderedDict` of transformations (functions) to be applied to model parameters whose values are `NaN`
- `meta`: an `OrderedDict` of meta-values (e.g. hyperparameters)
"""
mutable struct ModelParameters
    parameters::DataStructures.OrderedDict
    transformations::DataStructures.OrderedDict
    meta::DataStructures.OrderedDict
end


"""
    n_free_parameters(def::ModelParameters)

Count the number of free parameters in model definition `def`,
i.e. the number of entries in `def.parameters` which are `NaN`.
"""
function n_free_parameters(def::ModelParameters)
    sum([isnan(v) ? 1 : 0 for v in values(def.parameters)])
end


"""
    prepare_model(def::ModelParameters, u::Vector{Float64}, fun::Function)

Prepare a model from a [`ModelParameters`](@ref) object, replacing the `NaN`s
of free parameters with values in the optimization vector `u`, then
applying function `fun` to the parameters to return a model that
[`fit_kalman`](@ref) can use.
"""
function prepare_model(def::ModelParameters,
        u::Vector{Float64},
        fun::Function)
    pars = deepcopy(def.parameters)

    free_pars = []

    ctr = 0
    for (x,y) in pars
        if y isa Number
            if isnan(y)
                ctr += 1
                push!(free_pars, x)
                pars[x] = def.transformations[x](u[ctr])
            else
                pars[x] = def.transformations[x](y)
            end
        end
    end

    fun(pars, free_pars, def.meta)
end


"""
    KalmanFit

The result of fitting a state space model to data; the output
of [`fit_kalman`](@ref).

## Fields

- `modeltype`: type of model fitted
- `id`: unique identifier for fitted model
- `mod`: fitted model
- `kr`: Kalman recursion of fitted model
- `pars`: model parameters (maximum likelihood estimates)
- `parnames`: names of model parameters
- `npar`: number of model parameters
- `retcode`: return code of model fitting (optimization)
- `ll`: log-likelihood
- `aic`: Akaike information criterion
- `aicc`: Akaike information criterion, small-sample corrected
- `bic`: Bayesian information criterion
"""
struct KalmanFit <: AbstractModelFit
    modeltype::String
    id::String
    mod::AbstractSSM
    kr::AbstractKalmanRecursion
    pars::Vector{Float64}
    parnames::Vector{String}
    npar::Int
    retcode
    ll::Float64
    aic::Float64
    aicc::Float64
    bic::Float64
end


# pretty-printing KalmanFit
#
function Base.show(io::IO, m::MIME"text/plain", x::KalmanFit)
    println("SSM (Kalman) fit")
    println("-------")
    println("")
    println("Model type:\t\t$(x.modeltype)")
    println("Model ID:\t\t$(x.id)")
    println("Converged:\t\t$(x.retcode)")
    println("Number of parameters:\t$(x.npar)")
    println("Log-likelihood:\t\t$(x.ll)")
    println("AIC:\t\t\t$(x.aic)")
    println("AICc:\t\t\t$(x.aicc)")
    println("BIC:\t\t\t$(x.bic)")
    println("")
    println("Maximum likelihood parameter estimates:")
    for i in 1:length(x.parnames)
        println("\t\t$(x.parnames[i]):\t$(x.pars[i])")
    end
end


# helper function used by fit_kalman
#
function run_model_return_likelihood(u, p)
    mod, kr = run_model_return_model(u, p)
    -loglikelihood(kr)
end


# helper function used by fit_kalman
#
function run_model_return_model(u, p)
    mod = p.fun(u)
    kr = kalman_recursion(mod, mod.a0, mod.P0)
    smooth!(kr, p.data)
    mod, kr
end


"""
    fit_kalman(fun,
               data::Vector{Vector{Float64}},
               npar::Int;
               n_conv = 1,
               max_tries = 10,
               verbose = true,
               very_verbose = false,
               u0 = nothing)

Fit a linear Gaussian state space model to data via maximum 
likelihood estimation, using the BFGS algorithm.

The optimization is begun from a randomly chosen initial vector unless
an initial vector is specified as the `u0` keyword argument.

## Positional arguments

- `fun`: a function that maps the parameter vector into a model instantiation
- `data`: a vector of vectors of floats; these are the observations in the time series. `NaN` values are allowed as representations of missing data points.
- `npar`: number of model parameters

## Keyword arguments

- `n_conv`: Optimization is repeated from random initial conditions until `n_conv` optimizations have reached convergence
- `max_tries`: Maximum number of optimizations to carry out before exiting, regardless of whether `n_conv` optimizations have converged
- `verbose`: if `true`, prints details to the console as the optimization proceeds
- `very_verbose`: if `true`, prints even more details to the console as the optimization proceeds
- `u0`: if not `nothing`, supplies the initial vector from which the optimization is started

## Value

A [`KalmanFit`](@ref) object.
"""
function fit_kalman(fun,
        data::Vector{Vector{Float64}},
        npar::Int;
        n_conv = 1,
        max_tries = 10,
        verbose = true,
        very_verbose = false,
        u0 = nothing)

    sol = nothing
    successes = 0
    tries = 0
    objective = 10000000000

    if verbose
        p = ProgressMeter.ProgressUnknown(desc = "Fitting state space model...", spinner = true)
    end

    while successes < n_conv && tries < max_tries
        tries += 1
        very_verbose && print("try $tries... ")

        try
            if isnothing(u0)
                uu0 = -1 .* rand(npar)
            else
                uu0 = u0
            end

            optf = OptimizationFunction(run_model_return_likelihood, ADTypes.AutoFiniteDiff())
            prob = OptimizationProblem(optf, uu0, (fun = fun, data = data))
            sol_here = solve(prob, OptimizationOptimJL.BFGS())

            success = SciMLBase.successful_retcode(sol_here)

            if verbose
                ProgressMeter.next!(p)
            end

            if success
                successes += 1
                very_verbose && println("success!")
                if sol_here.objective < objective
                    sol = sol_here
                    objective = sol_here.objective
                end
            else
                very_verbose && println("")
            end
        catch e
            very_verbose && println(e)
        end
    end

    if verbose
        ProgressMeter.finish!(p)
        println()
    end

    mod, kr = run_model_return_model(sol.u, (fun = fun, data = data))

    pars = sol.u

    N = length(get_smoothed_states(kr))

    KalmanFit(mod.modeltype, mod.id, mod, kr, pars, mod.parnames, npar, sol.retcode, loglikelihood(kr), aic(npar, loglikelihood(kr)), aicc(npar, loglikelihood(kr), N), bic(npar, loglikelihood(kr), N))
end
