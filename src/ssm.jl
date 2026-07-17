abstract type AbstractSSM end


"""
    AbstractInvariantLinearGaussianSSM

Represents a linear Gaussian state space model with time-invariant
matrices.
"""
abstract type AbstractInvariantLinearGaussianSSM <: AbstractSSM end

"""
    AbstractLinearGaussianSSM
"""
abstract type AbstractLinearGaussianSSM <: AbstractSSM end


"""
    SSM

FIXME.
"""
mutable struct SSM <: AbstractLinearGaussianSSM
    modeltype::String
    id::String
    parnames::Vector{String}
    Z::Vector{Matrix{Float64}}
    T::Vector{Matrix{Float64}}
    R::Vector{Matrix{Float64}}
    H::Vector{Matrix{Float64}}
    Q::Vector{Matrix{Float64}}
    a0::Vector{Float64}
    P0::Matrix{Float64}
end


"""
    InvariantSSM

FIXME.
"""
mutable struct InvariantSSM <: AbstractInvariantLinearGaussianSSM
    modeltype::String
    id::String
    parnames::Vector{String}
    Z::Matrix{Float64}
    T::Matrix{Float64}
    R::Matrix{Float64}
    H::Matrix{Float64}
    Q::Matrix{Float64}
    a0::Vector{Float64}
    P0::Matrix{Float64}
end


"""
    simulate(model::AbstractInvariantLinearGaussianSSM;
             iter::Int,
             dist0)

Fimulate an `AbstractInvariantLinearGaussianSSM` for `iter` time steps
from an initial state sampled from distribution `dist0`.

Returns the simulated series of states, along with simulated series
of observations.
"""
function simulate(model::AbstractInvariantLinearGaussianSSM;
        iter::Int,
        dist0)
    states = []
    obs = []

    distH = Distributions.MvNormal(model.H)
    distQ = Distributions.MvNormal(model.Q)

    push!(states, rand(dist0))

    for t in 1:iter
        newstate = model.T * states[end] + model.R * rand(distQ)
        push!(states, newstate)
        push!(obs, model.Z * newstate + rand(distH))
    end

    (states = states, observations = obs)
end



