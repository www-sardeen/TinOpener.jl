"""
    AbstractSSM

Abstract state space model.
"""
abstract type AbstractSSM end


"""
    AbstractInvariantLinearGaussianSSM

Abstract linear Gaussian state space model with time-invariant
matrices.
"""
abstract type AbstractInvariantLinearGaussianSSM <: AbstractSSM end

"""
    AbstractLinearGaussianSSM

Abstract linear Gaussian state space model.
"""
abstract type AbstractLinearGaussianSSM <: AbstractSSM end


"""
    LinearGaussianSSM

A linear Gaussian state space model.

## Fields

- `modeltype`
- `id`
- `parnames`
- `Z`
- `T`
- `R`
- `H`
- `Q`
- `a0`
- `P0`

## Reference

Durbin, J. & Koopman, S. J. (2012) Time series analysis by state space 
methods. 2nd edition. Oxford: Oxford University Press.
"""
mutable struct LinearGaussianSSM <: AbstractLinearGaussianSSM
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
    InvariantLinearGaussianSSM

A linear Gaussian state space model with time-invariant matrices.

## Fields

- `modeltype`
- `id`
- `parnames`
- `Z`
- `T`
- `R`
- `H`
- `Q`
- `a0`
- `P0`

## Reference

Durbin, J. & Koopman, S. J. (2012) Time series analysis by state space 
methods. 2nd edition. Oxford: Oxford University Press.
"""
mutable struct InvariantLinearGaussianSSM <: AbstractInvariantLinearGaussianSSM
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

Simulate an [`AbstractInvariantLinearGaussianSSM`](@ref) for `iter` time steps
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



