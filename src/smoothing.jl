"""
    nadaraya_watson(x::Vector{Float64},
                    y::Vector{Float64},
                    x0::Vector{Float64},
                    K::Function)

FIXME.
"""
function nadaraya_watson(x::Vector{Float64}, y::Vector{Float64}, x0::Vector{Float64}, K::Function)
    [sum([K(x0[locus], x[i]) * y[i] for i in 1:length(x)]) / sum([K(x0[locus], x[i]) for i in 1:length(x)]) for locus in 1:length(x0)]
end


"""
    kernel_gaussian(x0::Float64, x::Float64; λ = 1.0)

FIXME.
"""
function kernel_gaussian(x0::Float64, x::Float64; λ = 1.0)
    exp(-(x0 - x)^2 / (2 * λ^2))
end
