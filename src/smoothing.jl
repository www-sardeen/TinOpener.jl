"""
    nadaraya_watson(x::Vector{Float64},
                    y::Vector{Float64},
                    x0::Vector{Float64},
                    K::Function)

The Nadaraya--Watson kernel-weighted smoothing estimate
```math
\\hat{y}(x_0) = \\frac{\\sum_{i=1}^N K(x_0, x_i) y(x_i)}{\\sum_{i=1}^N K(x_0, x_i)}
```
See Hastie, Tibshirani & Friedman (2009, 192--193).


## Reference

Hastie, T., Tibshirani, R. & Friedman, J. (2009) The elements of statistical learning: data mining, inference, and prediction (2nd edition). Springer.
"""
function nadaraya_watson(x::Vector{Float64}, y::Vector{Float64}, x0::Vector{Float64}, K::Function)
    [sum([K(x0[locus], x[i]) * y[i] for i in 1:length(x)]) / sum([K(x0[locus], x[i]) for i in 1:length(x)]) for locus in 1:length(x0)]
end


"""
    kernel_gaussian(x0::Float64, x::Float64; λ = 1.0)

The Gaussian smoothing kernel
```math
K(x_0, x) = \\exp\\left( -\\frac{(x_0 - x)^2}{2\\lambda^2} \\right)
```
"""
function kernel_gaussian(x0::Float64, x::Float64; λ = 1.0)
    exp(-(x0 - x)^2 / (2 * λ^2))
end
