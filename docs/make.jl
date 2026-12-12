using Documenter, DocumenterInterLinks, TinOpener
using DataStructures
using Integrals

links = InterLinks(
                   "Integrals" => ("https://docs.sciml.ai/Integrals/stable/",
                                   "https://docs.sciml.ai/Integrals/stable/objects.inv"),
                   "DataStructures" => ("https://juliacollections.github.io/DataStructures.jl/stable/",
                                        "https://juliacollections.github.io/DataStructures.jl/stable/objects.inv")
                  )


makedocs(sitename = "TinOpener.jl",
         pages = [
                  "Home" => "index.md",
                  #"Examples" => "examples.md",
                  "Reference" => [
                                  "Binning" => "binning.md",
                                  "Convolutions" => "convolutions.md",
                                  "Distributions" => "distributions.md",
                                  "Entropies" => "entropy.md",
                                  "Kalman filtering" => "kalman.md",
                                  "Parallel processing" => "parallel.md",
                                  "Smoothing" => "smoothing.md",
                                  "State space models" => "ssm.md",
                                  "Utilities" => "utils.md",
                                  "Index" => "ref.md"
                                 ]
                 ],
         plugins = [links],
         remotes = nothing)

deploydocs(
    repo = "github.com/www-sardeen/TinOpener.jl.git",
)
