using Documenter, DocumenterInterLinks, TinOpener
using Integrals

links = InterLinks(
                   "Integrals" => ("https://docs.sciml.ai/Integrals/stable/",
                                   "https://docs.sciml.ai/Integrals/stable/objects.inv")
                  )


makedocs(sitename = "TinOpener.jl",
         pages = [
                  "Home" => "index.md",
                  "Reference" => [
                                  "Convolutions" => "convolutions.md",
                                  "Distributions" => "distributions.md",
                                  "Entropies" => "entropy.md",
                                  "General time series tools" => "ts.md",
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
