using Documenter
using DocumenterCitations
using Literate
using CairoMakie
using Oceananigans
using Ripple

CairoMakie.activate!(type = "png")

#####
##### Generate examples
#####

const examples_directory = joinpath(@__DIR__, "..", "examples")
const output_directory = joinpath(@__DIR__, "src", "literated")

examples = [
    "Dispersion of a wave packet" => "wave_packet_dispersion",
    "Refraction by a sheared current" => "refraction_by_shear",
    "Swell crossing an ocean eddy" => "vortex_refraction",
    "Swell refracting over a submerged shoal" => "shoal_refraction",
    "Growth of waves under a steady wind" => "duration_limited_growth",
    "The garden sprinkler effect" => "garden_sprinkler",
    "Waves under a translating hurricane" => "translating_hurricane",
    "Inertial oscillations driven by growing waves" => "wind_driven_inertial_oscillation",
    "Two-way coupling of waves and an eddy" => "eddy_wave_interaction",
]

for (title, name) in examples
    filepath = joinpath(examples_directory, name * ".jl")
    Literate.markdown(filepath, output_directory; flavor = Literate.DocumenterFlavor(), execute = true)
end

example_pages = [title => joinpath("literated", name * ".md") for (title, name) in examples]

#####
##### Build and deploy docs
#####

bibliography = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"), style = :authoryear)

format = Documenter.HTML(canonical = "https://NumericalEarth.github.io/RippleDocumentation/dev/",
                         prettyurls = get(ENV, "CI", "false") == "true",
                         assets = ["assets/citations.css"],
                         size_threshold = nothing)

pages = [
    "Home" => "index.md",
    "Notation" => "notation.md",
    "Theory" => "theory.md",
    "Building models" => "model.md",
    "Examples" => vcat("Overview" => "examples.md", example_pages),
    "Library" => ["Grids and fields" => "library/grids_and_fields.md",
                  "Diagnostics" => "library/diagnostics.md",
                  "Initial conditions and winds" => "library/initial_conditions_and_winds.md",
                  "Wave-current coupling" => "library/coupling.md",
                  "Source terms" => "library/sources.md",
                  "Models" => "library/models.md"],
    "References" => "references.md",
]

makedocs(; sitename = "Ripple.jl",
           authors = "Ripple.jl contributors",
           modules = [Ripple],
           format,
           pages,
           plugins = [bibliography],
           doctest = true,
           checkdocs = :exports,
           warnonly = false)

deploydocs(repo = "github.com/NumericalEarth/Ripple.jl.git",
           deploy_repo = "github.com/NumericalEarth/RippleDocumentation.git",
           devbranch = "main",
           push_preview = true)
