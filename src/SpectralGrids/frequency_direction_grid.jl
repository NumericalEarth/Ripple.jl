struct FrequencyDirectionGrid{FT, A, V, M} <: AbstractSpectralGrid{FT, A}
    architecture :: A
    frequency :: V
    φ :: V
    frequency_faces :: V
    φ_faces :: V
    κ :: V
    κ_faces :: V
    weights :: M
end

"""
    FrequencyDirectionGrid([arch=CPU(), FT=Float64];
                           frequency, φ,
                           frequency_faces = nothing,
                           φ_faces = nothing,
                           gravitational_acceleration = 9.81)

Return a spectral grid with cell-centered frequencies `frequency` (in Hz) and directions `φ`.
Frequencies are mapped to wavenumber magnitude with the deep-water dispersion relation
``κ = (2π f)² / g``, so that the grid is a `PolarWaveVectorGrid` with frequency labels.

```jldoctest
using Ripple

grid = FrequencyDirectionGrid(frequency=[0.05, 0.1, 0.15], φ=range(0, 2π, length=9)[1:8])

# output
3×8 FrequencyDirectionGrid{Float64, Bounded, Periodic} on CPU
├── Bounded  f ∈ [0.025, 0.175] regularly spaced with Δf=0.05
├── Periodic φ ∈ [-0.3927, 5.89) regularly spaced with Δφ=0.7854
└── κ ∈ [0.002515, 0.1232] derived from the deep-water dispersion relation
```
"""
function FrequencyDirectionGrid(arch::AbstractArchitecture = CPU(),
                                FT::DataType = Oceananigans.defaults.FloatType;
                                frequency, φ,
                                frequency_faces = nothing,
                                φ_faces = nothing,
                                gravitational_acceleration = 9.81)

    fᶜ = collect(FT, frequency)
    φᶜ = collect(FT, φ)
    fᶠ = isnothing(frequency_faces) ? lower_bounded_centers_to_faces(fᶜ, zero(FT)) : collect(FT, frequency_faces)
    φᶠ = isnothing(φ_faces) ? periodic_direction_faces(φᶜ) : collect(FT, φ_faces)
    validate_positive_coordinate("frequency", fᶜ, fᶠ)
    validate_coordinate("φ", φᶜ, φᶠ)

    g = convert(FT, gravitational_acceleration)
    wavenumber(f) = (2 * convert(FT, π) * f)^2 / g
    κᶜ = wavenumber.(fᶜ)
    κᶠ = wavenumber.(fᶠ)
    weights = annular_cell_measures(κᶠ, φᶠ)

    return FrequencyDirectionGrid{FT, typeof(arch), typeof(on_architecture(arch, fᶜ)),
                                  typeof(on_architecture(arch, weights))}(arch,
                                  on_architecture(arch, fᶜ),
                                  on_architecture(arch, φᶜ),
                                  on_architecture(arch, fᶠ),
                                  on_architecture(arch, φᶠ),
                                  on_architecture(arch, κᶜ),
                                  on_architecture(arch, κᶠ),
                                  on_architecture(arch, weights))
end

FrequencyDirectionGrid(FT::DataType; kwargs...) = FrequencyDirectionGrid(CPU(), FT; kwargs...)

function Adapt.adapt_structure(to, grid::FrequencyDirectionGrid{FT}) where FT
    frequency = adapt(to, grid.frequency)
    weights = adapt(to, grid.weights)
    return FrequencyDirectionGrid{FT, Nothing, typeof(frequency), typeof(weights)}(nothing, frequency,
                                                                                   adapt(to, grid.φ),
                                                                                   adapt(to, grid.frequency_faces),
                                                                                   adapt(to, grid.φ_faces),
                                                                                   adapt(to, grid.κ),
                                                                                   adapt(to, grid.κ_faces),
                                                                                   weights)
end

function Architectures.on_architecture(arch::AbstractArchitecture, grid::FrequencyDirectionGrid{FT}) where FT
    frequency = on_architecture(arch, grid.frequency)
    weights = on_architecture(arch, grid.weights)
    return FrequencyDirectionGrid{FT, typeof(arch), typeof(frequency), typeof(weights)}(arch, frequency,
                                                                                        on_architecture(arch, grid.φ),
                                                                                        on_architecture(arch, grid.frequency_faces),
                                                                                        on_architecture(arch, grid.φ_faces),
                                                                                        on_architecture(arch, grid.κ),
                                                                                        on_architecture(arch, grid.κ_faces),
                                                                                        weights)
end

spectral_topology(::FrequencyDirectionGrid) = (Bounded(), Periodic())

coordinate_centers(grid::FrequencyDirectionGrid, dim) = dim == 1 ? grid.frequency : grid.φ
coordinate_faces(grid::FrequencyDirectionGrid, dim) = dim == 1 ? grid.frequency_faces : grid.φ_faces

"""
    PolarSpectralGrid

Union of the spectral grids whose cells are annular sectors in ``(κ, φ)``.
"""
const PolarSpectralGrid = Union{PolarWaveVectorGrid, FrequencyDirectionGrid}

@inline function k_components(grid::PolarSpectralGrid, m, n)
    @inbounds κ = grid.κ[m]
    @inbounds φ = grid.φ[n]
    return (κ * cos(φ), κ * sin(φ))
end

@inline radial_wavenumber(grid::PolarSpectralGrid, m, n) = @inbounds grid.κ[m]

@inline spectral_first_moment_measures(grid::PolarSpectralGrid, m, n) =
    @inbounds polar_first_moment_measures(grid.κ_faces[m], grid.κ_faces[m+1],
                                          grid.φ_faces[n], grid.φ_faces[n+1])

@inline spectral_second_moment_measures(grid::PolarSpectralGrid, m, n) =
    @inbounds polar_second_moment_measures(grid.κ_faces[m], grid.κ_faces[m+1],
                                           grid.φ_faces[n], grid.φ_faces[n+1])

@inline spectral_direction(grid::PolarSpectralGrid, m, n) = @inbounds grid.φ[n]

@inline function spectral_direction(grid::AbstractSpectralGrid, m, n)
    kx, ky = k_components(grid, m, n)
    return atan(ky, kx)
end

@inline spectral_frequency(grid::FrequencyDirectionGrid, m, n) = @inbounds grid.frequency[m]

function Base.show(io::IO, grid::FrequencyDirectionGrid)
    topology = spectral_topology(grid)
    κ_line = string("κ ∈ ", coordinate_domain_string(topology[1], grid.κ_faces),
                    " derived from the deep-water dispersion relation")
    println(io, summary(grid))
    print_coordinate_tree(io, (coordinate_summary(topology[1], grid.frequency_faces, "f"),
                               coordinate_summary(topology[2], grid.φ_faces, "φ"),
                               κ_line))
    return nothing
end
