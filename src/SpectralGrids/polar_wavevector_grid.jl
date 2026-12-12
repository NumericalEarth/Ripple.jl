struct PolarWaveVectorGrid{FT, A, V, M} <: AbstractSpectralGrid{FT, A}
    architecture :: A
    κ :: V
    φ :: V
    κ_faces :: V
    φ_faces :: V
    weights :: M
end

"""
    PolarWaveVectorGrid([arch=CPU(), FT=Float64]; κ, φ, κ_faces=nothing, φ_faces=nothing)

Return a spectral grid in polar wavevector coordinates, with wavenumber magnitudes `κ`
and directions `φ` at cell centers. The direction `φ` is periodic and, by default,
uniformly spaced over ``2π``. The `κ` faces default to the midpoints between centers.
Cell measures are the exact annular-sector areas ``∫∫ κ \\, dκ \\, dφ``.

```jldoctest
using Ripple

grid = PolarWaveVectorGrid(κ=0.1:0.1:0.4, φ=range(0, 2π, length=9)[1:8])

# output
4×8 PolarWaveVectorGrid{Float64, Bounded, Periodic} on CPU
├── Bounded  κ ∈ [0.05, 0.45] regularly spaced with Δκ=0.1
└── Periodic φ ∈ [-0.3927, 5.89) regularly spaced with Δφ=0.7854
```
"""
function PolarWaveVectorGrid(arch::AbstractArchitecture = CPU(),
                             FT::DataType = Oceananigans.defaults.FloatType;
                             κ, φ,
                             κ_faces = nothing,
                             φ_faces = nothing)

    κᶜ = collect(FT, κ)
    φᶜ = collect(FT, φ)
    κᶠ = isnothing(κ_faces) ? lower_bounded_centers_to_faces(κᶜ, zero(FT)) : collect(FT, κ_faces)
    φᶠ = isnothing(φ_faces) ? periodic_direction_faces(φᶜ) : collect(FT, φ_faces)
    validate_positive_coordinate("κ", κᶜ, κᶠ)
    validate_coordinate("φ", φᶜ, φᶠ)

    weights = annular_cell_measures(κᶠ, φᶠ)

    return PolarWaveVectorGrid{FT, typeof(arch), typeof(on_architecture(arch, κᶜ)),
                               typeof(on_architecture(arch, weights))}(arch,
                               on_architecture(arch, κᶜ),
                               on_architecture(arch, φᶜ),
                               on_architecture(arch, κᶠ),
                               on_architecture(arch, φᶠ),
                               on_architecture(arch, weights))
end

PolarWaveVectorGrid(FT::DataType; kwargs...) = PolarWaveVectorGrid(CPU(), FT; kwargs...)

function Adapt.adapt_structure(to, grid::PolarWaveVectorGrid{FT}) where FT
    κ = adapt(to, grid.κ)
    weights = adapt(to, grid.weights)
    return PolarWaveVectorGrid{FT, Nothing, typeof(κ), typeof(weights)}(nothing, κ,
                                                                        adapt(to, grid.φ),
                                                                        adapt(to, grid.κ_faces),
                                                                        adapt(to, grid.φ_faces),
                                                                        weights)
end

function Architectures.on_architecture(arch::AbstractArchitecture, grid::PolarWaveVectorGrid{FT}) where FT
    κ = on_architecture(arch, grid.κ)
    weights = on_architecture(arch, grid.weights)
    return PolarWaveVectorGrid{FT, typeof(arch), typeof(κ), typeof(weights)}(arch, κ,
                                                                             on_architecture(arch, grid.φ),
                                                                             on_architecture(arch, grid.κ_faces),
                                                                             on_architecture(arch, grid.φ_faces),
                                                                             weights)
end

spectral_topology(::PolarWaveVectorGrid) = (Bounded(), Periodic())

coordinate_centers(grid::PolarWaveVectorGrid, dim) = dim == 1 ? grid.κ : grid.φ
coordinate_faces(grid::PolarWaveVectorGrid, dim) = dim == 1 ? grid.κ_faces : grid.φ_faces

@inline radial_first_moment_measure(k₁, k₂) = (k₂^3 - k₁^3) / 3
@inline radial_second_moment_measure(k₁, k₂) = (k₂^4 - k₁^4) / 4

@inline angular_first_moment_measures(φ₁, φ₂) = (sin(φ₂) - sin(φ₁), cos(φ₁) - cos(φ₂))

@inline function angular_second_moment_measures(φ₁, φ₂)
    Δφ = φ₂ - φ₁
    Δsin2φ = sin(2φ₂) - sin(2φ₁)
    cos² = Δφ / 2 + Δsin2φ / 4
    sin² = Δφ / 2 - Δsin2φ / 4
    cossin = (sin(φ₂)^2 - sin(φ₁)^2) / 2
    return cos², cossin, sin²
end

@inline function polar_first_moment_measures(k₁, k₂, φ₁, φ₂)
    radial = radial_first_moment_measure(k₁, k₂)
    angular_x, angular_y = angular_first_moment_measures(φ₁, φ₂)
    return radial * angular_x, radial * angular_y
end

@inline function polar_second_moment_measures(k₁, k₂, φ₁, φ₂)
    radial = radial_second_moment_measure(k₁, k₂)
    angular_xx, angular_xy, angular_yy = angular_second_moment_measures(φ₁, φ₂)
    return radial * angular_xx, radial * angular_xy, radial * angular_yy
end

function Base.show(io::IO, grid::PolarWaveVectorGrid)
    topology = spectral_topology(grid)
    println(io, summary(grid))
    print_coordinate_tree(io, (coordinate_summary(topology[1], grid.κ_faces, "κ"),
                               coordinate_summary(topology[2], grid.φ_faces, "φ")))
    return nothing
end
