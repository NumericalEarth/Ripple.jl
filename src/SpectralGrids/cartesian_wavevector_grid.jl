struct CartesianWaveVectorGrid{FT, A, V, M} <: AbstractSpectralGrid{FT, A}
    architecture :: A
    kx :: V
    ky :: V
    kx_faces :: V
    ky_faces :: V
    weights :: M
end

"""
    CartesianWaveVectorGrid([arch=CPU(), FT=Float64]; kx, ky, kx_faces=nothing, ky_faces=nothing)

Return a spectral grid whose cells are rectangles in the wavevector plane ``(k_x, k_y)``,
with cell centers `kx`, `ky`. Cell faces default to the midpoints between centers.

```jldoctest
using Ripple

grid = CartesianWaveVectorGrid(kx=-0.2:0.1:0.2, ky=-0.2:0.1:0.2)

# output
5×5 CartesianWaveVectorGrid{Float64, Bounded, Bounded} on CPU
├── Bounded  kx ∈ [-0.25, 0.25] regularly spaced with Δkx=0.1
└── Bounded  ky ∈ [-0.25, 0.25] regularly spaced with Δky=0.1
```
"""
function CartesianWaveVectorGrid(arch::AbstractArchitecture = CPU(),
                                 FT::DataType = Oceananigans.defaults.FloatType;
                                 kx, ky,
                                 kx_faces = nothing,
                                 ky_faces = nothing)

    kxᶜ = collect(FT, kx)
    kyᶜ = collect(FT, ky)
    kxᶠ = isnothing(kx_faces) ? centers_to_faces(kxᶜ) : collect(FT, kx_faces)
    kyᶠ = isnothing(ky_faces) ? centers_to_faces(kyᶜ) : collect(FT, ky_faces)
    validate_coordinate("kx", kxᶜ, kxᶠ)
    validate_coordinate("ky", kyᶜ, kyᶠ)

    Δkx = diff(kxᶠ)
    Δky = diff(kyᶠ)
    weights = [Δkx[m] * Δky[n] for m in eachindex(kxᶜ), n in eachindex(kyᶜ)]

    return CartesianWaveVectorGrid{FT, typeof(arch), typeof(on_architecture(arch, kxᶜ)),
                                   typeof(on_architecture(arch, weights))}(arch,
                                   on_architecture(arch, kxᶜ),
                                   on_architecture(arch, kyᶜ),
                                   on_architecture(arch, kxᶠ),
                                   on_architecture(arch, kyᶠ),
                                   on_architecture(arch, weights))
end

CartesianWaveVectorGrid(FT::DataType; kwargs...) = CartesianWaveVectorGrid(CPU(), FT; kwargs...)

function Adapt.adapt_structure(to, grid::CartesianWaveVectorGrid{FT}) where FT
    kx = adapt(to, grid.kx)
    weights = adapt(to, grid.weights)
    return CartesianWaveVectorGrid{FT, Nothing, typeof(kx), typeof(weights)}(nothing, kx,
                                                                             adapt(to, grid.ky),
                                                                             adapt(to, grid.kx_faces),
                                                                             adapt(to, grid.ky_faces),
                                                                             weights)
end

function Architectures.on_architecture(arch::AbstractArchitecture, grid::CartesianWaveVectorGrid{FT}) where FT
    kx = on_architecture(arch, grid.kx)
    weights = on_architecture(arch, grid.weights)
    return CartesianWaveVectorGrid{FT, typeof(arch), typeof(kx), typeof(weights)}(arch, kx,
                                                                                  on_architecture(arch, grid.ky),
                                                                                  on_architecture(arch, grid.kx_faces),
                                                                                  on_architecture(arch, grid.ky_faces),
                                                                                  weights)
end

spectral_topology(::CartesianWaveVectorGrid) = (Bounded(), Bounded())

coordinate_centers(grid::CartesianWaveVectorGrid, dim) = dim == 1 ? grid.kx : grid.ky
coordinate_faces(grid::CartesianWaveVectorGrid, dim) = dim == 1 ? grid.kx_faces : grid.ky_faces

@inline k_components(grid::CartesianWaveVectorGrid, m, n) = @inbounds (grid.kx[m], grid.ky[n])
@inline radial_wavenumber(grid::CartesianWaveVectorGrid, m, n) = @inbounds hypot(grid.kx[m], grid.ky[n])

@inline function spectral_first_moment_measures(grid::CartesianWaveVectorGrid, m, n)
    @inbounds begin
        x₁, x₂ = grid.kx_faces[m], grid.kx_faces[m+1]
        y₁, y₂ = grid.ky_faces[n], grid.ky_faces[n+1]
    end
    return (x₂^2 - x₁^2) * (y₂ - y₁) / 2,
           (x₂ - x₁) * (y₂^2 - y₁^2) / 2
end

@inline function spectral_second_moment_measures(grid::CartesianWaveVectorGrid, m, n)
    @inbounds begin
        x₁, x₂ = grid.kx_faces[m], grid.kx_faces[m+1]
        y₁, y₂ = grid.ky_faces[n], grid.ky_faces[n+1]
    end
    return (x₂^3 - x₁^3) * (y₂ - y₁) / 3,
           (x₂^2 - x₁^2) * (y₂^2 - y₁^2) / 4,
           (x₂ - x₁) * (y₂^3 - y₁^3) / 3
end

function Base.show(io::IO, grid::CartesianWaveVectorGrid)
    topology = spectral_topology(grid)
    println(io, summary(grid))
    print_coordinate_tree(io, (coordinate_summary(topology[1], grid.kx_faces, "kx"),
                               coordinate_summary(topology[2], grid.ky_faces, "ky")))
    return nothing
end
