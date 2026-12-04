"""
    ProductField{G, S, D, B, T} <: AbstractArray{T, 4}

A field on the product of the horizontal cells of a physical `grid` and the cells of
a `spectral_grid`. `ProductField`s are indexed logically with `field[i, j, m, n]`, where
`(i, j)` are horizontal indices (including halo cells) and `(m, n)` are spectral indices.

The values are stored in the five-dimensional `OffsetArray` `data`, with layout
`data[i, j, 1, m, n]`, which includes halo cells in `x` and `y`. Each spectral bin
is thus a horizontal slab that can be wrapped in an Oceananigans `Field`
with [`physical_field`](@ref).
"""
struct ProductField{G, S, D, B, T} <: AbstractArray{T, 4}
    grid :: G
    spectral_grid :: S
    data :: D
    boundary_conditions :: B

    ProductField(grid::G, spectral_grid::S, data::D, boundary_conditions::B) where {G, S, D, B} =
        new{G, S, D, B, eltype(data)}(grid, spectral_grid, data, boundary_conditions)
end

const surface_location = (Center(), Center(), Center())
surface_indices(grid) = (:, :, size(grid, 3))

"""
    ProductField(grid, spectral_grid, [FT=eltype(grid)])

Return a `ProductField` of zeros on the horizontal cell centers of `grid`
and the cells of `spectral_grid`.

```jldoctest
using Oceananigans, Ripple

grid = RectilinearGrid(size=(8, 8), extent=(1, 1), topology=(Periodic, Periodic, Flat))
spectral_grid = PolarWaveVectorGrid(κ=[0.1, 0.2], φ=[0, π/2, π, 3π/2])
N = ProductField(grid, spectral_grid)

# output
8×8×2×4 ProductField{Float64} on CPU
├── grid: 8×8×1 RectilinearGrid{Float64, Periodic, Periodic, Flat} on CPU with 3×3×0 halo
├── spectral_grid: 2×4 PolarWaveVectorGrid{Float64, Bounded, Periodic} on CPU
└── max=0.0, min=0.0
```
"""
function ProductField(grid::AbstractGrid, spectral_grid::AbstractSpectralGrid, FT::DataType=eltype(grid))
    template = Field(surface_location, grid, FT; indices=surface_indices(grid))
    Nξ, Nη = coordinate_size(spectral_grid)
    data = horizontal_array(grid, FT, 1, Nξ, Nη)
    return ProductField(grid, spectral_grid, data, template.boundary_conditions)
end

"""
    WaveActionField(grid, spectral_grid, [FT=eltype(grid)])

Return a [`ProductField`](@ref) that represents the wave action density ``N(x, y, \\boldsymbol{k})``.
"""
const WaveActionField = ProductField

Adapt.adapt_structure(to, f::ProductField) =
    ProductField(adapt(to, f.grid), adapt(to, f.spectral_grid), adapt(to, f.data), nothing)

Architectures.architecture(f::ProductField) = architecture(f.grid)
Fields.location(::ProductField) = (Center, Center, Nothing)
Base.parent(f::ProductField) = parent(f.data)

function Base.size(f::ProductField)
    Nx, Ny, _ = size(f.grid)
    Nξ, Nη = coordinate_size(f.spectral_grid)
    return (Nx, Ny, Nξ, Nη)
end

Base.IndexStyle(::Type{<:ProductField}) = IndexCartesian()

@inline Base.getindex(f::ProductField, i::Int, j::Int, m::Int, n::Int) = @inbounds f.data[i, j, 1, m, n]
@inline Base.setindex!(f::ProductField, value, i::Int, j::Int, m::Int, n::Int) = @inbounds f.data[i, j, 1, m, n] = value

Base.similar(f::ProductField, ::Type{T}=eltype(f)) where T = ProductField(f.grid, f.spectral_grid, T)
Base.similar(f::ProductField, ::Type{T}, ::Dims{4}) where T = similar(f, T)

function Base.copyto!(destination::ProductField, source::ProductField)
    copyto!(parent(destination), parent(source))
    return destination
end

Base.copy(f::ProductField) = copyto!(similar(f), f)

"""
    interior(f::ProductField)

Return a view of the `(Nx, Ny, Nξ, Nη)` interior of the `ProductField` `f`, which excludes halo cells.
"""
function Fields.interior(f::ProductField)
    Nx, Ny, _, _ = size(f)
    Hx = -f.data.offsets[1]
    Hy = -f.data.offsets[2]
    return view(parent(f), Hx+1:Hx+Nx, Hy+1:Hy+Ny, 1, :, :)
end

"""
    physical_field(f::ProductField, m, n)

Return an Oceananigans `Field` that wraps the horizontal slab of `f` in the spectral cell `(m, n)`.
The `Field` shares memory with `f`, and can be passed to Oceananigans output writers.
"""
function physical_field(f::ProductField, m, n)
    grid = f.grid
    Nz = size(grid, 3)
    x_offset, y_offset = f.data.offsets
    slab = view(parent(f), :, :, :, m, n)
    data = OffsetArray(slab, x_offset, y_offset, Nz - 1)
    return Field(surface_location, grid; data, indices=surface_indices(grid),
                 boundary_conditions=f.boundary_conditions)
end

"""
    fill_halo_regions!(f::ProductField)

Fill the horizontal halos of `f` periodically, or with zero gradient across the boundaries of bounded directions.
"""
# Output writers save the wave action, including halos, as a five-dimensional array
OutputWriters.fetch_output(f::ProductField, model) = parent(f)

function BoundaryConditions.fill_halo_regions!(f::ProductField, args...; kwargs...)
    fill_horizontal_halos!(f.data, f.grid)
    return nothing
end

#####
##### set!
#####

function Fields.set!(f::ProductField, value::Number)
    fill!(interior(f), value)
    return f
end

function Fields.set!(f::ProductField, values::AbstractArray)
    size(values) == size(f) ||
        throw(ArgumentError("array size $(size(values)) does not match field size $(size(f))"))
    copyto!(interior(f), on_architecture(architecture(f), values))
    return f
end

"""
    set!(f::ProductField, func::Function)

Set the `ProductField` `f` to `func(x, y, kx, ky)`, evaluated at the horizontal cell centers
`(x, y)` and the central wavevector `(kx, ky)` of each spectral cell.
"""
function Fields.set!(f::ProductField, func)
    _, _, Nξ, Nη = size(f)
    spectral_grid = on_architecture(CPU(), f.spectral_grid)

    for n in 1:Nη, m in 1:Nξ
        kx, ky = k_components(spectral_grid, m, n)
        set!(physical_field(f, m, n), horizontal_function(func, kx, ky, f.grid))
    end

    return f
end

# `set!` calls functions with the coordinates of the non-Flat dimensions of `grid`
horizontal_function(func, kx, ky, grid) = horizontal_function(func, kx, ky, map(instantiate_topology, topology(grid))...)
horizontal_function(func, kx, ky, tx, ty, tz) = (x, y, z) -> func(x, y, kx, ky)
horizontal_function(func, kx, ky, tx, ty, ::Flat) = (x, y) -> func(x, y, kx, ky)
horizontal_function(func, kx, ky, ::Flat, ty, tz) = (y, z) -> func(zero(y), y, kx, ky)
horizontal_function(func, kx, ky, tx, ::Flat, tz) = (x, z) -> func(x, zero(x), kx, ky)
horizontal_function(func, kx, ky, ::Flat, ::Flat, tz) = z -> func(zero(z), zero(z), kx, ky)
horizontal_function(func, kx, ky, ::Flat, ty, ::Flat) = y -> func(zero(y), y, kx, ky)
horizontal_function(func, kx, ky, tx, ::Flat, ::Flat) = x -> func(x, zero(x), kx, ky)
horizontal_function(func, kx, ky, ::Flat, ::Flat, ::Flat) = () -> func(0, 0, kx, ky)

instantiate_topology(T) = T()

#####
##### Show
#####

Base.summary(f::ProductField) = string(join(size(f), "×"), " ProductField{", eltype(f), "} on ", summary(architecture(f)))

function Base.show(io::IO, f::ProductField)
    print(io, summary(f), '\n',
          "├── grid: ", summary(f.grid), '\n',
          "├── spectral_grid: ", summary(f.spectral_grid), '\n',
          "└── max=", maximum(interior(f)), ", min=", minimum(interior(f)))
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", f::ProductField) = show(io, f)
