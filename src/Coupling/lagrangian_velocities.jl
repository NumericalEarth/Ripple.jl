"""
    InfiniteDepth()

Water depth for which waves obey the deep-water dispersion relation ``σ² = g κ``.
"""
struct InfiniteDepth end

"""
    PrescribedVelocities(u, v; q_grid=nothing, Nz=nothing, surface_spacing=nothing, vertical_stretching=2)

Lagrangian-mean velocities `u`, `v` that Doppler-shift and refract the waves. `u` and `v` may be
Oceananigans `Field`s, whose grid then supplies the vertical grid for the [`QTransform`](@ref),
or three-dimensional arrays on the vertical grid `q_grid`. If the model grid is `Flat` in the vertical and `q_grid`
is not provided, a stretched vertical grid with `Nz` cells is built from the model `depth`.

The Doppler velocity is computed from `u`, `v` when the model is built. Call `update_coupling!(model)`
after changing `u` or `v`.
"""
struct PrescribedVelocities{U, V, G, P}
    u :: U
    v :: V
    q_grid :: G
    q_grid_parameters :: P
end

PrescribedVelocities(u, v; q_grid=nothing, Nz=nothing, surface_spacing=nothing, vertical_stretching=2) =
    PrescribedVelocities(u, v, q_grid, (; Nz, surface_spacing, vertical_stretching))

PrescribedVelocities(; u, v, kwargs...) = PrescribedVelocities(u, v; kwargs...)

"""
    PseudomomentumVelocities(; q_grid=nothing, Nz=nothing, surface_spacing=nothing, vertical_stretching=2)

Lagrangian-mean velocities equal to the pseudomomentum of the waves, so that the waves Doppler-shift
and refract themselves. The pseudomomentum is distributed over the vertical cells of `q_grid`, which defaults
to the model grid. If the model grid is `Flat` in the vertical and `q_grid` is not provided,
a stretched vertical grid with `Nz` cells is built from the model `depth`.
"""
struct PseudomomentumVelocities{G, P}
    q_grid :: G
    q_grid_parameters :: P
end

PseudomomentumVelocities(; q_grid=nothing, Nz=nothing, surface_spacing=nothing, vertical_stretching=2) =
    PseudomomentumVelocities(q_grid, (; Nz, surface_spacing, vertical_stretching))

materialize_velocities(::Nothing) = nothing
materialize_velocities(velocities::Union{PrescribedVelocities, PseudomomentumVelocities}) = velocities
materialize_velocities(velocities::NamedTuple) = PrescribedVelocities(; velocities...)

#####
##### Water depth
#####

const depth_location = (Center(), Center(), nothing)

materialize_depth(depth::InfiniteDepth, grid) = depth

function materialize_depth(depth::Number, grid)
    depth > 0 || throw(ArgumentError("depth must be positive"))
    return convert(eltype(grid), depth)
end

# Columns of zero depth are land
function materialize_depth(depth, grid)
    depth_field = Field(depth_location, grid)
    set!(depth_field, depth)
    minimum(depth_field) >= 0 || throw(ArgumentError("depth must be nonnegative"))
    maximum(depth_field) > 0 || throw(ArgumentError("depth must be positive somewhere"))
    return depth_field
end

# The depth of the water column below a grid with a resolved vertical coordinate,
# such as an `ImmersedBoundaryGrid` with a bottom
function materialize_depth(depth_grid::AbstractGrid, grid)
    size(depth_grid)[1:2] == size(grid)[1:2] ||
        throw(ArgumentError("the depth grid must match the model grid in the horizontal"))
    depth = column_depth(depth_grid)
    depth isa Number && return materialize_depth(depth, grid)
    Nx, Ny, _ = size(grid)
    return materialize_depth(reshape(Array(depth), Nx, Ny, 1), grid)
end

"""
    default_depth(grid, velocities)

Return the grid that determines the water depth when the model `depth` is not given: the model `grid`
if it resolves the vertical, the grid of the `velocities` otherwise, or `InfiniteDepth()` if neither has a
vertical coordinate. With a single depth, the dispersion relation, the refraction by bathymetry,
and the Q-transform are consistent.
"""
function default_depth(grid, velocities)
    topology(grid, 3) === Flat || return grid
    vertical_grid = velocities_vertical_grid(velocities)
    isnothing(vertical_grid) && return InfiniteDepth()
    return vertical_grid
end

velocities_vertical_grid(::Nothing) = nothing
velocities_vertical_grid(velocities::PseudomomentumVelocities) = velocities.q_grid

function velocities_vertical_grid(velocities::PrescribedVelocities)
    isnothing(velocities.q_grid) || return velocities.q_grid
    return velocity_grid(velocities.u)
end

# Depth as a number or an (Nx, Ny) array, for use in kernels
depth_values(depth::Number) = depth
depth_values(depth::AbstractField) = view(interior(depth), :, :, 1)

maximum_depth(depth::Number) = depth
maximum_depth(depth::AbstractField) = maximum(depth)

@kernel function _compute_column_depth!(depth, grid)
    i, j = @index(Global, NTuple)
    @inbounds depth[i, j] = max(column_depthᶜᶜᵃ(i, j, 1, grid), zero(eltype(depth)))
end

# The depth of the water column on `grid`: a number if uniform, and an (Nx, Ny) array otherwise.
function column_depth(grid)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    depth = zeros(arch, eltype(grid), Nx, Ny)
    launch!(arch, grid, (Nx, Ny), _compute_column_depth!, depth, grid)
    minimum_depth, maximum_depth = extrema(depth)
    return minimum_depth == maximum_depth ? minimum_depth : depth
end

# The Q-transform of land columns, whose depth is zero, uses the smallest depth of the water columns.
# Land has no waves, so this only keeps the Doppler velocity finite next to the coast.
q_projection_depth(depth::Number) = depth

function q_projection_depth(depth::AbstractField)
    values = depth_values(depth)
    minimum(values) > 0 && return values
    shallowest = minimum(d -> ifelse(d > 0, d, oftype(d, Inf)), values)
    return max.(values, shallowest)
end

#####
##### Vertical grids for the Q-transform
#####

function horizontal_faces(grid, dim)
    cpu_grid = on_architecture(CPU(), grid)
    N = size(grid, dim)
    return dim == 1 ? [xnode(i, 1, 1, cpu_grid, Face(), Center(), Center()) for i in 1:N+1] :
                      [ynode(1, j, 1, cpu_grid, Center(), Face(), Center()) for j in 1:N+1]
end

"""
    stretched_q_grid(grid, spectral_grid, depth; Nz=nothing, surface_spacing=nothing, vertical_stretching=2)

Return a grid with the horizontal cells of `grid` and `Nz` vertical cells with faces at
``z_k = -H (1 - k / N_z)^s``, where ``H`` is the maximum `depth` and ``s`` is `vertical_stretching`.
By default, `Nz` is chosen so that the surface cell resolves ``Q`` for the largest wavenumber of
`spectral_grid`, with `surface_spacing = 1 / (20 κ_max)`.
"""
function stretched_q_grid(grid, spectral_grid, depth; Nz=nothing, surface_spacing=nothing, vertical_stretching=2)
    spectral_grid isa PolarWaveVectorGrid ||
        throw(ArgumentError("building a vertical grid for the Q-transform requires a PolarWaveVectorGrid"))
    depth isa InfiniteDepth &&
        throw(ArgumentError("a vertically-Flat grid requires either a finite model `depth` or a `q_grid` for the velocities"))
    vertical_stretching > 1 || throw(ArgumentError("`vertical_stretching` must be greater than 1"))

    FT = eltype(grid)
    H = convert(FT, maximum_depth(depth))
    κ_max = maximum(spectral_grid.κ)
    Δz = isnothing(surface_spacing) ? 1 / (20 * κ_max) : surface_spacing
    Nz = isnothing(Nz) ? max(16, ceil(Int, (H / Δz)^(1 / vertical_stretching))) : Nz
    z = [-H * (1 - convert(FT, k) / Nz)^vertical_stretching for k in 0:Nz]

    Nx, Ny, _ = size(grid)
    TX, TY, _ = topology(grid)

    # Flat horizontal dimensions have no size and no coordinate
    x = TX === Flat ? (;) : (; x = horizontal_faces(grid, 1))
    y = TY === Flat ? (;) : (; y = horizontal_faces(grid, 2))
    horizontal_size = (TX === Flat ? () : (Nx,))..., (TY === Flat ? () : (Ny,))...

    return RectilinearGrid(architecture(grid), FT;
                           size = (horizontal_size..., Nz),
                           x..., y..., z,
                           topology = (TX, TY, Bounded))
end

velocity_grid(u::AbstractField) = u.grid
velocity_grid(u) = nothing

velocity_vertical_size(u::AbstractArray) = size(u, 3)
velocity_vertical_size(u) = nothing

default_q_grid(grid, spectral_grid, depth, parameters) =
    topology(grid, 3) === Flat ? stretched_q_grid(grid, spectral_grid, depth; parameters...) : grid

function q_grid(velocities::PrescribedVelocities, grid, spectral_grid, depth)
    isnothing(velocities.q_grid) || return velocities.q_grid
    isnothing(velocity_grid(velocities.u)) || return velocity_grid(velocities.u)
    parameters = velocities.q_grid_parameters
    Nz = isnothing(parameters.Nz) ? velocity_vertical_size(velocities.u) : parameters.Nz
    return default_q_grid(grid, spectral_grid, depth, merge(parameters, (; Nz)))
end

function q_grid(velocities::PseudomomentumVelocities, grid, spectral_grid, depth)
    isnothing(velocities.q_grid) || return velocities.q_grid
    return default_q_grid(grid, spectral_grid, depth, velocities.q_grid_parameters)
end
