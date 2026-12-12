const default_gravitational_acceleration = 9.81

"""
    with_float_type(FT, object)

Return `object` with its floating point parameters converted to `FT`. Source terms and winds
are rebuilt field by field, so that `Float32` models do not promote to `Float64` inside kernels.
"""
with_float_type(FT, x::AbstractFloat) = convert(FT, x)
with_float_type(FT, x::Tuple) = map(element -> with_float_type(FT, element), x)
with_float_type(FT, x) = x

"""
    uniform_spacing(grid, dim)

Return the spacing of `grid` in the horizontal dimension `dim`, which must be uniform.
"""
function uniform_spacing(grid, dim)
    Δ = dim == 1 ? grid.Δxᶜᵃᵃ : grid.Δyᵃᶜᵃ
    Δ isa Number || throw(ArgumentError("Ripple requires uniform grid spacing in x and y"))
    return Δ
end

function validate_positive(; parameters...)
    for (name, value) in parameters
        value > 0 || throw(ArgumentError("$name must be positive, but $name = $value"))
    end
    return nothing
end

function validate_nonnegative(; parameters...)
    for (name, value) in parameters
        value >= 0 || throw(ArgumentError("$name must be nonnegative, but $name = $value"))
    end
    return nothing
end

#####
##### Halo filling for arrays whose first two dimensions are x and y, with halos
#####

@inline x_slab(a, I) = view(a, I, ntuple(_ -> Colon(), ndims(a) - 1)...)
@inline y_slab(a, J) = view(a, :, J, ntuple(_ -> Colon(), ndims(a) - 2)...)

fill_x_halos!(a, N, H, ::Flat) = nothing
fill_y_halos!(a, N, H, ::Flat) = nothing

function fill_x_halos!(a, N, H, ::Periodic)
    x_slab(a, 1:H) .= x_slab(a, N+1:N+H)
    x_slab(a, N+H+1:N+2H) .= x_slab(a, H+1:2H)
    return nothing
end

function fill_y_halos!(a, N, H, ::Periodic)
    y_slab(a, 1:H) .= y_slab(a, N+1:N+H)
    y_slab(a, N+H+1:N+2H) .= y_slab(a, H+1:2H)
    return nothing
end

# Halos across boundaries mirror the interior, so that there is no gradient across the boundary
function fill_x_halos!(a, N, H, topology)
    for h in 1:H
        x_slab(a, H+1-h) .= x_slab(a, H+h)
        x_slab(a, N+H+h) .= x_slab(a, N+H+1-h)
    end
    return nothing
end

function fill_y_halos!(a, N, H, topology)
    for h in 1:H
        y_slab(a, H+1-h) .= y_slab(a, H+h)
        y_slab(a, N+H+h) .= y_slab(a, N+H+1-h)
    end
    return nothing
end

"""
    fill_horizontal_halos!(data::OffsetArray, grid)

Fill the halos of `data`, whose first two dimensions span `x` and `y` including halo cells,
according to the topology of `grid`: periodically, or with zero gradient across boundaries.
"""
function fill_horizontal_halos!(data::OffsetArray, grid)
    Nx, Ny, _ = size(grid)
    Hx = -data.offsets[1]
    Hy = -data.offsets[2]
    TX, TY, _ = topology(grid)
    fill_x_halos!(parent(data), Nx, Hx, TX())
    fill_y_halos!(parent(data), Ny, Hy, TY())
    return nothing
end

"""
    horizontal_array(grid, FT, trailing_size...)

Return an `OffsetArray` of zeros whose first two dimensions span the `x` and `y` cells of `grid` including halos.
"""
function horizontal_array(grid, FT, trailing_size...)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    data = zeros(architecture(grid), FT, Nx + 2Hx, Ny + 2Hy, trailing_size...)
    return OffsetArray(data, -Hx, -Hy, ntuple(_ -> 0, length(trailing_size))...)
end

horizontal_interior(data::OffsetArray, grid) =
    view(parent(data), (1:size(grid, 1)) .- data.offsets[1], (1:size(grid, 2)) .- data.offsets[2],
         ntuple(_ -> Colon(), ndims(data) - 2)...)
