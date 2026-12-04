#####
##### Intrinsic group velocity cᵍ = ∂σ/∂κ k̂ for the dispersion relation σ² = g κ tanh(κ d)
#####

"""
    deep_water_group_velocity(spectral_grid, m, n, g)

Return the components of the deep-water group velocity ``\\sqrt{g / κ} / 2 \\, \\hat{\\boldsymbol{k}}`` for the spectral
cell `(m, n)`. On polar grids, the group velocity is averaged exactly over the spectral cell.
"""
function deep_water_group_velocity(grid::PolarSpectralGrid, m, n, g)
    κ₁, κ₂ = grid.κ_faces[m], grid.κ_faces[m+1]
    φ₁, φ₂ = grid.φ_faces[n], grid.φ_faces[n+1]
    radial = (κ₂^(3 / 2) - κ₁^(3 / 2)) / (3 / 2)
    angular_x, angular_y = angular_first_moment_measures(φ₁, φ₂)
    scale = sqrt(g) / (2 * spectral_cell_measure(grid, m, n))
    return scale * radial * angular_x, scale * radial * angular_y
end

function deep_water_group_velocity(grid, m, n, g)
    kx, ky = k_components(grid, m, n)
    κ = hypot(kx, ky)
    iszero(κ) && return zero(κ), zero(κ)
    cᵍ = sqrt(g / κ) / 2
    return cᵍ * kx / κ, cᵍ * ky / κ
end

"""
    finite_depth_group_velocity(spectral_grid, m, n, depth, g)

Return the components of the group velocity in water of `depth` at the center of the spectral cell `(m, n)`.
"""
function finite_depth_group_velocity(grid, m, n, depth, g)
    kx, ky = k_components(grid, m, n)
    κ = hypot(kx, ky)
    # Waves do not propagate at zero wavenumber or on land, where the depth is zero
    (iszero(κ) || iszero(depth)) && return zero(κ), zero(κ)
    μ = κ * depth
    phase_speed = sqrt(g * tanh(μ) / κ)
    cᵍ = (1 + 2μ / sinh(2μ)) / 2 * phase_speed
    return cᵍ * kx / κ, cᵍ * ky / κ
end

"""
    group_velocity_tables(grid, spectral_grid, depth, g)

Return a `NamedTuple` with the components `x`, `y` of the intrinsic group velocity in arrays of size
`(Nξ, Nη)` for horizontally-uniform `depth`, and `(Nx, Ny, Nξ, Nη)` otherwise.
"""
function group_velocity_tables(grid, spectral_grid, ::InfiniteDepth, g)
    x, y = spectral_table((sg, m, n) -> deep_water_group_velocity(sg, m, n, g), spectral_grid, eltype(grid))
    return (; x, y)
end

function group_velocity_tables(grid, spectral_grid, depth::Number, g)
    x, y = spectral_table((sg, m, n) -> finite_depth_group_velocity(sg, m, n, depth, g), spectral_grid, eltype(grid))
    return (; x, y)
end

function group_velocity_tables(grid, spectral_grid, depth::AbstractField, g)
    cpu_spectral_grid = on_architecture(CPU(), spectral_grid)
    cpu_depth = Array(depth_values(depth))
    Nx, Ny = size(cpu_depth)
    Nξ, Nη = coordinate_size(spectral_grid)
    velocities = [finite_depth_group_velocity(cpu_spectral_grid, m, n, cpu_depth[i, j], g)
                  for i in 1:Nx, j in 1:Ny, m in 1:Nξ, n in 1:Nη]
    interior_x, interior_y = table_on_architecture(architecture(grid), eltype(grid), velocities)

    # Store with halos, so that the group velocity can be interpolated to cell faces
    x = horizontal_array(grid, eltype(grid), Nξ, Nη)
    y = horizontal_array(grid, eltype(grid), Nξ, Nη)
    horizontal_interior(x, grid) .= interior_x
    horizontal_interior(y, grid) .= interior_y
    fill_horizontal_halos!(x, grid)
    fill_horizontal_halos!(y, grid)

    return (; x, y)
end

@inline group_velocity_component(c::AbstractArray{<:Any, 2}, i, j, m, n) = @inbounds c[m, n]
@inline group_velocity_component(c::AbstractArray{<:Any, 4}, i, j, m, n) = @inbounds c[i, j, m, n]
