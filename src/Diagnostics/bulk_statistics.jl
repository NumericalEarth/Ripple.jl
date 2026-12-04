# Deep-water intrinsic frequency σ = √(gκ) integrated over a spectral cell.
# Polar grids use the exact annular integral; other grids use the cell-center value.
deep_water_frequency_measure(grid::PolarSpectralGrid, m, n, g) = sqrt(g) * spectral_radial_power_measure(grid, m, n, 1 // 2)
deep_water_frequency_measure(grid, m, n, g) = sqrt(g * radial_wavenumber(grid, m, n)) * spectral_cell_measure(grid, m, n)

# Deep-water group speed √(g/κ)/2 integrated over a spectral cell.
deep_water_group_speed_measure(grid::PolarSpectralGrid, m, n, g) = sqrt(g) / 2 * spectral_radial_power_measure(grid, m, n, -1 // 2)
deep_water_group_speed_measure(grid, m, n, g) = sqrt(g / radial_wavenumber(grid, m, n)) / 2 * spectral_cell_measure(grid, m, n)

deep_water_energy_measures(N, g) =
    spectral_table((grid, m, n) -> deep_water_frequency_measure(grid, m, n, g), N.spectral_grid, eltype(N))

"""
    surface_elevation_variance(N::ProductField; gravitational_acceleration=9.81, depth=nothing)

Return a `Field` for the variance of the surface elevation, ``⟨η²⟩ = ∫∫ σ N \\, d²k / g``.
With `depth = nothing`, ``σ = \\sqrt{g κ}`` is the deep-water frequency, integrated exactly over polar spectral cells.
Otherwise `depth` is a number or a `Field` of the water depth ``d``, and ``σ = \\sqrt{g κ \\tanh(κ d)}``
is evaluated at the center of each spectral cell.
"""
surface_elevation_variance(N::ProductField; gravitational_acceleration=default_gravitational_acceleration, depth=nothing) =
    surface_elevation_variance(N, depth, gravitational_acceleration)

surface_elevation_variance(N::ProductField, ::Nothing, g) = spectral_sum(N, deep_water_energy_measures(N, g) ./ g)

function surface_elevation_variance(N::ProductField, depth, g)
    FT = eltype(N)
    κ = spectral_table(radial_wavenumber, N.spectral_grid, FT)
    measures = spectral_table(spectral_cell_measure, N.spectral_grid, FT)
    variance = FiniteDepthVariance(N.data, κ, measures, depth, convert(FT, g))
    return spectral_reduction(variance, N)
end

"""
    FiniteDepthVariance(data, κ, measures, depth, g)

Kernel function that returns ``∑ₘₙ σ(κₘₙ, d) N[i, j, m, n] Δkₘₙ / g`` with ``σ² = g κ \\tanh(κ d)``.
"""
struct FiniteDepthVariance{D, T, H, FT}
    data :: D
    κ :: T
    measures :: T
    depth :: H
    g :: FT
end

Adapt.adapt_structure(to, v::FiniteDepthVariance) =
    FiniteDepthVariance(adapt(to, v.data), adapt(to, v.κ), adapt(to, v.measures), adapt(to, v.depth), v.g)

@inline column_depth_value(depth::Number, i, j) = depth
@inline column_depth_value(depth, i, j) = @inbounds depth[i, j, 1]

@inline function (v::FiniteDepthVariance)(i, j, k, grid)
    d = column_depth_value(v.depth, i, j)
    Nξ, Nη = size(v.κ)
    total = zero(eltype(v.data))
    @inbounds for n in 1:Nη, m in 1:Nξ
        κ = v.κ[m, n]
        σ = sqrt(v.g * κ * tanh(κ * d))
        total += σ * v.data[i, j, 1, m, n] * v.measures[m, n]
    end
    return total / v.g
end

"""
    significant_wave_height(N::ProductField; gravitational_acceleration=9.81, depth=nothing)

Return a `Field` for the significant wave height ``H_s = 4 \\sqrt{⟨η²⟩}``,
where ``⟨η²⟩`` is the [`surface_elevation_variance`](@ref).
"""
significant_wave_height(N::ProductField; kw...) = Field(4 * sqrt(surface_elevation_variance(N; kw...)))

"""
    total_action(N::ProductField)

Return the integral of `N` over both physical and spectral space.
"""
total_action(N::ProductField) = spectral_area_integral(N, spectral_cell_measures(N.spectral_grid))

"""
    deep_water_energy_density(N::ProductField; gravitational_acceleration=9.81)

Return a `Field` for the wave energy per unit area and density, ``∫∫ σ N \\, d²k`` with ``σ = \\sqrt{g κ}``.
"""
deep_water_energy_density(N::ProductField; gravitational_acceleration=default_gravitational_acceleration) =
    spectral_sum(N, deep_water_energy_measures(N, gravitational_acceleration))

"""
    total_deep_water_energy(N::ProductField; gravitational_acceleration=9.81)

Return the horizontal integral of the [`deep_water_energy_density`](@ref).
"""
total_deep_water_energy(N::ProductField; gravitational_acceleration=default_gravitational_acceleration) =
    spectral_area_integral(N, deep_water_energy_measures(N, gravitational_acceleration))

"""
    mean_deep_water_group_speed(N::ProductField; gravitational_acceleration=9.81)

Return a `Field` for the action-weighted mean of the deep-water group speed ``\\sqrt{g / κ} / 2``.
"""
function mean_deep_water_group_speed(N::ProductField; gravitational_acceleration=default_gravitational_acceleration)
    g = gravitational_acceleration
    measures = spectral_table((grid, m, n) -> deep_water_group_speed_measure(grid, m, n, g), N.spectral_grid, eltype(N))
    return spectral_ratio(N, measures, spectral_cell_measures(N.spectral_grid))
end
