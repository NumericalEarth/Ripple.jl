"""
    m0(N::ProductField)

Return a `Field` for the zeroth spectral moment ``m₀(x, y) = ∫∫ N \\, d²k``: the wave action per unit area.
"""
m0(N::ProductField) = spectral_sum(N, spectral_cell_measures(N.spectral_grid))

first_moment_measures(N::ProductField) = spectral_table(spectral_first_moment_measures, N.spectral_grid, eltype(N))
second_moment_measures(N::ProductField) = spectral_table(spectral_second_moment_measures, N.spectral_grid, eltype(N))

"""
    first_moment(N::ProductField)

Return two `Field`s for the components of the first spectral moment ``∫∫ \\boldsymbol{k} N \\, d²k``,
which is the depth-integrated pseudomomentum when `N` is the wave action.
"""
function first_moment(N::ProductField)
    μx, μy = first_moment_measures(N)
    return spectral_sum(N, μx), spectral_sum(N, μy)
end

"""
    second_moment(N::ProductField)

Return three `Field`s for the `xx`, `xy`, and `yy` components of ``∫∫ \\boldsymbol{k} \\boldsymbol{k} N \\, d²k``.
"""
function second_moment(N::ProductField)
    μxx, μxy, μyy = second_moment_measures(N)
    return spectral_sum(N, μxx), spectral_sum(N, μxy), spectral_sum(N, μyy)
end

"""
    mean_square_wavenumber(N::ProductField)

Return a `Field` for the action-weighted mean of ``κ²``.
"""
function mean_square_wavenumber(N::ProductField)
    μxx, _, μyy = second_moment_measures(N)
    return spectral_ratio(N, μxx .+ μyy, spectral_cell_measures(N.spectral_grid))
end

"""
    root_mean_square_wavenumber(N::ProductField)

Return a `Field` for the square root of [`mean_square_wavenumber`](@ref).
"""
root_mean_square_wavenumber(N::ProductField) = Field(sqrt(mean_square_wavenumber(N)))

"""
    mean_direction(N::ProductField)

Return a `Field` for the direction (in radians) of the [`first_moment`](@ref) of `N`.
"""
function mean_direction(N::ProductField)
    μx, μy = first_moment_measures(N)
    return spectral_reduction(SpectralDirection(N.data, μx, μy, 0), N)
end

"""
    mean_direction_vector(N::ProductField)

Return two `Field`s for the components of the unit vector that points along the [`first_moment`](@ref) of `N`.
"""
function mean_direction_vector(N::ProductField)
    μx, μy = first_moment_measures(N)
    return spectral_reduction(SpectralDirection(N.data, μx, μy, 1), N),
           spectral_reduction(SpectralDirection(N.data, μx, μy, 2), N)
end

frequency_measures(N::ProductField) =
    spectral_table((grid, m, n) -> spectral_frequency_power_measure(grid, m, n, 1), N.spectral_grid, eltype(N))

require_frequency_direction_grid(::FrequencyDirectionGrid, name) = nothing
require_frequency_direction_grid(grid, name) =
    throw(ArgumentError("$name requires a FrequencyDirectionGrid, but the spectral grid is a $(nameof(typeof(grid)))"))

"""
    mean_frequency(N::ProductField)

Return a `Field` for the action-weighted mean frequency. Requires a `FrequencyDirectionGrid`.
"""
function mean_frequency(N::ProductField)
    require_frequency_direction_grid(N.spectral_grid, "mean_frequency")
    return spectral_ratio(N, frequency_measures(N), spectral_cell_measures(N.spectral_grid))
end

"""
    mean_period(N::ProductField)

Return a `Field` for the inverse of the [`mean_frequency`](@ref). Requires a `FrequencyDirectionGrid`.
"""
function mean_period(N::ProductField)
    require_frequency_direction_grid(N.spectral_grid, "mean_period")
    return spectral_ratio(N, spectral_cell_measures(N.spectral_grid), frequency_measures(N), Inf)
end
