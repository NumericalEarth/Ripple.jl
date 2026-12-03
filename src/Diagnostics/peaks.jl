#####
##### Spectral peaks: the coordinate value at the maximum of the cell-integrated action.
##### For polar grids the action is first integrated over direction (or wavenumber)
##### to find the peak wavenumber band (or direction band).
#####

"""
    SpectralPeak{dims}(data, weights, values)

Kernel function that returns `values` at the maximum of ``N w`` summed over `dims`:
`dims = 2` returns `values[m]` at the peak of the direction-integrated spectrum,
`dims = 1` returns `values[n]` at the peak of the wavenumber-integrated spectrum, and
`dims = nothing` returns `values[m, n]` at the peak spectral cell.
"""
struct SpectralPeak{dims, D, W, V}
    data :: D
    weights :: W
    values :: V

    SpectralPeak{dims}(data::D, weights::W, values::V) where {dims, D, W, V} = new{dims, D, W, V}(data, weights, values)
end

Adapt.adapt_structure(to, p::SpectralPeak{dims}) where dims =
    SpectralPeak{dims}(adapt(to, p.data), adapt(to, p.weights), adapt(to, p.values))

@inline function (p::SpectralPeak{2})(i, j, k, grid)
    Nξ, Nη = size(p.weights)
    FT = eltype(p.data)
    peak = typemin(FT)
    peak_value = zero(FT)
    @inbounds for m in 1:Nξ
        band = zero(FT)
        for n in 1:Nη
            band += p.data[i, j, 1, m, n] * p.weights[m, n]
        end
        larger = band > peak
        peak = ifelse(larger, band, peak)
        peak_value = ifelse(larger, p.values[m], peak_value)
    end
    return peak_value
end

@inline function (p::SpectralPeak{1})(i, j, k, grid)
    Nξ, Nη = size(p.weights)
    FT = eltype(p.data)
    peak = typemin(FT)
    peak_value = zero(FT)
    @inbounds for n in 1:Nη
        band = zero(FT)
        for m in 1:Nξ
            band += p.data[i, j, 1, m, n] * p.weights[m, n]
        end
        larger = band > peak
        peak = ifelse(larger, band, peak)
        peak_value = ifelse(larger, p.values[n], peak_value)
    end
    return peak_value
end

@inline function (p::SpectralPeak{nothing})(i, j, k, grid)
    Nξ, Nη = size(p.weights)
    FT = eltype(p.data)
    peak = typemin(FT)
    peak_value = zero(FT)
    @inbounds for n in 1:Nη, m in 1:Nξ
        cell = p.data[i, j, 1, m, n] * p.weights[m, n]
        larger = cell > peak
        peak = ifelse(larger, cell, peak)
        peak_value = ifelse(larger, p.values[m, n], peak_value)
    end
    return peak_value
end

spectral_peak(N::ProductField, dims, values) =
    spectral_reduction(SpectralPeak{dims}(N.data, spectral_cell_measures(N.spectral_grid), values), N)

# Peak of `f(κ)` over wavenumber bands for polar grids, and over cells otherwise
function radial_peak(f, N::ProductField, grid::PolarSpectralGrid)
    values = on_architecture(architecture(grid), convert(Array{eltype(N)}, f.(Array(grid.κ))))
    return spectral_peak(N, 2, values)
end

radial_peak(f, N::ProductField, grid) =
    spectral_peak(N, nothing, spectral_table((grid, m, n) -> f(radial_wavenumber(grid, m, n)), grid, eltype(N)))

"""
    peak_wavenumber(N::ProductField)

Return a `Field` for the wavenumber magnitude at the peak of the spectrum.
"""
peak_wavenumber(N::ProductField) = radial_peak(identity, N, N.spectral_grid)

"""
    peak_direction(N::ProductField)

Return a `Field` for the direction (in radians) at the peak of the spectrum.
"""
peak_direction(N::ProductField) = peak_direction(N, N.spectral_grid)
peak_direction(N, grid::PolarSpectralGrid) = spectral_peak(N, 1, convert.(eltype(N), grid.φ))
peak_direction(N, grid) = spectral_peak(N, nothing, spectral_table(spectral_direction, grid, eltype(N)))

"""
    deep_water_peak_phase_speed(N::ProductField; gravitational_acceleration=9.81)

Return a `Field` for the deep-water phase speed ``\\sqrt{g / κ}`` at the [`peak_wavenumber`](@ref).
"""
function deep_water_peak_phase_speed(N::ProductField; gravitational_acceleration=default_gravitational_acceleration)
    g = gravitational_acceleration
    return radial_peak(κ -> sqrt(g / κ), N, N.spectral_grid)
end

"""
    wave_age(N::ProductField, wind; time=0, gravitational_acceleration=9.81)

Return a `Field` for the wave age: the [`deep_water_peak_phase_speed`](@ref) divided by the wind speed.
`wind` may be a number, an array with the horizontal size of `N`, a `Field`, or a function `wind(x, y, time)`.
"""
function wave_age(N::ProductField, wind; time=0, gravitational_acceleration=default_gravitational_acceleration)
    phase_speed = deep_water_peak_phase_speed(N; gravitational_acceleration)
    return Field(phase_speed / wind_speed_operand(wind, N.grid, time))
end

wind_speed_operand(wind::Number, grid, time) = wind
wind_speed_operand(wind::AbstractField, grid, time) = wind

function wind_speed_operand(wind, grid, time)
    speed = Field(surface_location, grid; indices=surface_indices(grid))
    set!(speed, wind_speed_values(wind, grid, time))
    return speed
end

wind_speed_values(wind::AbstractArray, grid, time) = reshape(wind, size(wind, 1), size(wind, 2), 1)
wind_speed_values(wind, grid, time) = horizontal_function((x, y, kx, ky) -> wind(x, y, time), nothing, nothing, grid)

"""
    peak_frequency(N::ProductField)

Return a `Field` for the frequency at the peak of the direction-integrated spectrum.
Requires a `FrequencyDirectionGrid`.
"""
function peak_frequency(N::ProductField)
    require_frequency_direction_grid(N.spectral_grid, "peak_frequency")
    return spectral_peak(N, 2, convert.(eltype(N), N.spectral_grid.frequency))
end

"""
    peak_period(N::ProductField)

Return a `Field` for the inverse of the [`peak_frequency`](@ref). Requires a `FrequencyDirectionGrid`.
"""
function peak_period(N::ProductField)
    require_frequency_direction_grid(N.spectral_grid, "peak_period")
    return spectral_peak(N, 2, convert.(eltype(N), inv.(N.spectral_grid.frequency)))
end
