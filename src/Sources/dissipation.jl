#####
##### Idealized dissipation: damping of wave action at a prescribed rate
#####

"""
    WhitecappingDissipation(; rate=0, saturation_threshold=1, saturation_power=1,
                              wavenumber_power=1, reference_wavenumber=1)

Damping that switches on where the zeroth moment ``m₀ = ∫∫ N \\, d²k`` exceeds `saturation_threshold`,

```math
λ = r \\max(m₀ / m_s - 1, 0)^q (κ / κ_r)^p .
```
"""
struct WhitecappingDissipation{R, FT} <: AbstractSourceTerm
    rate :: R
    saturation_threshold :: FT
    saturation_power :: FT
    wavenumber_power :: FT
    reference_wavenumber :: FT
end

function WhitecappingDissipation(; rate=0, saturation_threshold=1, saturation_power=1,
                                   wavenumber_power=1, reference_wavenumber=1)
    validate_positive(; saturation_threshold, reference_wavenumber)
    validate_nonnegative(; wavenumber_power)
    parameters = promote(float(saturation_threshold), float(saturation_power),
                         float(wavenumber_power), float(reference_wavenumber))
    return WhitecappingDissipation(source_parameter(rate), parameters...)
end

source_state(::WhitecappingDissipation, grid, spectral_grid, FT) = zeroth_moment_state(grid)
compute_source_state!(m₀, ::WhitecappingDissipation, fields) = compute_zeroth_moment!(m₀, fields)

@inline function source_split(s::WhitecappingDissipation, m₀, fields, i, j, m, n)
    @inbounds saturation = m₀[i, j] / s.saturation_threshold
    excess = max(saturation - 1, zero(saturation))
    spectral_factor = radial_power_factor(fields.spectral_grid, m, n, s.wavenumber_power, s.reference_wavenumber)
    rate = source_value(s.rate, fields, i, j) * excess^s.saturation_power * spectral_factor
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end

"""
    DepthLimitedBreaking(; rate=0, depth=1, breaking_ratio=0.78, power=2, minimum_depth=1e-6,
                           gravitational_acceleration=9.81)

Damping that switches on where the significant wave height ``H_s`` exceeds the fraction
`breaking_ratio` of the water `depth`,

```math
λ = r \\max \\left ( \\frac{H_s}{γ d} - 1, 0 \\right )^q .
```
"""
struct DepthLimitedBreaking{R, D, FT} <: AbstractSourceTerm
    rate :: R
    depth :: D
    breaking_ratio :: FT
    power :: FT
    minimum_depth :: FT
    gravitational_acceleration :: FT
end

function DepthLimitedBreaking(; rate=0, depth=1, breaking_ratio=0.78, power=2, minimum_depth=1e-6,
                                gravitational_acceleration=default_gravitational_acceleration)
    validate_positive(; breaking_ratio, minimum_depth, gravitational_acceleration)
    parameters = promote(float(breaking_ratio), float(power), float(minimum_depth), float(gravitational_acceleration))
    return DepthLimitedBreaking(source_parameter(rate), source_parameter(depth), parameters...)
end

source_state(::DepthLimitedBreaking, grid, spectral_grid, FT) = zeroth_moment_state(grid)

function compute_source_state!(variance, s::DepthLimitedBreaking, fields)
    grid = fields.grid
    launch!(architecture(grid), grid, size(variance), _compute_surface_elevation_variance!,
            variance, fields.action.data, fields.spectral_grid, s.gravitational_acceleration)
    return nothing
end

@kernel function _compute_surface_elevation_variance!(variance, N, spectral_grid, g)
    i, j = @index(Global, NTuple)
    Nξ, Nη = coordinate_size(spectral_grid)
    total = zero(eltype(N))
    @inbounds for n in 1:Nη, m in 1:Nξ
        σ = sqrt(g * radial_wavenumber(spectral_grid, m, n))
        total += σ * N[i, j, 1, m, n] * spectral_cell_measure(spectral_grid, m, n) / g
    end
    @inbounds variance[i, j] = total
end

@inline function source_split(s::DepthLimitedBreaking, variance, fields, i, j, m, n)
    depth = max(source_value(s.depth, fields, i, j), s.minimum_depth)
    @inbounds wave_height = 4 * sqrt(max(variance[i, j], zero(eltype(variance))))
    excess = max(wave_height / (s.breaking_ratio * depth) - 1, zero(wave_height))
    rate = source_value(s.rate, fields, i, j) * excess^s.power
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end

"""
    FrequencyDissipation(; rate=0, reference_frequency=1, power=1)

Damping at a rate proportional to a power of frequency, ``λ = r (f / f_r)^p``. Requires a `FrequencyDirectionGrid`.
"""
struct FrequencyDissipation{R, FT} <: AbstractSourceTerm
    rate :: R
    reference_frequency :: FT
    power :: FT
end

function FrequencyDissipation(; rate=0, reference_frequency=1, power=1)
    validate_positive(; reference_frequency)
    validate_nonnegative(; power)
    return FrequencyDissipation(source_parameter(rate), promote(float(reference_frequency), float(power))...)
end

@inline function source_split(s::FrequencyDissipation, state, fields, i, j, m, n)
    spectral_factor = frequency_power_factor(fields.spectral_grid, m, n, s.power, s.reference_frequency)
    rate = source_value(s.rate, fields, i, j) * spectral_factor
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end

"""
    WavenumberDissipation(; rate=0, reference_wavenumber=1, power=1)

Damping at a rate proportional to a power of wavenumber, ``λ = r (κ / κ_r)^p``.
"""
struct WavenumberDissipation{R, FT} <: AbstractSourceTerm
    rate :: R
    reference_wavenumber :: FT
    power :: FT
end

function WavenumberDissipation(; rate=0, reference_wavenumber=1, power=1)
    validate_positive(; reference_wavenumber)
    validate_nonnegative(; power)
    return WavenumberDissipation(source_parameter(rate), promote(float(reference_wavenumber), float(power))...)
end

@inline function source_split(s::WavenumberDissipation, state, fields, i, j, m, n)
    spectral_factor = radial_power_factor(fields.spectral_grid, m, n, s.power, s.reference_wavenumber)
    rate = source_value(s.rate, fields, i, j) * spectral_factor
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end

"""
    BottomFriction(; rate=0, depth=nothing, reference_depth=1, depth_power=1, minimum_depth=1e-6,
                     wavenumber_power=0, reference_wavenumber=1)

Damping at a rate that increases in shallow water, ``λ = r (d_r / d)^q (κ / κ_r)^p``.
With `depth = nothing`, the rate does not depend on depth.
"""
struct BottomFriction{R, D, FT} <: AbstractSourceTerm
    rate :: R
    depth :: D
    reference_depth :: FT
    depth_power :: FT
    minimum_depth :: FT
    wavenumber_power :: FT
    reference_wavenumber :: FT
end

function BottomFriction(; rate=0, depth=nothing, reference_depth=1, depth_power=1, minimum_depth=1e-6,
                          wavenumber_power=0, reference_wavenumber=1)
    validate_positive(; reference_depth, minimum_depth, reference_wavenumber)
    validate_nonnegative(; wavenumber_power)
    parameters = promote(float(reference_depth), float(depth_power), float(minimum_depth),
                         float(wavenumber_power), float(reference_wavenumber))
    return BottomFriction(source_parameter(rate), source_parameter(depth), parameters...)
end

@inline depth_factor(s::BottomFriction{<:Any, Nothing}, fields, i, j) = one(s.reference_depth)

@inline function depth_factor(s::BottomFriction, fields, i, j)
    depth = max(source_value(s.depth, fields, i, j), s.minimum_depth)
    return (s.reference_depth / depth)^s.depth_power
end

@inline function source_split(s::BottomFriction, state, fields, i, j, m, n)
    spectral_factor = radial_power_factor(fields.spectral_grid, m, n, s.wavenumber_power, s.reference_wavenumber)
    rate = source_value(s.rate, fields, i, j) * depth_factor(s, fields, i, j) * spectral_factor
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end

"""
    IceDamping(; rate=0, concentration=1, wavenumber_power=0, reference_wavenumber=1)

Damping in proportion to the sea ice `concentration`, ``λ = r A (κ / κ_r)^p``.
"""
struct IceDamping{R, C, FT} <: AbstractSourceTerm
    rate :: R
    concentration :: C
    wavenumber_power :: FT
    reference_wavenumber :: FT
end

function IceDamping(; rate=0, concentration=1, wavenumber_power=0, reference_wavenumber=1)
    validate_positive(; reference_wavenumber)
    validate_nonnegative(; wavenumber_power)
    parameters = promote(float(wavenumber_power), float(reference_wavenumber))
    return IceDamping(source_parameter(rate), source_parameter(concentration), parameters...)
end

@inline function source_split(s::IceDamping, state, fields, i, j, m, n)
    spectral_factor = radial_power_factor(fields.spectral_grid, m, n, s.wavenumber_power, s.reference_wavenumber)
    concentration = source_value(s.concentration, fields, i, j)
    concentration = clamp(concentration, zero(concentration), one(concentration))
    rate = source_value(s.rate, fields, i, j) * concentration * spectral_factor
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end

"""
    SwellDissipation(; rate=0, direction=0, spreading_power=2, wavenumber_power=0, reference_wavenumber=1)

Damping of waves that are not aligned with the wind `direction`,
``λ = r (1 - \\cos^q(φ - φ_w)) (κ / κ_r)^p``.
"""
struct SwellDissipation{R, D, P, FT} <: AbstractSourceTerm
    rate :: R
    direction :: D
    spreading_power :: P
    wavenumber_power :: FT
    reference_wavenumber :: FT
end

function SwellDissipation(; rate=0, direction=0, spreading_power=2, wavenumber_power=0, reference_wavenumber=1)
    validate_positive(; reference_wavenumber)
    validate_nonnegative(; spreading_power, wavenumber_power)
    parameters = promote(float(wavenumber_power), float(reference_wavenumber))
    return SwellDissipation(source_parameter(rate), source_parameter(direction), spreading_power, parameters...)
end

@inline function source_split(s::SwellDissipation, state, fields, i, j, m, n)
    spectral_factor = radial_power_factor(fields.spectral_grid, m, n, s.wavenumber_power, s.reference_wavenumber)
    direction = wind_direction(s.direction, fields, i, j)
    wind_sea_weight = wind_directional_weight(fields.spectral_grid, m, n, direction, s.spreading_power)
    swell_weight = max(1 - wind_sea_weight, zero(wind_sea_weight))
    rate = source_value(s.rate, fields, i, j) * swell_weight * spectral_factor
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end
