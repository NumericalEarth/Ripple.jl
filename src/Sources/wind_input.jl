#####
##### Idealized wind input: exponential growth of wave action at a prescribed rate
#####

"""
    LinearWindInput(; rate=0)

Wave growth at a uniform `rate` in all directions: ``S = r N``.
"""
struct LinearWindInput{R} <: AbstractSourceTerm
    rate :: R
end

LinearWindInput(; rate=0) = LinearWindInput(source_parameter(rate))

@inline source_split(source::LinearWindInput, state, fields, i, j, m, n) =
    @inbounds growth_split(source_value(source.rate, fields, i, j), fields.action[i, j, m, n])

# The directional weights are averaged exactly over polar spectral cells for integer powers only
validate_integer_spreading_power(p) = isinteger(p) ||
    throw(ArgumentError("spreading_power must be an integer, but spreading_power = $p"))

"""
    ExponentialWindInput(; rate=0, direction=0, spreading_power=2)

Wave growth at `rate` for waves aligned with the wind `direction`, and reduced by
``\\cos^p`` of the angle between the wave and wind directions with ``p`` the `spreading_power`.
"""
struct ExponentialWindInput{R, D, P} <: AbstractSourceTerm
    rate :: R
    direction :: D
    spreading_power :: P
end

function ExponentialWindInput(; rate=0, direction=0, spreading_power=2)
    validate_nonnegative(; spreading_power)
    validate_integer_spreading_power(spreading_power)
    return ExponentialWindInput(source_parameter(rate), source_parameter(direction), spreading_power)
end

@inline function source_split(source::ExponentialWindInput, state, fields, i, j, m, n)
    direction = wind_direction(source.direction, fields, i, j)
    weight = wind_directional_weight(fields.spectral_grid, m, n, direction, source.spreading_power)
    rate = source_value(source.rate, fields, i, j) * weight
    return @inbounds growth_split(rate, fields.action[i, j, m, n])
end

"""
    PowerLawWindInput(; rate=0, speed=1, direction=0, reference_speed=1, speed_power=1, spreading_power=2)

Wave growth at a rate that increases as a power of the wind `speed`, ``r (U / U_r)^q \\cos^p``.
`speed` and `direction` may be numbers, functions, or a wind such as [`HollandHurricaneWind`](@ref).
"""
struct PowerLawWindInput{R, S, D, FT, P} <: AbstractSourceTerm
    rate :: R
    speed :: S
    direction :: D
    reference_speed :: FT
    speed_power :: FT
    spreading_power :: P
end

function PowerLawWindInput(; rate=0, speed=1, direction=0, reference_speed=1, speed_power=1, spreading_power=2)
    validate_positive(; reference_speed)
    validate_nonnegative(; speed_power, spreading_power)
    validate_integer_spreading_power(spreading_power)
    reference_speed, speed_power = promote(float(reference_speed), float(speed_power))
    return PowerLawWindInput(source_parameter(rate), source_parameter(speed), source_parameter(direction),
                             reference_speed, speed_power, spreading_power)
end

@inline function source_split(source::PowerLawWindInput, state, fields, i, j, m, n)
    speed = source_value(source.speed, fields, i, j)
    direction = wind_direction(source.direction, fields, i, j)
    speed_factor = (speed / source.reference_speed)^source.speed_power
    weight = wind_directional_weight(fields.spectral_grid, m, n, direction, source.spreading_power)
    rate = source_value(source.rate, fields, i, j) * speed_factor * weight
    return @inbounds growth_split(rate, fields.action[i, j, m, n])
end

"""
    WaveAgeWindInput(; rate=0, speed=10, direction=0, inverse_wave_age_threshold=0.83,
                       power=1, spreading_power=1, gravitational_acceleration=9.81)

Wave growth for waves that travel slower than the wind: the growth rate is
``r \\max(U \\cos θ / c - a, 0)^q \\cos^p θ``, where ``c = \\sqrt{g / κ}`` is the deep-water phase speed,
``θ`` is the angle between waves and wind, and ``a`` is the `inverse_wave_age_threshold`.
"""
struct WaveAgeWindInput{R, S, D, FT} <: AbstractSourceTerm
    rate :: R
    speed :: S
    direction :: D
    inverse_wave_age_threshold :: FT
    power :: FT
    spreading_power :: FT
    gravitational_acceleration :: FT
end

function WaveAgeWindInput(; rate=0, speed=10, direction=0, inverse_wave_age_threshold=0.83,
                            power=1, spreading_power=1,
                            gravitational_acceleration=default_gravitational_acceleration)
    validate_nonnegative(; inverse_wave_age_threshold, power, spreading_power)
    validate_positive(; gravitational_acceleration)
    parameters = promote(float(inverse_wave_age_threshold), float(power), float(spreading_power),
                         float(gravitational_acceleration))
    return WaveAgeWindInput(source_parameter(rate), source_parameter(speed), source_parameter(direction), parameters...)
end

@inline function source_split(source::WaveAgeWindInput, state, fields, i, j, m, n)
    kx, ky = k_components(fields.spectral_grid, m, n)
    κ = hypot(kx, ky)
    direction = wind_direction(source.direction, fields, i, j)
    alignment = max((kx * cos(direction) + ky * sin(direction)) / κ, zero(κ))
    speed = source_value(source.speed, fields, i, j)
    phase_speed = sqrt(source.gravitational_acceleration / κ)
    inverse_wave_age = speed * alignment / phase_speed
    excess = max(inverse_wave_age - source.inverse_wave_age_threshold, zero(inverse_wave_age))
    rate = source_value(source.rate, fields, i, j) * excess^source.power * alignment^source.spreading_power
    rate = ifelse((κ > 0) & (alignment > 0), rate, zero(rate))
    return @inbounds growth_split(rate, fields.action[i, j, m, n])
end
