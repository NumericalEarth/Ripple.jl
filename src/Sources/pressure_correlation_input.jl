"""
    PressureCorrelationInput(; drag = BulkWindDrag(), wind, direction = 0,
                               growth_parameter = 1.2,
                               wave_age_shift = 0.011,
                               spreading_power = 2,
                               charnock_parameter = 0.0095,
                               air_density = 1.225,
                               water_density = 1025,
                               von_karman_constant = 0.4,
                               gravitational_acceleration = 9.81,
                               maximum_wave_stress_fraction = 0.4)

Wind input by the correlation of wave-induced air pressure with wave slope, following the quasi-linear
theory of Janssen (1991) as used in WAM cycle 4,

```math
S = \\frac{ρ_a}{ρ_w} \\frac{β}{ϰ^2} e^Z Z^4 \\left ( \\frac{u_★}{c} + z_α \\right )^2 \\cos^p(φ - φ_w) \\, σ N ,
\\qquad Z = \\log(κ z₁) + \\frac{ϰ}{(u_★ / c + z_α) \\cos(φ - φ_w)} ,
```

for ``Z < 0``, where ``β`` is the `growth_parameter`, ``ϰ`` is the `von_karman_constant`, ``z_α`` is the
`wave_age_shift`, ``p`` is the `spreading_power`, and ``z₁ = α₀ u_★² / g`` is a roughness length with
`charnock_parameter` ``α₀``. The friction velocity ``u_★`` is computed from the 10-meter `wind` speed with `drag`.

`wind` is a wind speed (a number or function), in which case `direction` is the wind direction, or a wind
such as [`HollandHurricaneWind`](@ref) that provides both speed and direction.

The roughness length does not depend on the wave-supported stress. Inside [`PrecomputedSources`](@ref),
the growth rate is instead reduced uniformly so that the wave-supported stress does not exceed
`maximum_wave_stress_fraction` of the total stress ``ρ_a u_★²``.
"""
struct PressureCorrelationInput{D, W, A, FT} <: AbstractSourceTerm
    drag :: D
    wind :: W
    direction :: A
    growth_parameter :: FT
    wave_age_shift :: FT
    spreading_power :: FT
    charnock_parameter :: FT
    air_density :: FT
    water_density :: FT
    von_karman_constant :: FT
    gravitational_acceleration :: FT
    maximum_wave_stress_fraction :: FT
end

function PressureCorrelationInput(; drag = BulkWindDrag(), wind, direction = 0,
                                    growth_parameter = 1.2,
                                    wave_age_shift = 0.011,
                                    spreading_power = 2,
                                    charnock_parameter = 0.0095,
                                    air_density = 1.225,
                                    water_density = 1025,
                                    von_karman_constant = 0.4,
                                    gravitational_acceleration = default_gravitational_acceleration,
                                    maximum_wave_stress_fraction = 0.4)

    parameters = promote(float(growth_parameter), float(wave_age_shift), float(spreading_power),
                         float(charnock_parameter), float(air_density), float(water_density),
                         float(von_karman_constant), float(gravitational_acceleration),
                         float(maximum_wave_stress_fraction))

    return PressureCorrelationInput(drag, source_parameter(wind), source_parameter(direction), parameters...)
end

@inline wind_speed_and_direction(wind, direction, fields, i, j) =
    source_value(wind, fields, i, j), source_value(direction, fields, i, j)

@inline function wind_speed_and_direction(wind::AbstractWind, direction, fields, i, j)
    x, y = cell_center(i, j, fields.grid)
    t = fields.clock.time
    return wind_speed(wind, x, y, t), wind_angle(wind, x, y, t)
end

# Growth rate S / N for wavenumber κ and direction φ, given the friction velocity u★ and wind direction φʷ
@inline function pressure_correlation_growth_rate(s::PressureCorrelationInput, κ, φ, u★, φʷ)
    g = s.gravitational_acceleration
    ϰ = s.von_karman_constant
    σ = sqrt(g * κ)
    c = σ / κ
    cosθ = cos(φ - φʷ)
    z₁ = s.charnock_parameter * u★^2 / g
    inverse_wave_age = u★ / c + s.wave_age_shift
    Z = log(κ * z₁) + ϰ / (inverse_wave_age * cosθ)

    rate = s.air_density / s.water_density * (s.growth_parameter / ϰ^2) *
           exp(Z) * Z^4 * inverse_wave_age^2 * cosθ^s.spreading_power * σ

    growing = (κ > 0) & (u★ > 0) & (cosθ > 0) & (Z < 0)
    return ifelse(growing, rate, zero(rate))
end

@inline function pressure_correlation_growth_rate(s::PressureCorrelationInput, fields, i, j, m, n)
    U₁₀, φʷ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    u★ = friction_velocity(s.drag, U₁₀)
    kx, ky = k_components(fields.spectral_grid, m, n)
    return pressure_correlation_growth_rate(s, hypot(kx, ky), atan(ky, kx), u★, φʷ)
end

@inline function source_split(s::PressureCorrelationInput, ::Nothing, fields, i, j, m, n)
    rate = pressure_correlation_growth_rate(s, fields, i, j, m, n)
    return @inbounds growth_split(rate, fields.action[i, j, m, n])
end

#####
##### Wave-supported stress cap
#####

"""
    WaveStressCap(stress_factor, growth_rate, directions)

State for [`PressureCorrelationInput`](@ref) that holds the factor, between 0 and 1, by which the growth rate
is multiplied at each horizontal location so that the wave-supported stress is bounded. The uncapped
`growth_rate` at each physical and spectral cell is computed once per tendency evaluation and shared between
the wave-supported stress and the source term. The `directions` hold the wavenumber magnitude κ, direction φ,
and `cos(φ)`, `sin(φ)` of each spectral cell, which are computed on the architecture of the model.
"""
struct WaveStressCap{A, R, D}
    stress_factor :: A
    growth_rate :: R
    directions :: D
end

Adapt.adapt_structure(to, cap::WaveStressCap) =
    WaveStressCap(adapt(to, cap.stress_factor), adapt(to, cap.growth_rate), adapt(to, cap.directions))

function wave_stress_cap(::PressureCorrelationInput, grid, spectral_grid, FT)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    Nξ, Nη = coordinate_size(spectral_grid)
    stress_factor = zeros(arch, FT, Nx, Ny)
    growth_rate = zeros(arch, FT, Nx, Ny, Nξ, Nη)
    directions = (κ = zeros(arch, FT, Nξ, Nη), φ = zeros(arch, FT, Nξ, Nη),
                  cosφ = zeros(arch, FT, Nξ, Nη), sinφ = zeros(arch, FT, Nξ, Nη))
    launch!(arch, grid, (Nξ, Nη), _compute_wave_directions!, directions, spectral_grid)
    return WaveStressCap(stress_factor, growth_rate, directions)
end

wave_stress_cap(source, grid, spectral_grid, FT) = nothing

@kernel function _compute_wave_directions!(directions, spectral_grid)
    m, n = @index(Global, NTuple)
    kx, ky = k_components(spectral_grid, m, n)
    φ = atan(ky, kx)
    @inbounds begin
        directions.κ[m, n] = hypot(kx, ky)
        directions.φ[m, n] = φ
        directions.cosφ[m, n] = cos(φ)
        directions.sinφ[m, n] = sin(φ)
    end
end

function compute_source_state!(cap::WaveStressCap, s::PressureCorrelationInput, fields)
    grid = fields.grid
    arch = architecture(grid)
    launch!(arch, grid, size(cap.growth_rate), _compute_growth_rate!, cap.growth_rate, s, cap.directions, fields)
    launch!(arch, grid, size(cap.stress_factor), _compute_wave_stress_factor!,
            cap.stress_factor, cap.growth_rate, s, cap.directions, fields)
    return nothing
end

@kernel function _compute_growth_rate!(growth_rate, s, directions, fields)
    i, j, m, n = @index(Global, NTuple)
    U₁₀, φʷ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    u★ = friction_velocity(s.drag, U₁₀)
    @inbounds growth_rate[i, j, m, n] = pressure_correlation_growth_rate(s, directions.κ[m, n], directions.φ[m, n], u★, φʷ)
end

@kernel function _compute_wave_stress_factor!(stress_factor, growth_rate, s, directions, fields)
    i, j = @index(Global, NTuple)
    N = fields.action
    spectral_grid = fields.spectral_grid
    Nξ, Nη = coordinate_size(spectral_grid)

    U₁₀, φʷ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    u★ = friction_velocity(s.drag, U₁₀)
    τˣ = zero(eltype(N))
    τʸ = zero(eltype(N))

    # Wave-supported stress: the flux of momentum ρ_w ∫∫ k S d²k into the waves
    @inbounds for n in 1:Nη, m in 1:Nξ
        κ = directions.κ[m, n]
        rate = growth_rate[i, j, m, n]
        Nᵢⱼ = max(N[i, j, m, n], zero(eltype(N)))
        momentum_flux = s.water_density * κ * rate * Nᵢⱼ * spectral_cell_measure(spectral_grid, m, n)
        momentum_flux = ifelse(κ > 0, momentum_flux, zero(momentum_flux))
        τˣ += momentum_flux * directions.cosφ[m, n]
        τʸ += momentum_flux * directions.sinφ[m, n]
    end

    wave_stress = max(τˣ * cos(φʷ) + τʸ * sin(φʷ), zero(τˣ))
    maximum_wave_stress = s.maximum_wave_stress_fraction * s.air_density * u★^2
    capped = (wave_stress > maximum_wave_stress) & (maximum_wave_stress > 0)
    @inbounds stress_factor[i, j] = ifelse(capped, maximum_wave_stress / wave_stress, one(wave_stress))
end

@inline function source_split(s::PressureCorrelationInput, cap::WaveStressCap, fields, i, j, m, n)
    @inbounds rate = cap.growth_rate[i, j, m, n]
    return @inbounds growth_split(rate * cap.stress_factor[i, j], fields.action[i, j, m, n])
end
