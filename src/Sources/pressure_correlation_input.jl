"""
    WaveSupportedRoughness(; reference_height = 10,
                             roughness_exponent = 0.5,
                             maximum_wave_stress = 5,
                             iterations = 10)

The sea-state-dependent roughness of Janssen (1991), as used in WAM cycle 4 and in WAVEWATCH III (`ST3`).
The friction velocity ``u_★`` and roughness length ``z₀`` satisfy the logarithmic wind profile and

```math
U_{10} = \\frac{u_★}{ϰ} \\log \\left ( \\frac{z_r}{z₀} \\right ) ,
\\qquad
z₀ = \\frac{α₀ u_★² / g}{(1 - τ_w / u_★²)^{x}} ,
```

where ``z_r`` is the `reference_height`, ``x`` is the `roughness_exponent`, ``α₀`` is the Charnock parameter of
[`PressureCorrelationInput`](@ref), and ``τ_w = (ρ_w / ρ_a) ∫∫ \\boldsymbol{k} S_{in} \\, d²k`` is the kinematic
wave-supported stress, bounded by `maximum_wave_stress` (in m² s⁻²). The wind input is stronger on young seas,
which support a large fraction of the wind stress.

As in WAVEWATCH III, the wave-supported stress is computed from the friction velocity of the previous
tendency evaluation, and ``u_★`` is found with `iterations` Newton iterations.
"""
struct WaveSupportedRoughness{FT}
    reference_height :: FT
    roughness_exponent :: FT
    maximum_wave_stress :: FT
    iterations :: Int
end

function WaveSupportedRoughness(; reference_height = 10,
                                  roughness_exponent = 0.5,
                                  maximum_wave_stress = 5,
                                  iterations = 10)
    validate_positive(; reference_height, maximum_wave_stress)
    parameters = promote(float(reference_height), float(roughness_exponent), float(maximum_wave_stress))
    return WaveSupportedRoughness(parameters..., iterations)
end

with_float_type(FT, r::WaveSupportedRoughness) =
    WaveSupportedRoughness(convert(FT, r.reference_height), convert(FT, r.roughness_exponent),
                           convert(FT, r.maximum_wave_stress), r.iterations)

"""
    PressureCorrelationInput(; wind, direction = 0,
                               drag = WaveSupportedRoughness(),
                               growth_parameter = 1.2,
                               wave_age_shift = 0.011,
                               spreading_power = 2,
                               charnock_parameter = 0.0095,
                               air_density = 1.225,
                               water_density = 1025,
                               von_karman_constant = 0.4,
                               gravitational_acceleration = 9.81)

Wind input by the correlation of wave-induced air pressure with wave slope, following the quasi-linear
theory of Janssen (1991) as used in WAM cycle 4 and in WAVEWATCH III (`ST3`),

```math
S = \\frac{ρ_a}{ρ_w} \\frac{β}{ϰ^2} e^Z Z^4 \\left ( \\frac{u_★}{c} + z_α \\right )^2 \\cos^p(φ - φ_w) \\, σ N ,
\\qquad Z = \\log(κ z₀) + \\frac{ϰ}{(u_★ / c + z_α) \\cos(φ - φ_w)} ,
```

for ``Z < 0``, where ``β`` is the `growth_parameter`, ``ϰ`` is the `von_karman_constant`, ``z_α`` is the
`wave_age_shift`, ``p`` is the `spreading_power`, and ``z₀`` is the roughness length.

`drag` determines the friction velocity ``u_★`` and the roughness length from the 10-meter `wind` speed:

- [`WaveSupportedRoughness`](@ref) (the default): the sea-state-dependent roughness of Janssen (1991);
- [`BulkWindDrag`](@ref): ``u_★`` from a drag coefficient and the Charnock roughness ``z₀ = α₀ u_★² / g``,
  with `charnock_parameter` ``α₀``.

`wind` is a wind speed (a number or function), in which case `direction` is the wind direction, or a wind
such as [`HollandHurricaneWind`](@ref) that provides both speed and direction.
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
end

function PressureCorrelationInput(; wind, direction = 0,
                                    drag = WaveSupportedRoughness(),
                                    growth_parameter = 1.2,
                                    wave_age_shift = 0.011,
                                    spreading_power = 2,
                                    charnock_parameter = 0.0095,
                                    air_density = 1.225,
                                    water_density = 1025,
                                    von_karman_constant = 0.4,
                                    gravitational_acceleration = default_gravitational_acceleration)

    parameters = promote(float(growth_parameter), float(wave_age_shift), float(spreading_power),
                         float(charnock_parameter), float(air_density), float(water_density),
                         float(von_karman_constant), float(gravitational_acceleration))

    return PressureCorrelationInput(drag, source_parameter(wind), source_parameter(direction), parameters...)
end

@inline wind_speed_and_direction(wind, direction, fields, i, j) =
    source_value(wind, fields, i, j), source_value(direction, fields, i, j)

@inline function wind_speed_and_direction(wind::AbstractWind, direction, fields, i, j)
    x, y = cell_center(i, j, fields.grid)
    t = fields.clock.time
    return wind_speed(wind, x, y, t), wind_angle(wind, x, y, t)
end

@inline charnock_roughness(s::PressureCorrelationInput, u★) = s.charnock_parameter * u★^2 / s.gravitational_acceleration

# Growth rate S / N for wavenumber κ and direction φ, given the friction velocity u★,
# the roughness length z₀, and the wind direction φʷ
@inline function pressure_correlation_growth_rate(s::PressureCorrelationInput, κ, φ, u★, z₀, φʷ)
    g = s.gravitational_acceleration
    ϰ = s.von_karman_constant
    σ = sqrt(g * κ)
    c = σ / κ
    cosθ = cos(φ - φʷ)
    inverse_wave_age = u★ / c + s.wave_age_shift
    Z = log(max(κ * z₀, floatmin(κ))) + ϰ / (inverse_wave_age * cosθ)

    rate = s.air_density / s.water_density * (s.growth_parameter / ϰ^2) *
           exp(Z) * Z^4 * inverse_wave_age^2 * cosθ^s.spreading_power * σ

    growing = (κ > 0) & (u★ > 0) & (z₀ > 0) & (cosθ > 0) & (Z < 0)
    return ifelse(growing, rate, zero(rate))
end

#####
##### Friction velocity and roughness length
#####

source_state(::PressureCorrelationInput, grid, spectral_grid, FT) = nothing

# The wave-supported stress is integrated over each direction in parallel, and then summed over directions.
# The growth rate of each cell is stored for the source term, and the wavenumber magnitude κ, direction φ,
# cos φ, and sin φ of each spectral cell are tabulated on the architecture of the model.
function source_state(::PressureCorrelationInput{<:WaveSupportedRoughness}, grid, spectral_grid, FT)
    arch = architecture(grid)
    friction_velocity = zeroth_moment_state(grid)
    Nx, Ny, _ = size(grid)
    Nξ, Nη = coordinate_size(spectral_grid)
    directional_wave_stress = zeros(arch, FT, Nx, Ny, Nη, 2)
    growth_rate = zeros(arch, FT, Nx, Ny, Nξ, Nη)
    directions = (κ = zeros(arch, FT, Nξ, Nη), φ = zeros(arch, FT, Nξ, Nη),
                  cosφ = zeros(arch, FT, Nξ, Nη), sinφ = zeros(arch, FT, Nξ, Nη))
    launch!(arch, grid, (Nξ, Nη), _compute_wave_directions!, directions, spectral_grid)
    return (; friction_velocity, roughness_length = similar(friction_velocity),
              wave_stress = zeroth_moment_state(grid), directional_wave_stress, growth_rate, directions)
end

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

function compute_source_state!(state, s::PressureCorrelationInput{<:WaveSupportedRoughness}, fields)
    grid = fields.grid
    arch = architecture(grid)
    launch!(arch, grid, size(state.friction_velocity), _compute_wave_supported_roughness!,
            state.friction_velocity, state.roughness_length, state.wave_stress, s, fields)
    launch!(arch, grid, size(state.directional_wave_stress)[1:3], _compute_directional_wave_stress!,
            state.directional_wave_stress, state.growth_rate, state.friction_velocity, state.roughness_length,
            state.directions, s, fields)
    launch!(arch, grid, size(state.wave_stress), _compute_kinematic_wave_stress!,
            state.wave_stress, state.directional_wave_stress, s, fields)
    return nothing
end

"""
    friction_velocity_and_roughness(s::PressureCorrelationInput, U₁₀, τʷ)

Return the friction velocity and roughness length for the 10-meter wind speed `U₁₀` and
the kinematic wave-supported stress `τʷ`.
"""
@inline function friction_velocity_and_roughness(s::PressureCorrelationInput{<:BulkWindDrag}, U₁₀, τʷ)
    u★ = friction_velocity(s.drag, U₁₀)
    return u★, charnock_roughness(s, u★)
end

# Newton iterations for u★ - ϰ U₁₀ / log(z_r / z₀(u★)) = 0, following TABU_STRESS in WAVEWATCH III
@inline function friction_velocity_and_roughness(s::PressureCorrelationInput{<:WaveSupportedRoughness}, U₁₀, τʷ)
    r = s.drag
    FT = typeof(U₁₀)
    ϰ = s.von_karman_constant
    x = r.roughness_exponent
    ϵ = convert(FT, 1e-5)
    τʷ = clamp(τʷ, zero(FT), r.maximum_wave_stress)
    τ = max(convert(FT, 0.0012875) * U₁₀^2, τʷ + ϵ)

    for _ in 1:r.iterations
        fraction = τʷ / τ
        u★ = sqrt(τ)
        z₀ = charnock_roughness(s, u★) / (1 - fraction)^x
        logarithm = log(r.reference_height / z₀)
        F = u★ - ϰ * U₁₀ / logarithm
        ∂F = 1 - ϰ * U₁₀ / logarithm^2 * 2 / u★ * (1 - (x + 1) * fraction) / (1 - fraction)
        u★ = u★ - F / ∂F
        τ = max(u★^2, τʷ + ϵ)
    end

    u★ = sqrt(τ)
    z₀ = charnock_roughness(s, u★) / (1 - τʷ / τ)^x
    calm = U₁₀ <= 0
    return ifelse(calm, zero(FT), u★), ifelse(calm, zero(FT), z₀)
end

#####
##### The wave-supported stress (ρ_w / ρ_a) ∫∫ k S_in d²k along the wind
#####

# Components of the stress supported by the waves of the direction n, including the stress supported by the tail.
# The growth rate of each spectral cell is stored in `growth_rate`.
@inline function directional_wave_stress(s::PressureCorrelationInput, growth_rate, directions, N, spectral_grid,
                                         i, j, n, u★, z₀, φʷ)
    Nξ, _ = coordinate_size(spectral_grid)
    FT = eltype(N)
    τˣ = zero(FT)
    τʸ = zero(FT)

    @inbounds for m in 1:Nξ
        κ = directions.κ[m, n]
        rate = pressure_correlation_growth_rate(s, κ, directions.φ[m, n], u★, z₀, φʷ)
        growth_rate[i, j, m, n] = rate
        momentum_flux = κ * rate * max(N[i, j, m, n], zero(FT)) * spectral_cell_measure(spectral_grid, m, n)
        momentum_flux = ifelse(κ > 0, momentum_flux, zero(FT))
        τˣ += momentum_flux * directions.cosφ[m, n]
        τʸ += momentum_flux * directions.sinφ[m, n]
    end

    return add_tail_wave_stress(τˣ, τʸ, s, N, spectral_grid, i, j, n, u★, z₀, φʷ)
end

const number_of_stress_tail_frequencies = 48

@inline add_tail_wave_stress(τˣ, τʸ, s, N, spectral_grid, i, j, n, u★, z₀, φʷ) = τˣ, τʸ

# On frequency-direction grids, the stress supported by an f⁻⁵ tail of the variance spectrum above the grid,
# as in WAVEWATCH III. Deep-water action density then decays as f⁻⁹, and cell measures grow as f⁴.
@inline function add_tail_wave_stress(τˣ, τʸ, s, N, spectral_grid::FrequencyDirectionGrid, i, j, n, u★, z₀, φʷ)
    Nf, _ = coordinate_size(spectral_grid)
    FT = eltype(N)
    @inbounds r = spectral_grid.frequency[Nf] / spectral_grid.frequency[Nf - 1]

    @inbounds φ = spectral_grid.φ[n]
    cosφ = cos(φ)
    sinφ = sin(φ)

    @inbounds for q in 1:number_of_stress_tail_frequencies
        κ = spectral_grid.κ[Nf] * r^(2q)
        action = max(N[i, j, Nf, n], zero(FT)) * r^(-9q)
        measure = spectral_cell_measure(spectral_grid, Nf, n) * r^(4q)
        rate = pressure_correlation_growth_rate(s, κ, φ, u★, z₀, φʷ)
        momentum_flux = κ * rate * action * measure
        τˣ += momentum_flux * cosφ
        τʸ += momentum_flux * sinφ
    end

    return τˣ, τʸ
end

@kernel function _compute_wave_supported_roughness!(friction_velocity, roughness_length, wave_stress, s, fields)
    i, j = @index(Global, NTuple)
    U₁₀, _ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    @inbounds u★, z₀ = friction_velocity_and_roughness(s, U₁₀, wave_stress[i, j])

    @inbounds begin
        friction_velocity[i, j] = u★
        roughness_length[i, j] = z₀
    end
end

@kernel function _compute_directional_wave_stress!(τ, growth_rate, friction_velocity, roughness_length, directions,
                                                   s, fields)
    i, j, n = @index(Global, NTuple)
    _, φʷ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    @inbounds u★ = friction_velocity[i, j]
    @inbounds z₀ = roughness_length[i, j]
    τˣ, τʸ = directional_wave_stress(s, growth_rate, directions, fields.action, fields.spectral_grid,
                                     i, j, n, u★, z₀, φʷ)

    @inbounds begin
        τ[i, j, n, 1] = τˣ
        τ[i, j, n, 2] = τʸ
    end
end

# The component along the wind of the kinematic wave-supported stress
@kernel function _compute_kinematic_wave_stress!(wave_stress, τ, s, fields)
    i, j = @index(Global, NTuple)
    _, φʷ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    FT = eltype(wave_stress)
    τˣ = zero(FT)
    τʸ = zero(FT)

    @inbounds for n in 1:size(τ, 3)
        τˣ += τ[i, j, n, 1]
        τʸ += τ[i, j, n, 2]
    end

    τʷ = s.water_density / s.air_density * (τˣ * cos(φʷ) + τʸ * sin(φʷ))
    @inbounds wave_stress[i, j] = max(τʷ, zero(FT))
end

@inline function friction_velocity_and_roughness(s::PressureCorrelationInput, ::Nothing, fields, i, j)
    U₁₀, _ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    return friction_velocity_and_roughness(s, U₁₀, zero(U₁₀))
end

@inline friction_velocity_and_roughness(s::PressureCorrelationInput, state, fields, i, j) =
    @inbounds state.friction_velocity[i, j], state.roughness_length[i, j]

# With a sea-state-dependent roughness, the growth rate is computed along with the wave-supported stress
@inline function source_split(s::PressureCorrelationInput{<:WaveSupportedRoughness}, state::NamedTuple, fields, i, j, m, n)
    @inbounds rate = state.growth_rate[i, j, m, n]
    return @inbounds growth_split(rate, fields.action[i, j, m, n])
end

@inline function source_split(s::PressureCorrelationInput, state, fields, i, j, m, n)
    u★, z₀ = friction_velocity_and_roughness(s, state, fields, i, j)
    _, φʷ = wind_speed_and_direction(s.wind, s.direction, fields, i, j)
    kx, ky = k_components(fields.spectral_grid, m, n)
    rate = pressure_correlation_growth_rate(s, hypot(kx, ky), atan(ky, kx), u★, z₀, φʷ)
    return @inbounds growth_split(rate, fields.action[i, j, m, n])
end
