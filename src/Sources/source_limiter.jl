#####
##### Limits on the source terms, and the diagnostic high-frequency tail, used by `PrecomputedSources`.
##### Both depend on the friction velocity u★ and on the mean frequency f̄ = ∫E f / ∫E of each column.
#####

"""
    SourceLimiter(; coefficient=5e-7)

Limit on the net source term of the variance spectrum ``E(f, φ)`` in the form of Hersbach and Janssen (1999),
as implemented in WAVEWATCH III and WWM,

```math
|S_E| ≤ C g u_★ f̄ f^{-4} ,
```

where ``C`` is the `coefficient`, ``u_★`` is the friction velocity and ``f̄ = ∫E f \\, df dφ / ∫ E \\, df dφ``
is the mean frequency, as in WAVEWATCH III with `ST3`. The limit on the change over a time step ``Δt`` is ``C g u_★ f̄ f^{-4} Δt``,
so the limiter does not depend on the time step. Production in excess of the limit is reduced to it, and
damping in excess of the limit is replaced by an implicit damping rate that removes at most the limit.
"""
struct SourceLimiter{FT}
    coefficient :: FT
end

SourceLimiter(; coefficient=5e-7) = SourceLimiter(float(coefficient))

with_float_type(FT, l::SourceLimiter) = SourceLimiter(convert(FT, l.coefficient))

"""
    HighFrequencyTail(; exponent=5, mean_frequency_factor=2.5, wind_frequency_factor=4/28)

Diagnostic high-frequency tail of the variance spectrum, ``E ∝ f^{-p}`` with ``p`` the `exponent`, imposed after
every time step above the frequency

```math
f_t = \\max \\left ( a f̄, \\, \\frac{b g}{2π u_★} \\right ) ,
```

where ``a`` is the `mean_frequency_factor`, ``b`` is the `wind_frequency_factor`, and ``f̄`` is the mean
frequency (see [`SourceLimiter`](@ref)). The defaults are those of WAVEWATCH III with the source terms of
WAM cycle 4 (`ST3`): ``a = 2.5`` and ``b = 4 / 28``.
"""
struct HighFrequencyTail{FT}
    exponent :: FT
    mean_frequency_factor :: FT
    wind_frequency_factor :: FT
end

function HighFrequencyTail(; exponent=5, mean_frequency_factor=2.5, wind_frequency_factor=4/28)
    validate_positive(; mean_frequency_factor)
    validate_nonnegative(; wind_frequency_factor)
    return HighFrequencyTail(promote(float(exponent), float(mean_frequency_factor), float(wind_frequency_factor))...)
end

with_float_type(FT, t::HighFrequencyTail) =
    HighFrequencyTail(convert(FT, t.exponent), convert(FT, t.mean_frequency_factor), convert(FT, t.wind_frequency_factor))

#####
##### Column state: friction velocity and mean frequency
#####

column_scales_state(grid) = (friction_velocity = zeroth_moment_state(grid), mean_frequency = zeroth_moment_state(grid))

function compute_column_scales!(scales, wind_input, fields)
    grid = fields.grid
    launch!(architecture(grid), grid, size(scales.friction_velocity), _compute_column_scales!,
            scales.friction_velocity, scales.mean_frequency, wind_input, fields)
    return nothing
end

@kernel function _compute_column_scales!(u★, f̄, wind_input, fields)
    i, j = @index(Global, NTuple)
    N = fields.action
    spectral_grid = fields.spectral_grid
    Nf, Nφ = coordinate_size(spectral_grid)
    FT = eltype(N)
    g = wind_input.gravitational_acceleration

    # The variance in a cell is σ N / g times its measure
    ∫E = zero(FT)
    ∫Ef = zero(FT)
    @inbounds for n in 1:Nφ, m in 1:Nf
        f = spectral_grid.frequency[m]
        E = 2 * convert(FT, π) * f * max(N[i, j, m, n], zero(FT)) * spectral_cell_measure(spectral_grid, m, n) / g
        ∫E += E
        ∫Ef += E * f
    end

    U₁₀, _ = wind_speed_and_direction(wind_input.wind, wind_input.direction, fields, i, j)
    @inbounds u★[i, j] = friction_velocity(wind_input.drag, U₁₀)
    @inbounds f̄[i, j] = ifelse(∫E > 0, ∫Ef / max(∫E, eps(FT)), zero(FT))
end

#####
##### Limiting the source term
#####

@inline limit_source_split(::Nothing, scales, g, fields, i, j, m, n, production, damping) = (production, damping)

@inline function limit_source_split(limiter::SourceLimiter, scales, g, fields, i, j, m, n, production, damping)
    FT = typeof(production)
    grid = fields.spectral_grid
    @inbounds begin
        Nᵢⱼ = fields.action[i, j, m, n]
        u★ = scales.friction_velocity[i, j]
        f̄ = scales.mean_frequency[i, j]
        f = grid.frequency[m]
    end

    # The bound on the source of E(f, φ), converted to a bound on the source of action density
    bound = limiter.coefficient * g * u★ * f̄ / f^4 / energy_per_action(grid, m, g)
    net = production - damping * Nᵢⱼ

    limited_production = ifelse(net > bound, bound, production)
    limited_damping = ifelse(net > bound, zero(FT), damping)
    limited_production = ifelse(net < -bound, zero(FT), limited_production)
    limited_damping = ifelse(net < -bound, bound / max(Nᵢⱼ, eps(FT)), limited_damping)

    return limited_production, limited_damping
end

#####
##### Imposing the tail
#####

apply_high_frequency_tail!(::Nothing, scales, g, fields) = nothing

function apply_high_frequency_tail!(tail::HighFrequencyTail, scales, g, fields)
    grid = fields.grid
    Nx, Ny, _ = size(grid)
    _, Nφ = coordinate_size(fields.spectral_grid)
    launch!(architecture(grid), grid, (Nx, Ny, Nφ), _apply_high_frequency_tail!, fields.action.data, tail, scales, g, fields.spectral_grid)
    return nothing
end

@kernel function _apply_high_frequency_tail!(N, tail, scales, g, spectral_grid)
    i, j, n = @index(Global, NTuple)
    Nf, _ = coordinate_size(spectral_grid)
    FT = eltype(N)

    @inbounds begin
        u★ = scales.friction_velocity[i, j]
        f̄ = scales.mean_frequency[i, j]
    end

    wind_frequency = tail.wind_frequency_factor * g / (2 * convert(FT, π) * max(u★, eps(FT)))
    tail_frequency = max(tail.mean_frequency_factor * f̄, wind_frequency)

    @inbounds for m in 2:Nf
        f⁻ = spectral_grid.frequency[m - 1]
        f = spectral_grid.frequency[m]
        E⁻ = energy_per_action(spectral_grid, m - 1, g) * N[i, j, 1, m - 1, n]
        Nᵗ = E⁻ * (f / f⁻)^(-tail.exponent) / energy_per_action(spectral_grid, m, g)
        in_tail = (f > tail_frequency) & (f̄ > 0)
        N[i, j, 1, m, n] = ifelse(in_tail, Nᵗ, N[i, j, 1, m, n])
    end
end
