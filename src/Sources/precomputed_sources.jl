"""
    PrecomputedSources(; wind_input = nothing,
                         dissipation = nothing,
                         nonlinear = nothing,
                         limiter = default_limiter(wind_input),
                         high_frequency_tail = default_high_frequency_tail(wind_input))

A package of wind input, dissipation, and nonlinear transfer. Compared to a [`SourceTermSet`](@ref),
`PrecomputedSources` additionally

- limits the wave-supported stress of [`PressureCorrelationInput`](@ref): before each tendency evaluation the
  stress that the wind input exerts on the waves is integrated over the spectrum, and the wind input is reduced
  where it exceeds a fraction of the total wind stress;
- limits the net source term with a [`SourceLimiter`](@ref);
- and imposes a diagnostic [`HighFrequencyTail`](@ref) after every time step.

The limiter and the tail require a [`PressureCorrelationInput`](@ref), which provides the friction velocity,
and a `FrequencyDirectionGrid`. They are used by default with a `PressureCorrelationInput`, and can be
turned off with `limiter = nothing` and `high_frequency_tail = nothing`.
"""
struct PrecomputedSources{W, D, N, L, T} <: AbstractSourceTerm
    wind_input :: W
    dissipation :: D
    nonlinear :: N
    limiter :: L
    high_frequency_tail :: T
end

default_limiter(wind_input) = nothing
default_limiter(::PressureCorrelationInput) = SourceLimiter()
default_high_frequency_tail(wind_input) = nothing
default_high_frequency_tail(::PressureCorrelationInput) = HighFrequencyTail()

function PrecomputedSources(; wind_input = nothing,
                              dissipation = nothing,
                              nonlinear = nothing,
                              limiter = default_limiter(wind_input),
                              high_frequency_tail = default_high_frequency_tail(wind_input))

    isnothing(limiter) && isnothing(high_frequency_tail) || wind_input isa PressureCorrelationInput ||
        throw(ArgumentError("the limiter and the high-frequency tail require a PressureCorrelationInput"))

    return PrecomputedSources(wind_input, dissipation, nonlinear, limiter, high_frequency_tail)
end

with_float_type(FT, s::PrecomputedSources) =
    PrecomputedSources(with_float_type(FT, s.wind_input), with_float_type(FT, s.dissipation),
                       with_float_type(FT, s.nonlinear), with_float_type(FT, s.limiter),
                       with_float_type(FT, s.high_frequency_tail))

wind_input_state(source::PressureCorrelationInput, grid, spectral_grid, FT) = wave_stress_cap(source, grid)
wind_input_state(source, grid, spectral_grid, FT) = source_state(source, grid, spectral_grid, FT)

uses_column_scales(s::PrecomputedSources) = !(isnothing(s.limiter) && isnothing(s.high_frequency_tail))

function column_scales_state(s::PrecomputedSources, grid, spectral_grid)
    uses_column_scales(s) || return nothing
    spectral_grid isa FrequencyDirectionGrid ||
        throw(ArgumentError("the limiter and the high-frequency tail require a FrequencyDirectionGrid"))
    return column_scales_state(grid)
end

source_state(s::PrecomputedSources, grid, spectral_grid, FT) =
    (wind_input = wind_input_state(s.wind_input, grid, spectral_grid, FT),
     dissipation = source_state(s.dissipation, grid, spectral_grid, FT),
     nonlinear = source_state(s.nonlinear, grid, spectral_grid, FT),
     column_scales = column_scales_state(s, grid, spectral_grid))

function compute_source_state!(state, s::PrecomputedSources, fields)
    compute_source_state!(state.wind_input, s.wind_input, fields)
    compute_source_state!(state.dissipation, s.dissipation, fields)
    compute_source_state!(state.nonlinear, s.nonlinear, fields)
    isnothing(state.column_scales) || compute_column_scales!(state.column_scales, s.wind_input, fields)
    return nothing
end

@inline function source_split(s::PrecomputedSources, state, fields, i, j, m, n)
    wind_production, wind_damping = source_split(s.wind_input, state.wind_input, fields, i, j, m, n)
    dissipation_production, dissipation_damping = source_split(s.dissipation, state.dissipation, fields, i, j, m, n)
    nonlinear_production, nonlinear_damping = source_split(s.nonlinear, state.nonlinear, fields, i, j, m, n)
    production = wind_production + dissipation_production + nonlinear_production
    damping = wind_damping + dissipation_damping + nonlinear_damping
    return limit_source_split(s.limiter, state.column_scales, source_gravitational_acceleration(s),
                              fields, i, j, m, n, production, damping)
end

@inline source_gravitational_acceleration(s::PrecomputedSources) = source_gravitational_acceleration(s.wind_input)
@inline source_gravitational_acceleration(s::PressureCorrelationInput) = s.gravitational_acceleration
@inline source_gravitational_acceleration(s) = nothing

"""
    apply_source_constraints!(sources, state, fields)

Impose constraints on the wave action after a time step, such as the [`HighFrequencyTail`](@ref)
of [`PrecomputedSources`](@ref).
"""
apply_source_constraints!(sources, state, fields) = nothing

apply_source_constraints!(s::PrecomputedSources, state, fields) =
    apply_high_frequency_tail!(s.high_frequency_tail, state.column_scales, source_gravitational_acceleration(s), fields)
