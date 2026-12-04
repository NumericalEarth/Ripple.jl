"""
    PrecomputedSources(; wind_input=nothing, dissipation=nothing, nonlinear=nothing)

A package of wind input, dissipation, and nonlinear transfer. Compared to a [`SourceTermSet`](@ref),
`PrecomputedSources` additionally limits the wave-supported stress of [`PressureCorrelationInput`](@ref):
before each tendency evaluation the stress that the wind input exerts on the waves is integrated over the
spectrum, and the wind input is reduced where it exceeds a fraction of the total wind stress.
"""
struct PrecomputedSources{W, D, N} <: AbstractSourceTerm
    wind_input :: W
    dissipation :: D
    nonlinear :: N
end

PrecomputedSources(; wind_input=nothing, dissipation=nothing, nonlinear=nothing) =
    PrecomputedSources(wind_input, dissipation, nonlinear)

with_float_type(FT, s::PrecomputedSources) =
    PrecomputedSources(with_float_type(FT, s.wind_input), with_float_type(FT, s.dissipation), with_float_type(FT, s.nonlinear))

wind_input_state(source::PressureCorrelationInput, grid, spectral_grid, FT) = wave_stress_cap(source, grid, spectral_grid, FT)
wind_input_state(source, grid, spectral_grid, FT) = source_state(source, grid, spectral_grid, FT)

source_state(s::PrecomputedSources, grid, spectral_grid, FT) =
    (wind_input = wind_input_state(s.wind_input, grid, spectral_grid, FT),
     dissipation = source_state(s.dissipation, grid, spectral_grid, FT),
     nonlinear = source_state(s.nonlinear, grid, spectral_grid, FT))

function compute_source_state!(state, s::PrecomputedSources, fields)
    compute_source_state!(state.wind_input, s.wind_input, fields)
    compute_source_state!(state.dissipation, s.dissipation, fields)
    compute_source_state!(state.nonlinear, s.nonlinear, fields)
    return nothing
end

@inline function source_split(s::PrecomputedSources, state, fields, i, j, m, n)
    wind_production, wind_damping = source_split(s.wind_input, state.wind_input, fields, i, j, m, n)
    dissipation_production, dissipation_damping = source_split(s.dissipation, state.dissipation, fields, i, j, m, n)
    nonlinear_production, nonlinear_damping = source_split(s.nonlinear, state.nonlinear, fields, i, j, m, n)
    return wind_production + dissipation_production + nonlinear_production,
           wind_damping + dissipation_damping + nonlinear_damping
end
