"""
    MeanSpectrumWhitecapping(; coefficient = -2.1,
                               linear_weight = 0.4,
                               quadratic_weight = 0.6,
                               mean_power = 0.5,
                               gravitational_acceleration = 9.81)

Whitecapping in terms of the mean steepness of the spectrum, following Komen et al. (1984) and WAM cycle 4,

```math
S = C \\, ᾱ² \\, σ̄ \\left [ δ₁ \\frac{κ}{κ̄} + δ₂ \\left ( \\frac{κ}{κ̄} \\right )^2 \\right ] N ,
```

with a negative `coefficient` ``C``, mean steepness ``ᾱ = E κ̄²``, surface elevation variance
``E = ∫∫ Ψ \\, d²k`` with ``Ψ = σ N / g``, and the variance-weighted mean wavenumber and frequency

```math
κ̄ = \\left ( \\frac{∫∫ κ^p Ψ \\, d²k}{E} \\right )^{1/p}
\\qquad \\text{and} \\qquad
σ̄ = \\left ( \\frac{∫∫ σ^{2p} Ψ \\, d²k}{E} \\right )^{1/2p} ,
```

where ``p`` is `mean_power`, and ``δ₁``, ``δ₂`` are `linear_weight` and `quadratic_weight`.
As in WAVEWATCH III (`ST3`), the mean frequency is weighted by ``σ^{2p}``, which is ``κ^p`` in deep water.
The defaults are those of Bidlot et al. (2005), used by ECMWF and by WAVEWATCH III with `ST3`.
"""
struct MeanSpectrumWhitecapping{FT} <: AbstractSourceTerm
    coefficient :: FT
    linear_weight :: FT
    quadratic_weight :: FT
    mean_power :: FT
    gravitational_acceleration :: FT
end

function MeanSpectrumWhitecapping(; coefficient = -2.1,
                                    linear_weight = 0.4,
                                    quadratic_weight = 0.6,
                                    mean_power = 0.5,
                                    gravitational_acceleration = default_gravitational_acceleration)
    validate_positive(; mean_power, gravitational_acceleration)
    parameters = promote(float(coefficient), float(linear_weight), float(quadratic_weight),
                         float(mean_power), float(gravitational_acceleration))
    return MeanSpectrumWhitecapping(parameters...)
end

function source_state(::MeanSpectrumWhitecapping, grid, spectral_grid, FT)
    variance = zeroth_moment_state(grid)
    return (; variance, κ̄ = similar(variance), σ̄ = similar(variance))
end

function compute_source_state!(state, s::MeanSpectrumWhitecapping, fields)
    grid = fields.grid
    launch!(architecture(grid), grid, size(state.variance), _compute_mean_spectrum!,
            state.variance, state.κ̄, state.σ̄, fields.action.data, fields.spectral_grid,
            s.mean_power, s.gravitational_acceleration)
    return nothing
end

@kernel function _compute_mean_spectrum!(variance, κ̄, σ̄, N, spectral_grid, p, g)
    i, j = @index(Global, NTuple)
    Nξ, Nη = coordinate_size(spectral_grid)
    FT = eltype(N)
    ∫Ψ = zero(FT)
    ∫κᵖΨ = zero(FT)
    ∫σᵖΨ = zero(FT)

    @inbounds for n in 1:Nη, m in 1:Nξ
        κ = radial_wavenumber(spectral_grid, m, n)
        weight = spectral_cell_measure(spectral_grid, m, n)
        σ = sqrt(g * κ)
        contribution = σ * max(N[i, j, 1, m, n], zero(FT)) * weight / g
        contribution = ifelse(κ > 0, contribution, zero(FT))
        ∫Ψ += contribution
        ∫κᵖΨ += contribution * κ^p
        ∫σᵖΨ += contribution * σ^(2p)
    end

    @inbounds begin
        variance[i, j] = ∫Ψ
        κ̄[i, j] = ifelse(∫Ψ > 0, (∫κᵖΨ / ∫Ψ)^(1 / p), zero(FT))
        σ̄[i, j] = ifelse(∫Ψ > 0, (∫σᵖΨ / ∫Ψ)^(1 / 2p), zero(FT))
    end
end

@inline function source_split(s::MeanSpectrumWhitecapping, state, fields, i, j, m, n)
    @inbounds begin
        E = state.variance[i, j]
        κ̄ = state.κ̄[i, j]
        σ̄ = state.σ̄[i, j]
    end

    κ = radial_wavenumber(fields.spectral_grid, m, n)
    mean_steepness = E * κ̄^2
    ratio = κ / κ̄
    rate = -s.coefficient * mean_steepness^2 * σ̄ * (s.linear_weight * ratio + s.quadratic_weight * ratio^2)
    rate = ifelse((E > 0) & (κ̄ > 0) & (κ > 0), rate, zero(rate))
    return @inbounds damping_split(rate, fields.action[i, j, m, n])
end
