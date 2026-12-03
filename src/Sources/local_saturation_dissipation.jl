"""
    LocalSaturationDissipation(; coefficient = -2.2e-5,
                                 saturation_threshold = 9e-4,
                                 power = 2,
                                 frequency_power = 1,
                                 gravitational_acceleration = 9.81)

Whitecapping that acts where the local saturation ``B = κ⁴ Ψ = κ⁴ σ N / g``, with ``Ψ`` the wavenumber
spectrum of surface elevation variance, exceeds `saturation_threshold` ``B_r``,

```math
S = C σ^q \\max(B / B_r - 1, 0)^p N ,
```

with a negative `coefficient` ``C``. This is the isotropic part of the saturation-based
dissipation of Ardhuin et al. (2010), without the directional integration of the saturation,
cumulative breaking, or swell dissipation.
"""
struct LocalSaturationDissipation{FT} <: AbstractSourceTerm
    coefficient :: FT
    saturation_threshold :: FT
    power :: FT
    frequency_power :: FT
    gravitational_acceleration :: FT
end

function LocalSaturationDissipation(; coefficient = -2.2e-5,
                                      saturation_threshold = 9e-4,
                                      power = 2,
                                      frequency_power = 1,
                                      gravitational_acceleration = default_gravitational_acceleration)
    validate_positive(; saturation_threshold, gravitational_acceleration)
    parameters = promote(float(coefficient), float(saturation_threshold), float(power),
                         float(frequency_power), float(gravitational_acceleration))
    return LocalSaturationDissipation(parameters...)
end

const maximum_saturation_excess = 1e6

@inline function source_split(s::LocalSaturationDissipation, state, fields, i, j, m, n)
    @inbounds Nᵢⱼ = fields.action[i, j, m, n]
    κ = radial_wavenumber(fields.spectral_grid, m, n)
    σ = sqrt(s.gravitational_acceleration * κ)
    saturation = κ^4 * σ * Nᵢⱼ / s.gravitational_acceleration
    excess = max(saturation / s.saturation_threshold - 1, zero(saturation))
    excess = min(excess, convert(typeof(excess), maximum_saturation_excess))
    rate = -s.coefficient * σ^s.frequency_power * excess^s.power
    rate = ifelse((Nᵢⱼ > 0) & (κ > 0), rate, zero(rate))
    return damping_split(rate, Nᵢⱼ)
end
