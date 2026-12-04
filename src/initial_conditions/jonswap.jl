"""
    JONSWAPSpectrum(; Hs=2, Tp=8, direction=0, spread=0.35, gamma=3.3, gravitational_acceleration=9.81)

The wave action density of a JONSWAP spectrum (Hasselmann et al. 1973) with significant wave height `Hs`,
peak period `Tp`, and peak enhancement `gamma`, in deep water. The directional distribution is Gaussian with
standard deviation `spread` (in radians) about `direction`.

The frequency spectrum of surface elevation variance is

```math
S(f) = β H_s² T_p^{-4} f^{-5} \\exp \\left [ -\\tfrac{5}{4} (T_p f)^{-4} \\right ] γ^{\\exp [ -(T_p f - 1)² / 2 w² ]} ,
```

with ``w = 0.07`` for ``f ≤ 1/T_p`` and ``w = 0.09`` otherwise. The normalization ``β(γ)`` is computed
by numerical integration so that ``4 \\sqrt{∫ S \\, df} = H_s``. The action density is ``N = g Ψ / σ``, where the wavenumber spectrum
``Ψ = S D \\, (∂f / ∂κ) / κ`` and ``D`` is the directional distribution.

`JONSWAPSpectrum`s are functions of `(x, y, kx, ky)` that can be passed to `set!`.
"""
struct JONSWAPSpectrum{FT}
    Hs :: FT
    Tp :: FT
    direction :: FT
    spread :: FT
    gamma :: FT
    gravitational_acceleration :: FT
    normalization :: FT
end

@inline function jonswap_shape(x, γ)
    width = ifelse(x <= 1, convert(typeof(x), 0.07), convert(typeof(x), 0.09))
    enhancement = exp(-(x - 1)^2 / (2 * width^2))
    return x^-5 * exp(-5 * x^-4 / 4) * γ^enhancement
end

# β such that ∫ β x⁻⁵ exp(-5/4 x⁻⁴) γ^r(x) dx = 1/16 in terms of x = Tp f, by the trapezoidal rule
function jonswap_normalization(γ)
    x = range(0.2, 50, length=200001)
    values = jonswap_shape.(Float64.(x), Float64(γ))
    integral = step(x) * (sum(values) - (first(values) + last(values)) / 2)
    return 1 / (16 * integral)
end

function JONSWAPSpectrum(; Hs=2, Tp=8, direction=0, spread=0.35, gamma=3.3,
                           gravitational_acceleration=default_gravitational_acceleration)
    Hs >= 0 || throw(ArgumentError("Hs must be nonnegative"))
    validate_positive(; Tp, spread, gamma, gravitational_acceleration)
    parameters = promote(float(Hs), float(Tp), float(direction), float(spread), float(gamma),
                         float(gravitational_acceleration), jonswap_normalization(gamma))
    return JONSWAPSpectrum(parameters...)
end

function (s::JONSWAPSpectrum)(x, y, kx, ky)
    g = s.gravitational_acceleration
    γ = s.gamma
    κ = hypot(kx, ky)
    κ == 0 && return zero(κ)

    σ = sqrt(g * κ)
    f = σ / 2π
    frequency_spectrum = s.normalization * s.Hs^2 * s.Tp * jonswap_shape(f * s.Tp, γ)

    φ = atan(ky, kx)
    Δφ = atan(sin(φ - s.direction), cos(φ - s.direction))
    directional_distribution = exp(-(Δφ / s.spread)^2 / 2) / (sqrt(2π) * s.spread)

    ∂f_∂κ = g / (4π * σ)
    wavenumber_spectrum = frequency_spectrum * directional_distribution * ∂f_∂κ / κ

    return g * wavenumber_spectrum / σ
end
