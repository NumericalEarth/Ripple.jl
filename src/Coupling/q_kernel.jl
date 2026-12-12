"""
    QKernel([FT=Float64]; small_μ=1e-6)

The vertical weighting kernel of Vanneste and Young (2026),

```math
Q(z, κ) = \\frac{2 κ \\cosh(2 κ (z + d))}{\\sinh(2 κ d)} ,
```

which projects the Lagrangian-mean velocity onto the Doppler velocity seen by waves with wavenumber ``κ``
in water of depth ``d``, and which distributes pseudomomentum over depth. ``Q`` integrates to one over ``-d ≤ z ≤ 0``.
The long-wave limit ``Q → 1 / d`` is used where ``μ = κ d`` is smaller than `small_μ`.
"""
struct QKernel{FT}
    small_μ :: FT
end

QKernel(FT::DataType=Oceananigans.defaults.FloatType; small_μ=1e-6) = QKernel{FT}(convert(FT, small_μ))

@inline regularized_μ(μ, small_μ) = ifelse(abs(μ) < small_μ, small_μ, μ)

"""
    q_value(kernel::QKernel, κ, z, depth)

Return ``Q(z, κ)`` for water of `depth`.
"""
@inline function q_value(kernel::QKernel, κ, z, depth)
    μ = regularized_μ(κ * depth, kernel.small_μ)
    s = (z + depth) / depth
    b = 2μ
    a = b * s
    ratio = (exp(a - b) + exp(-a - b)) / (1 - exp(-2b))
    return ifelse(abs(κ * depth) < kernel.small_μ, 1 / depth, 2μ / depth * ratio)
end

# The cumulative integral of Q from the bottom, z = -depth, up to z.
@inline function q_cumulative_integral(kernel::QKernel, κ, z, depth)
    μ = regularized_μ(κ * depth, kernel.small_μ)
    s = clamp((z + depth) / depth, zero(depth), one(depth))
    b = 2μ
    a = b * s
    finite_depth = (exp(a - b) - exp(-a - b)) / (1 - exp(-2b))
    return ifelse(abs(κ * depth) < kernel.small_μ, s, finite_depth)
end

"""
    q_cell_integral(kernel::QKernel, κ, z₁, z₂, depth)

Return the exact integral of ``Q(z, κ)`` between `z₁` and `z₂`, clipped to the water column ``-depth ≤ z ≤ 0``.
"""
@inline function q_cell_integral(kernel::QKernel, κ, z₁, z₂, depth)
    z⁻ = min(z₁, z₂)
    z⁺ = max(z₁, z₂)
    return q_cumulative_integral(kernel, κ, z⁺, depth) - q_cumulative_integral(kernel, κ, z⁻, depth)
end

@inline function q_cumulative_integral_κ_derivative(kernel::QKernel, κ, z, depth)
    μ₀ = κ * depth
    μ = regularized_μ(μ₀, kernel.small_μ)
    s = clamp((z + depth) / depth, zero(depth), one(depth))
    long_wave = depth * (4 * μ₀ * s * (s^2 - 1) / 3)

    a = exp(-2μ * (1 - s))
    b = exp(-2μ * (1 + s))
    e = exp(-4μ)
    numerator = a - b
    denominator = 1 - e
    ∂μ_numerator = -2 * (1 - s) * a + 2 * (1 + s) * b
    ∂μ_denominator = 4e
    finite_depth = depth * (∂μ_numerator * denominator - numerator * ∂μ_denominator) / denominator^2

    return ifelse(abs(μ₀) < kernel.small_μ, long_wave, finite_depth)
end

"""
    q_cell_integral_κ_derivative(kernel::QKernel, κ, z₁, z₂, depth)

Return the derivative with respect to ``κ`` of [`q_cell_integral`](@ref).
"""
@inline function q_cell_integral_κ_derivative(kernel::QKernel, κ, z₁, z₂, depth)
    z⁻ = min(z₁, z₂)
    z⁺ = max(z₁, z₂)
    return q_cumulative_integral_κ_derivative(kernel, κ, z⁺, depth) -
           q_cumulative_integral_κ_derivative(kernel, κ, z⁻, depth)
end
