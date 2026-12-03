#####
##### Diagnostics are `KernelFunctionOperation`s on the physical grid whose kernel function
##### reduces the spectrum at each horizontal location. They are wrapped in a `Field` on the
##### surface slab `k = Nz`, so that they can be recomputed with `compute!`, combined with
##### other Oceananigans operations, and passed to output writers.
#####

surface_field(operation, grid) = Field(operation; indices=surface_indices(grid))

function spectral_reduction(reduction, N::ProductField)
    operation = KernelFunctionOperation{Center, Center, Center}(reduction, N.grid)
    return surface_field(operation, N.grid)
end

@inline function weighted_spectral_sum(i, j, data, weights)
    Nξ, Nη = size(weights)
    total = zero(eltype(data))
    @inbounds for n in 1:Nη, m in 1:Nξ
        total += data[i, j, 1, m, n] * weights[m, n]
    end
    return total
end

"""
    SpectralSum(data, weights)

Kernel function that returns ``∑ₘₙ N[i, j, m, n] w[m, n]``.
"""
struct SpectralSum{D, W}
    data :: D
    weights :: W
end

Adapt.adapt_structure(to, s::SpectralSum) = SpectralSum(adapt(to, s.data), adapt(to, s.weights))

@inline (s::SpectralSum)(i, j, k, grid) = weighted_spectral_sum(i, j, s.data, s.weights)

spectral_sum(N::ProductField, weights) = spectral_reduction(SpectralSum(N.data, weights), N)

"""
    SpectralRatio(data, numerator_weights, denominator_weights, fallback)

Kernel function that returns ``∑ N w₁ / ∑ N w₂``, or `fallback` where the denominator vanishes.
"""
struct SpectralRatio{D, W1, W2, FT}
    data :: D
    numerator_weights :: W1
    denominator_weights :: W2
    fallback :: FT
end

Adapt.adapt_structure(to, s::SpectralRatio) =
    SpectralRatio(adapt(to, s.data), adapt(to, s.numerator_weights), adapt(to, s.denominator_weights), s.fallback)

@inline function (s::SpectralRatio)(i, j, k, grid)
    numerator = weighted_spectral_sum(i, j, s.data, s.numerator_weights)
    denominator = weighted_spectral_sum(i, j, s.data, s.denominator_weights)
    return ifelse(iszero(denominator), s.fallback, numerator / denominator)
end

spectral_ratio(N::ProductField, numerator_weights, denominator_weights, fallback=zero(eltype(N))) =
    spectral_reduction(SpectralRatio(N.data, numerator_weights, denominator_weights, convert(eltype(N), fallback)), N)

"""
    SpectralDirection(data, x_weights, y_weights, component)

Kernel function for the direction of the vector ``(∑ N wˣ, ∑ N wʸ)``: its angle if
`component == 0`, and the `x` or `y` component of its unit vector if `component` is 1 or 2.
"""
struct SpectralDirection{D, W}
    data :: D
    x_weights :: W
    y_weights :: W
    component :: Int
end

Adapt.adapt_structure(to, s::SpectralDirection) =
    SpectralDirection(adapt(to, s.data), adapt(to, s.x_weights), adapt(to, s.y_weights), s.component)

@inline function (s::SpectralDirection)(i, j, k, grid)
    x = weighted_spectral_sum(i, j, s.data, s.x_weights)
    y = weighted_spectral_sum(i, j, s.data, s.y_weights)
    magnitude = hypot(x, y)
    selected = ifelse(s.component == 1, x, y)
    unit_component = ifelse(iszero(magnitude), zero(x), selected / magnitude)
    return ifelse(s.component == 0, atan(y, x), unit_component)
end

"""
    SpectralAreaIntegrand(data, weights)

Kernel function that returns ``Δx Δy ∑ₘₙ N[i, j, m, n] w[m, n]``, whose horizontal
sum is an integral over both physical and spectral space.
"""
struct SpectralAreaIntegrand{D, W}
    data :: D
    weights :: W
end

Adapt.adapt_structure(to, s::SpectralAreaIntegrand) = SpectralAreaIntegrand(adapt(to, s.data), adapt(to, s.weights))

@inline (s::SpectralAreaIntegrand)(i, j, k, grid) =
    weighted_spectral_sum(i, j, s.data, s.weights) * Δxᶜᶜᶜ(i, j, k, grid) * Δyᶜᶜᶜ(i, j, k, grid)

spectral_area_integral(N::ProductField, weights) =
    sum(spectral_reduction(SpectralAreaIntegrand(N.data, weights), N))
