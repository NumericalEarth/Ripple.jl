"""
    SymmetricQuadruplet(; coefficient=2.78e7, frequency_offset=0.25, gravitational_acceleration=9.81)

The single quadruplet configuration of the discrete interaction approximation of Hasselmann et al. (1985):
two identical waves with frequency ``σ`` and direction ``φ`` interact with waves at

```math
σ_± = (1 ± λ) σ , \\qquad φ_± = φ ± Δφ_± ,
```

and with their mirror images across ``φ``. The `frequency_offset` ``λ`` determines the direction offsets
``Δφ_±`` through the resonance conditions for deep-water waves.
"""
struct SymmetricQuadruplet{FT}
    coefficient :: FT
    frequency_offset :: FT
    direction_offset_plus :: FT
    direction_offset_minus :: FT
    gravitational_acceleration :: FT
end

function SymmetricQuadruplet(; coefficient=2.78e7, frequency_offset=0.25,
                               gravitational_acceleration=default_gravitational_acceleration)
    0 < frequency_offset < 1 || throw(ArgumentError("frequency_offset must be between 0 and 1"))
    λ = frequency_offset
    a = (1 + λ)^2
    b = (1 - λ)^2
    direction_offset_plus = acos(clamp((a^2 - b^2 + 4) / 4a, -1, 1))
    direction_offset_minus = acos(clamp((b^2 - a^2 + 4) / 4b, -1, 1))
    parameters = promote(float(coefficient), float(frequency_offset), direction_offset_plus,
                         direction_offset_minus, float(gravitational_acceleration))
    return SymmetricQuadruplet(parameters...)
end

"""
    DiscreteInteractionApproximation(method=SymmetricQuadruplet())

Nonlinear transfer of wave action by resonant quadruplet interactions, computed with the discrete
interaction approximation of Hasselmann et al. (1985). For each of the two mirror-image quadruplets,
the transfer of the variance spectrum ``E(f, φ)`` is

```math
δS = C g^{-4} f^{11} \\left [ E² \\left ( \\frac{E_+}{(1 + λ)^4} + \\frac{E_-}{(1 - λ)^4} \\right )
                           - \\frac{2 E E_+ E_-}{(1 - λ²)^4} \\right ]
```

which is removed from the central wave, ``-2 δS``, and added to the two outer waves, ``+δS``.
``E_±`` are interpolated bilinearly from the four surrounding spectral cells, among which the gain is distributed.

Requires a `FrequencyDirectionGrid` with geometrically-spaced frequencies and uniformly-spaced directions.
"""
struct DiscreteInteractionApproximation{M} <: AbstractSourceTerm
    method :: M
end

DiscreteInteractionApproximation() = DiscreteInteractionApproximation(SymmetricQuadruplet())

with_float_type(FT, s::SymmetricQuadruplet) =
    SymmetricQuadruplet(ntuple(i -> convert(FT, getfield(s, i)), fieldcount(typeof(s)))...)

function source_state(::DiscreteInteractionApproximation, grid, spectral_grid, FT)
    spectral_grid isa FrequencyDirectionGrid ||
        throw(ArgumentError("DiscreteInteractionApproximation requires a FrequencyDirectionGrid"))

    frequency = Array(spectral_grid.frequency)
    ratios = frequency[2:end] ./ frequency[1:end-1]
    Δφ = diff(Array(spectral_grid.φ_faces))
    length(frequency) > 1 && all(isapprox(first(ratios)), ratios) && all(isapprox(first(Δφ)), Δφ) ||
        throw(ArgumentError("DiscreteInteractionApproximation requires geometrically-spaced frequencies " *
                            "and uniformly-spaced directions"))

    Nx, Ny, _ = size(grid)
    Nf, Nφ = coordinate_size(spectral_grid)
    return zeros(architecture(grid), FT, Nx, Ny, Nf, Nφ)
end

function compute_source_state!(transfer, s::DiscreteInteractionApproximation, fields)
    grid = fields.grid
    fill!(transfer, 0)
    launch!(architecture(grid), grid, size(transfer), _compute_quadruplet_transfer!,
            transfer, fields.action.data, fields.spectral_grid, s.method)
    return nothing
end

# The variance spectrum per frequency and direction is E(f, φ) = Ψ κ dκ/df with Ψ = σ N / g,
# so that E = (4π σ⁴ / g³) N in deep water, where κ = σ² / g.
@inline energy_per_action(σ, g) = 4 * convert(typeof(σ), π) * σ^4 / g^3

@inline deep_water_frequency(grid, m, g) = @inbounds sqrt(g * grid.κ[m])

"""
    bilinear_spectral_stencil(grid, σ, φ, g)

Return whether the angular frequency `σ` lies within the frequencies of `grid`, along with the indices
`(m₁, m₂, n₁, n₂)` of the four spectral cells that surround `(σ, φ)` and their bilinear weights.
"""
@inline function bilinear_spectral_stencil(grid, σ, φ, g)
    Nf, Nφ = coordinate_size(grid)
    FT = typeof(σ)
    σ₁ = deep_water_frequency(grid, 1, g)
    σ₂ = deep_water_frequency(grid, 2, g)
    σ_max = deep_water_frequency(grid, Nf, g)
    in_range = (σ >= σ₁) & (σ <= σ_max)
    σ = clamp(σ, σ₁, σ_max)

    fractional_m = 1 + log(σ / σ₁) / log(σ₂ / σ₁)
    m₁ = clamp(unsafe_trunc(Int, fractional_m), 1, Nf - 1)
    m₂ = m₁ + 1
    wᵐ = fractional_m - m₁

    @inbounds φ₁ = grid.φ[1]
    Δφ = 2 * convert(FT, π) / Nφ
    fractional_n = mod(φ - φ₁, 2 * convert(FT, π)) / Δφ
    whole_n = unsafe_trunc(Int, fractional_n)
    n₁ = mod(whole_n, Nφ) + 1
    n₂ = ifelse(n₁ == Nφ, 1, n₁ + 1)
    wⁿ = fractional_n - whole_n

    weights = ((1 - wᵐ) * (1 - wⁿ), wᵐ * (1 - wⁿ), (1 - wᵐ) * wⁿ, wᵐ * wⁿ)
    return in_range, (m₁, m₂, n₁, n₂), weights
end

@inline function interpolate_energy(N, i, j, grid, (m₁, m₂, n₁, n₂), (w₁₁, w₂₁, w₁₂, w₂₂), g)
    E₁ = energy_per_action(deep_water_frequency(grid, m₁, g), g)
    E₂ = energy_per_action(deep_water_frequency(grid, m₂, g), g)
    Z = zero(eltype(N))
    return @inbounds w₁₁ * E₁ * max(N[i, j, 1, m₁, n₁], Z) +
                     w₂₁ * E₂ * max(N[i, j, 1, m₂, n₁], Z) +
                     w₁₂ * E₁ * max(N[i, j, 1, m₁, n₂], Z) +
                     w₂₂ * E₂ * max(N[i, j, 1, m₂, n₂], Z)
end

@inline function distribute_transfer!(transfer, i, j, grid, (m₁, m₂, n₁, n₂), (w₁₁, w₂₁, w₁₂, w₂₂), δS, g)
    E₁ = energy_per_action(deep_water_frequency(grid, m₁, g), g)
    E₂ = energy_per_action(deep_water_frequency(grid, m₂, g), g)
    @inbounds begin
        @atomic transfer[i, j, m₁, n₁] += w₁₁ * δS / E₁
        @atomic transfer[i, j, m₂, n₁] += w₂₁ * δS / E₂
        @atomic transfer[i, j, m₁, n₂] += w₁₂ * δS / E₁
        @atomic transfer[i, j, m₂, n₂] += w₂₂ * δS / E₂
    end
    return nothing
end

# Each (i, j, m, n) is the central wave of two mirror-image quadruplets. The transfer is scattered
# to the central cell and to the cells that surround the two outer waves, hence the atomic updates.
@kernel function _compute_quadruplet_transfer!(transfer, N, grid, quadruplet)
    i, j, m, n = @index(Global, NTuple)

    g = quadruplet.gravitational_acceleration
    λ = quadruplet.frequency_offset
    FT = eltype(N)
    π_FT = convert(FT, π)

    @inbounds Nᵢⱼ = N[i, j, 1, m, n]
    σ = deep_water_frequency(grid, m, g)
    @inbounds φ = grid.φ[n]
    f = σ / 2π_FT
    E = energy_per_action(σ, g) * Nᵢⱼ

    plus_weight = 1 / (1 + λ)^4
    minus_weight = 1 / (1 - λ)^4
    cross_weight = 2 * plus_weight * minus_weight
    coefficient = quadruplet.coefficient / g^4

    if Nᵢⱼ > 0
        for mirror in (1, -1)
            φ⁺ = φ + mirror * quadruplet.direction_offset_plus
            φ⁻ = φ - mirror * quadruplet.direction_offset_minus
            in_range⁺, cells⁺, weights⁺ = bilinear_spectral_stencil(grid, (1 + λ) * σ, φ⁺, g)
            in_range⁻, cells⁻, weights⁻ = bilinear_spectral_stencil(grid, (1 - λ) * σ, φ⁻, g)

            if in_range⁺ | in_range⁻
                E⁺ = ifelse(in_range⁺, interpolate_energy(N, i, j, grid, cells⁺, weights⁺, g), zero(FT))
                E⁻ = ifelse(in_range⁻, interpolate_energy(N, i, j, grid, cells⁻, weights⁻, g), zero(FT))

                interaction = E * (E * (E⁺ * plus_weight + E⁻ * minus_weight) - E⁺ * E⁻ * cross_weight)
                δS = coefficient * f^11 * interaction

                # The central wave loses half as much when one of the outer waves is outside the grid
                loss = ifelse(in_range⁺ & in_range⁻, 2δS, δS)
                @inbounds @atomic transfer[i, j, m, n] -= loss / energy_per_action(σ, g)

                in_range⁺ && distribute_transfer!(transfer, i, j, grid, cells⁺, weights⁺, δS, g)
                in_range⁻ && distribute_transfer!(transfer, i, j, grid, cells⁻, weights⁻, δS, g)
            end
        end
    end
end

const maximum_transfer_damping_rate = 1

@inline function source_split(::DiscreteInteractionApproximation, transfer, fields, i, j, m, n)
    FT = eltype(fields.action)
    @inbounds T = transfer[i, j, m, n]
    @inbounds Nᵢⱼ = fields.action[i, j, m, n]
    damping = min(-T / max(Nᵢⱼ, eps(FT)), convert(FT, maximum_transfer_damping_rate))
    return ifelse(T >= 0, (T, zero(FT)), (zero(FT), damping))
end
