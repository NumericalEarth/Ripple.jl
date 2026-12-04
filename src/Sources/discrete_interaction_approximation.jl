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

"""
    QuadrupletTransfer

State of the [`DiscreteInteractionApproximation`](@ref): the `transfer` of wave action at each physical and
spectral cell, the `interactions` ``δS`` of the two mirror-image quadruplets centered on each cell, and two
tables that depend only on the spectral grid. The `stencils` hold the four spectral cells that surround each
outer wave of the quadruplets centered on each spectral cell, with their bilinear weights. The `gather` table
inverts the `stencils`: it lists, for each spectral cell, the quadruplets whose outer waves are interpolated
from that cell, so that the transfer is gathered from the interactions without atomic updates.
"""
struct QuadrupletTransfer{T, I, S, G}
    transfer :: T
    interactions :: I
    stencils :: S
    gather :: G
end

Adapt.adapt_structure(to, q::QuadrupletTransfer) =
    QuadrupletTransfer(adapt(to, q.transfer), adapt(to, q.interactions), adapt(to, q.stencils), adapt(to, q.gather))

function source_state(s::DiscreteInteractionApproximation, grid, spectral_grid, FT)
    spectral_grid isa FrequencyDirectionGrid ||
        throw(ArgumentError("DiscreteInteractionApproximation requires a FrequencyDirectionGrid"))

    frequency = Array(spectral_grid.frequency)
    ratios = frequency[2:end] ./ frequency[1:end-1]
    Δφ = diff(Array(spectral_grid.φ_faces))
    length(frequency) > 1 && all(isapprox(first(ratios)), ratios) && all(isapprox(first(Δφ)), Δφ) ||
        throw(ArgumentError("DiscreteInteractionApproximation requires geometrically-spaced frequencies " *
                            "and uniformly-spaced directions"))

    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    Nf, Nφ = coordinate_size(spectral_grid)
    transfer = zeros(arch, FT, Nx, Ny, Nf, Nφ)
    interactions = zeros(arch, FT, Nx, Ny, Nf, Nφ, 2)
    stencils = quadruplet_stencils(s.method, grid, spectral_grid, FT)
    gather = quadruplet_gather_table(stencils, arch)

    return QuadrupletTransfer(transfer, interactions, stencils, gather)
end

function compute_source_state!(state::QuadrupletTransfer, s::DiscreteInteractionApproximation, fields)
    grid = fields.grid
    arch = architecture(grid)
    launch!(arch, grid, size(state.transfer), _compute_quadruplet_interactions!,
            state.interactions, fields.action.data, s.method, state.stencils)
    launch!(arch, grid, size(state.transfer), _gather_quadruplet_transfer!,
            state.transfer, state.interactions, state.stencils, state.gather)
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

# The bilinear interpolation of the variance spectrum E = (energy per action) × N from the four cells
# `(m₁, m₂, n₁, n₂)`, given the products of the bilinear weights and the energy per action of each cell
@inline function interpolate_energy(N, i, j, (m₁, m₂, n₁, n₂), (a₁₁, a₂₁, a₁₂, a₂₂))
    Z = zero(eltype(N))
    return @inbounds a₁₁ * max(N[i, j, 1, m₁, n₁], Z) +
                     a₂₁ * max(N[i, j, 1, m₂, n₁], Z) +
                     a₁₂ * max(N[i, j, 1, m₁, n₂], Z) +
                     a₂₂ * max(N[i, j, 1, m₂, n₂], Z)
end

#####
##### Tables of the quadruplet stencils, which depend only on the spectral grid
#####

# The outer waves of the quadruplet `k` centered on the spectral cell (m, n), with mirror = 1 for k = 1 and
# mirror = -1 for k = 2: `side` 1 is the wave with frequency (1 + λ)σ and direction φ + mirror Δφ₊, and `side` 2
# is the wave with frequency (1 - λ)σ and direction φ - mirror Δφ₋. Each outer wave is interpolated from the four
# `cells` with the bilinear `weights`; the `weighted_energies` are the weights times the energy per action of
# each cell. The `energies` per action and the `rates` C g⁻⁴ f¹¹ depend only on the frequency.
# The tables are computed on the architecture of `grid` with the same arithmetic as the interaction kernel.
function quadruplet_stencils(quadruplet, grid, spectral_grid, FT)
    arch = architecture(grid)
    Nf, Nφ = coordinate_size(spectral_grid)
    in_range = zeros(arch, Bool, Nf, Nφ, 2, 2)
    cells = zeros(arch, Int32, Nf, Nφ, 2, 2, 4)
    weights = zeros(arch, FT, Nf, Nφ, 2, 2, 4)
    weighted_energies = zeros(arch, FT, Nf, Nφ, 2, 2, 4)
    energies = zeros(arch, FT, Nf)
    rates = zeros(arch, FT, Nf)
    stencils = (; in_range, cells, weights, weighted_energies, energies, rates)
    launch!(arch, grid, (Nf, Nφ), _compute_quadruplet_stencils!, stencils, spectral_grid, quadruplet)
    return stencils
end

@kernel function _compute_quadruplet_stencils!(stencils, grid, quadruplet)
    m, n = @index(Global, NTuple)

    g = quadruplet.gravitational_acceleration
    λ = quadruplet.frequency_offset
    FT = eltype(stencils.weights)
    π_FT = convert(FT, π)
    σ = deep_water_frequency(grid, m, g)
    @inbounds φ = grid.φ[n]

    if n == 1
        f = σ / 2π_FT
        coefficient = quadruplet.coefficient / g^4
        @inbounds stencils.energies[m] = energy_per_action(σ, g)
        @inbounds stencils.rates[m] = coefficient * f^11
    end

    for (k, mirror) in ((1, 1), (2, -1))
        φ⁺ = φ + mirror * quadruplet.direction_offset_plus
        φ⁻ = φ - mirror * quadruplet.direction_offset_minus
        stencil⁺ = bilinear_spectral_stencil(grid, (1 + λ) * σ, φ⁺, g)
        stencil⁻ = bilinear_spectral_stencil(grid, (1 - λ) * σ, φ⁻, g)
        store_stencil!(stencils, grid, g, m, n, k, 1, stencil⁺...)
        store_stencil!(stencils, grid, g, m, n, k, 2, stencil⁻...)
    end
end

@inline function store_stencil!(stencils, grid, g, m, n, k, side, in_range, cells, weights)
    m₁, m₂, _, _ = cells
    E₁ = energy_per_action(deep_water_frequency(grid, m₁, g), g)
    E₂ = energy_per_action(deep_water_frequency(grid, m₂, g), g)
    energies = (E₁, E₂, E₁, E₂)

    @inbounds begin
        stencils.in_range[m, n, k, side] = in_range
        for c in 1:4
            stencils.cells[m, n, k, side, c] = cells[c]
            stencils.weights[m, n, k, side, c] = weights[c]
            stencils.weighted_energies[m, n, k, side, c] = weights[c] * energies[c]
        end
    end
    return nothing
end

@inline stencil_entries(table, m, n, k, side) =
    @inbounds (table[m, n, k, side, 1], table[m, n, k, side, 2], table[m, n, k, side, 3], table[m, n, k, side, 4])

# The spectral cell (m, n) of the corner `c` of a stencil with cells (m₁, m₂, n₁, n₂),
# in the order of the bilinear weights returned by `bilinear_spectral_stencil`
stencil_corner(cells, m, n, k, side, c) = (cells[m, n, k, side, 1 + (c - 1) % 2], cells[m, n, k, side, 3 + (c - 1) ÷ 2])

# For each spectral cell, the list of the quadruplets (central spectral cell and mirror `k`) whose outer waves
# are interpolated from that cell, with the bilinear weights of the interpolation
function quadruplet_gather_table(stencils, arch)
    in_range = Array(stencils.in_range)
    cells = Array(stencils.cells)
    weights = Array(stencils.weights)
    Nf, Nφ = size(in_range)
    FT = eltype(weights)

    contributions = [Tuple{Int32, Int32, Int32, FT}[] for _ in 1:Nf, _ in 1:Nφ]

    for n in 1:Nφ, m in 1:Nf, k in 1:2, side in 1:2
        in_range[m, n, k, side] || continue
        for c in 1:4
            target_m, target_n = stencil_corner(cells, m, n, k, side, c)
            push!(contributions[target_m, target_n], (m, n, k, weights[m, n, k, side, c]))
        end
    end

    count = Int32.(length.(contributions))
    K = max(1, maximum(count))
    sources = zeros(Int32, Nf, Nφ, 3, K)
    source_weights = zeros(FT, Nf, Nφ, K)

    for n in 1:Nφ, m in 1:Nf
        for (c, (source_m, source_n, k, w)) in enumerate(contributions[m, n])
            sources[m, n, 1, c] = source_m
            sources[m, n, 2, c] = source_n
            sources[m, n, 3, c] = k
            source_weights[m, n, c] = w
        end
    end

    return (count = on_architecture(arch, count),
            sources = on_architecture(arch, sources),
            weights = on_architecture(arch, source_weights))
end

#####
##### Kernels
#####

# The interaction δS of each of the two mirror-image quadruplets centered on (i, j, m, n). δS vanishes where
# the wave action is not positive or where both outer waves of the quadruplet are outside the spectral grid.
@kernel function _compute_quadruplet_interactions!(interactions, N, quadruplet, stencils)
    i, j, m, n = @index(Global, NTuple)

    λ = quadruplet.frequency_offset
    FT = eltype(N)

    @inbounds Nᵢⱼ = N[i, j, 1, m, n]
    @inbounds E = stencils.energies[m] * Nᵢⱼ
    @inbounds rate = stencils.rates[m]

    plus_weight = 1 / (1 + λ)^4
    minus_weight = 1 / (1 - λ)^4
    cross_weight = 2 * plus_weight * minus_weight

    for k in 1:2
        @inbounds in_range⁺ = stencils.in_range[m, n, k, 1]
        @inbounds in_range⁻ = stencils.in_range[m, n, k, 2]
        δS = zero(FT)

        if (Nᵢⱼ > 0) & (in_range⁺ | in_range⁻)
            cells⁺ = stencil_entries(stencils.cells, m, n, k, 1)
            cells⁻ = stencil_entries(stencils.cells, m, n, k, 2)
            energies⁺ = stencil_entries(stencils.weighted_energies, m, n, k, 1)
            energies⁻ = stencil_entries(stencils.weighted_energies, m, n, k, 2)
            E⁺ = ifelse(in_range⁺, interpolate_energy(N, i, j, cells⁺, energies⁺), zero(FT))
            E⁻ = ifelse(in_range⁻, interpolate_energy(N, i, j, cells⁻, energies⁻), zero(FT))

            interaction = E * (E * (E⁺ * plus_weight + E⁻ * minus_weight) - E⁺ * E⁻ * cross_weight)
            δS = rate * interaction
        end

        @inbounds interactions[i, j, m, n, k] = δS
    end
end

# Each quadruplet removes 2δS from its central wave, or δS when one of its outer waves is outside the grid,
# and adds δS to each of its outer waves, distributed among the four cells that surround the outer wave.
@kernel function _gather_quadruplet_transfer!(transfer, interactions, stencils, gather)
    i, j, m, n = @index(Global, NTuple)

    @inbounds E = stencils.energies[m]
    T = zero(eltype(transfer))

    for k in 1:2
        @inbounds both_in_range = stencils.in_range[m, n, k, 1] & stencils.in_range[m, n, k, 2]
        @inbounds δS = interactions[i, j, m, n, k]
        loss = ifelse(both_in_range, 2δS, δS)
        T -= loss / E
    end

    @inbounds for c in 1:gather.count[m, n]
        source_m = gather.sources[m, n, 1, c]
        source_n = gather.sources[m, n, 2, c]
        k = gather.sources[m, n, 3, c]
        w = gather.weights[m, n, c]
        T += w * interactions[i, j, source_m, source_n, k] / E
    end

    @inbounds transfer[i, j, m, n] = T
end

const maximum_transfer_damping_rate = 1

@inline function source_split(::DiscreteInteractionApproximation, state::QuadrupletTransfer, fields, i, j, m, n)
    FT = eltype(fields.action)
    @inbounds T = state.transfer[i, j, m, n]
    @inbounds Nᵢⱼ = fields.action[i, j, m, n]
    damping = min(-T / max(Nᵢⱼ, eps(FT)), convert(FT, maximum_transfer_damping_rate))
    return ifelse(T >= 0, (T, zero(FT)), (zero(FT), damping))
end
