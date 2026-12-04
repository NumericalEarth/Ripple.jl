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
interaction approximation of Hasselmann et al. (1985) as implemented in WAVEWATCH III (`w3snl1md`).
For each of the two mirror-image quadruplets, the transfer of the variance spectrum ``E(f, φ)`` is

```math
δS = C g^{-4} f^{11} E \\left [ E \\left ( \\frac{E_+}{(1 + λ)^4} + \\frac{E_-}{(1 - λ)^4} \\right )
                              - \\frac{2 E_+ E_-}{(1 - λ²)^4} \\right ] ,
```

which is removed from the central wave, ``-2 δS``, and added to each of the two outer waves, ``+δS``.
The outer waves ``E_±`` are interpolated from the four surrounding spectral cells, linearly in frequency and
direction, and the gains are distributed among those cells with the same weights.

The transfer is computed for cell-integrated wave action: the central cell loses action ``2 Q / σ``
and each outer wave gains ``Q / σ``, where ``Q = δS Δf Δφ`` is the transfer integrated over the central cell.
Because the interpolation is linear in frequency, quadruplets whose waves all lie within the spectral grid
conserve wave action and energy to round-off.

As in WAVEWATCH III, outer waves above the highest frequency of the grid are given an ``f^{-5}`` tail, gains
below the lowest or above the highest frequency are lost, and quadruplets centered above the highest frequency
contribute their gains to the grid.

Requires a `FrequencyDirectionGrid` with geometrically-spaced frequencies and uniformly-spaced directions.
"""
struct DiscreteInteractionApproximation{M} <: AbstractSourceTerm
    method :: M
end

DiscreteInteractionApproximation() = DiscreteInteractionApproximation(SymmetricQuadruplet())

with_float_type(FT, s::SymmetricQuadruplet) =
    SymmetricQuadruplet(ntuple(i -> convert(FT, getfield(s, i)), fieldcount(typeof(s)))...)

function validate_dia_grid(spectral_grid)
    spectral_grid isa FrequencyDirectionGrid ||
        throw(ArgumentError("DiscreteInteractionApproximation requires a FrequencyDirectionGrid"))

    frequency = Array(spectral_grid.frequency)
    ratios = frequency[2:end] ./ frequency[1:end-1]
    Δφ = diff(Array(spectral_grid.φ_faces))
    length(frequency) > 1 && all(isapprox(first(ratios)), ratios) && all(isapprox(first(Δφ)), Δφ) ||
        throw(ArgumentError("DiscreteInteractionApproximation requires geometrically-spaced frequencies " *
                            "and uniformly-spaced directions"))

    return first(ratios)
end

# Number of frequencies above the grid whose quadruplets reach into the grid through the lower outer wave
function number_of_tail_frequencies(spectral_grid, quadruplet)
    ratio = validate_dia_grid(spectral_grid)
    return ceil(Int, -log(1 - quadruplet.frequency_offset) / log(ratio))
end

function source_state(s::DiscreteInteractionApproximation, grid, spectral_grid, FT)
    validate_dia_grid(spectral_grid)

    # The grid maps frequency to wavenumber with κ = (2π f)² / g
    f₁ = Array(spectral_grid.frequency)[1]
    κ₁ = Array(spectral_grid.κ)[1]
    grid_gravitational_acceleration = (2π * f₁)^2 / κ₁
    isapprox(grid_gravitational_acceleration, s.method.gravitational_acceleration, rtol=sqrt(eps(FT))) ||
        throw(ArgumentError("the gravitational acceleration of the DiscreteInteractionApproximation, " *
                            "$(s.method.gravitational_acceleration), differs from that of the spectral grid, " *
                            "$grid_gravitational_acceleration"))

    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    Nf, Nφ = coordinate_size(spectral_grid)
    Nt = number_of_tail_frequencies(spectral_grid, s.method)
    transfer = zeros(arch, FT, Nx, Ny, Nf, Nφ)
    interactions = zeros(arch, FT, Nx, Ny, Nf + Nt, Nφ, 2)
    stencils = quadruplet_stencils(s.method, grid, spectral_grid, FT, Nf + Nt)
    gather = quadruplet_gather_table(stencils, Nf, arch)

    return QuadrupletTransfer(transfer, interactions, stencils, gather)
end

"""
    QuadrupletTransfer

State of the [`DiscreteInteractionApproximation`](@ref): the `transfer` of wave action at each physical and
spectral cell, the cell-integrated `interactions` ``δA`` of the two mirror-image quadruplets centered on each
cell of the extended frequency grid, and two tables that depend only on the spectral grid. The `stencils` hold
the cells and interpolation weights of the outer waves of the quadruplets centered on each spectral cell.
The `gather` table inverts the `stencils`: it lists, for each spectral cell, the quadruplets whose outer waves
deposit action into it, so that the transfer is gathered from the interactions without atomic updates.
"""
struct QuadrupletTransfer{T, I, S, G}
    transfer :: T
    interactions :: I
    stencils :: S
    gather :: G
end

Adapt.adapt_structure(to, q::QuadrupletTransfer) =
    QuadrupletTransfer(adapt(to, q.transfer), adapt(to, q.interactions), adapt(to, q.stencils), adapt(to, q.gather))

function compute_source_state!(state::QuadrupletTransfer, s::DiscreteInteractionApproximation, fields)
    grid = fields.grid
    arch = architecture(grid)
    launch!(arch, grid, size(state.interactions)[1:4], _compute_quadruplet_interactions!,
            state.interactions, fields.action.data, fields.spectral_grid, s.method, state.stencils)
    launch!(arch, grid, size(state.transfer), _gather_quadruplet_transfer!,
            state.transfer, state.interactions, fields.spectral_grid, state.gather)
    return nothing
end

const dia_tail_exponent = 5

# Ratio between successive frequencies of a geometrically-spaced grid
@inline frequency_ratio(grid) = @inbounds grid.frequency[2] / grid.frequency[1]

# Frequency of the m-th cell of the geometric grid, extended beyond its ends
@inline extended_frequency(grid, m) = @inbounds grid.frequency[1] * frequency_ratio(grid)^(m - 1)

# Width of the m-th frequency cell of the grid, extended geometrically beyond its last cell
@inline function extended_frequency_width(grid, m)
    Nf, _ = coordinate_size(grid)
    m̃ = min(m, Nf)
    @inbounds Δf = grid.frequency_faces[m̃ + 1] - grid.frequency_faces[m̃]
    return Δf * frequency_ratio(grid)^(m - m̃)
end

# Energy per unit action density E(f, φ) / N in the cell m: the variance in the cell is
# ∫∫ E df dφ = ∫∫ σ N / g d²k, so that E / N = σ (κ₂² - κ₁²) / (2 g Δf)
@inline function energy_per_action(grid, m, g)
    FT = eltype(grid.frequency)
    @inbounds begin
        σ = 2 * convert(FT, π) * grid.frequency[m]
        Δf = grid.frequency_faces[m + 1] - grid.frequency_faces[m]
        Δκ² = grid.κ_faces[m + 1]^2 - grid.κ_faces[m]^2
    end
    return σ * Δκ² / (2 * g * Δf)
end

"""
    linear_spectral_stencil(grid, f, φ)

Return the indices `(m, n)` of the cell with the largest frequency and direction below `(f, φ)`
on the geometrically-extended spectral grid, along with the interpolation weights `(wᶠ, wᵠ)`
of the cells `m + 1` and `n + 1`. Weights are linear in frequency and direction.
"""
@inline function linear_spectral_stencil(grid, f, φ)
    _, Nφ = coordinate_size(grid)
    FT = typeof(f)
    @inbounds f₁ = grid.frequency[1]
    m = 1 + floor(Int, log(f / f₁) / log(frequency_ratio(grid)) + sqrt(eps(FT)))
    f⁻ = extended_frequency(grid, m)
    f⁺ = extended_frequency(grid, m + 1)
    wᶠ = clamp((f - f⁻) / (f⁺ - f⁻), zero(FT), one(FT))

    @inbounds φ₁ = grid.φ[1]
    Δφ = 2 * convert(FT, π) / Nφ
    fractional_n = mod(φ - φ₁, 2 * convert(FT, π)) / Δφ
    whole_n = unsafe_trunc(Int, fractional_n)
    n = mod(whole_n, Nφ) + 1
    wᵠ = fractional_n - whole_n

    return (m, n), (wᶠ, wᵠ)
end

@inline next_direction(n, Nφ) = ifelse(n == Nφ, 1, n + 1)

#####
##### Tables of the quadruplet stencils, which depend only on the spectral grid
#####

# The outer waves of the quadruplet `k` centered on the cell (m, n) of the extended grid, with mirror = 1 for k = 1
# and mirror = -1 for k = 2: `side` 1 is the wave with frequency (1 + λ) f and direction φ + mirror Δφ₊, and `side` 2
# is the wave with frequency (1 - λ) f and direction φ - mirror Δφ₋. The tables are computed on the architecture
# of `grid`, with the same arithmetic as the interaction kernel.
#
# The `stencils` also hold the factors of the interaction kernel that depend only on the frequency,
# computed with the same arithmetic as in the kernel: the energy per action of each cell of the grid,
# the f⁻⁵ tail factor of each cell of the extended grid, and the coefficient C g⁻⁴ f¹¹ and the conversion
# from variance transfer to cell-integrated action of each central cell.
function quadruplet_stencils(quadruplet, grid, spectral_grid, FT, Nm)
    arch = architecture(grid)
    Nf, Nφ = coordinate_size(spectral_grid)
    cells = zeros(arch, Int32, Nm, Nφ, 2, 2, 2)
    weights = zeros(arch, FT, Nm, Nφ, 2, 2, 2)
    launch!(arch, grid, (Nm, Nφ), _compute_quadruplet_stencils!, (; cells, weights), spectral_grid, quadruplet)

    # The highest cell of the extended grid from which outer waves are interpolated
    Mmax = max(Nm, maximum(on_architecture(CPU(), cells)[:, :, :, :, 1]) + 1)
    energies = zeros(arch, FT, Nf)
    tail = zeros(arch, FT, Mmax)
    rates = zeros(arch, FT, Nm)
    action_per_transfer = zeros(arch, FT, Nm)
    factors = (; energies, tail, rates, action_per_transfer)
    launch!(arch, grid, (Mmax,), _compute_quadruplet_factors!, factors, spectral_grid, quadruplet)

    return (; cells, weights, factors...)
end

@kernel function _compute_quadruplet_factors!(factors, grid, quadruplet)
    m = @index(Global, Linear)

    g = quadruplet.gravitational_acceleration
    FT = eltype(factors.tail)
    Nf, _ = coordinate_size(grid)
    Nm = length(factors.rates)
    @inbounds factors.tail[m] = frequency_ratio(grid)^(-dia_tail_exponent * max(m - Nf, 0))

    if m <= Nf
        @inbounds factors.energies[m] = energy_per_action(grid, m, g)
    end

    if m <= Nm
        f = extended_frequency(grid, m)
        σ = 2 * convert(FT, π) * f
        coefficient = quadruplet.coefficient / g^4
        @inbounds factors.rates[m] = coefficient * f^11
        @inbounds factors.action_per_transfer[m] =
            extended_frequency_width(grid, m) * (2 * convert(FT, π) / size(grid.φ, 1)) * g / σ
    end
end

# The variance spectrum E(f, φ) in cell (m, n), extended by zero below the grid and by an f⁻⁵ tail above it
@inline function extended_energy(N, i, j, tables, m, n)
    Nf = length(tables.energies)
    Mmax = length(tables.tail)
    FT = eltype(N)
    m̃ = clamp(m, 1, Nf)
    E = @inbounds tables.energies[m̃] * max(N[i, j, 1, m̃, n], zero(FT))
    @inbounds tail = tables.tail[clamp(m, 1, Mmax)]
    return ifelse(m < 1, zero(FT), E * tail)
end

# The variance spectrum interpolated linearly in frequency and direction
@inline function interpolate_energy(N, i, j, tables, (m, n), (wᶠ, wᵠ), Nφ)
    n⁺ = next_direction(n, Nφ)
    return (1 - wᶠ) * (1 - wᵠ) * extended_energy(N, i, j, tables, m, n) +
                 wᶠ * (1 - wᵠ) * extended_energy(N, i, j, tables, m + 1, n) +
           (1 - wᶠ) * wᵠ * extended_energy(N, i, j, tables, m, n⁺) +
                 wᶠ * wᵠ * extended_energy(N, i, j, tables, m + 1, n⁺)
end

@kernel function _compute_quadruplet_stencils!(stencils, grid, quadruplet)
    m, n = @index(Global, NTuple)

    λ = quadruplet.frequency_offset
    f = extended_frequency(grid, m)
    @inbounds φ = grid.φ[n]

    for (k, mirror) in ((1, 1), (2, -1))
        φ⁺ = φ + mirror * quadruplet.direction_offset_plus
        φ⁻ = φ - mirror * quadruplet.direction_offset_minus
        store_stencil!(stencils, m, n, k, 1, linear_spectral_stencil(grid, (1 + λ) * f, φ⁺)...)
        store_stencil!(stencils, m, n, k, 2, linear_spectral_stencil(grid, (1 - λ) * f, φ⁻)...)
    end
end

@inline function store_stencil!(stencils, m, n, k, side, (mˢ, nˢ), (wᶠ, wᵠ))
    @inbounds begin
        stencils.cells[m, n, k, side, 1] = mˢ
        stencils.cells[m, n, k, side, 2] = nˢ
        stencils.weights[m, n, k, side, 1] = wᶠ
        stencils.weights[m, n, k, side, 2] = wᵠ
    end
    return nothing
end

@inline stencil(stencils, m, n, k, side) =
    @inbounds ((Int(stencils.cells[m, n, k, side, 1]), Int(stencils.cells[m, n, k, side, 2])),
               (stencils.weights[m, n, k, side, 1], stencils.weights[m, n, k, side, 2]))

# For each cell of the grid, the list of the quadruplets (central cell of the extended grid and mirror `k`) whose
# outer waves deposit action into it, with the fraction of the action that they deposit
function quadruplet_gather_table(stencils, Nf, arch)
    cells = Array(stencils.cells)
    weights = Array(stencils.weights)
    Nm, Nφ = size(cells)
    FT = eltype(weights)

    contributions = [Tuple{Int32, Int32, Int32, FT}[] for _ in 1:Nf, _ in 1:Nφ]

    for n in 1:Nφ, m in 1:Nm, k in 1:2, side in 1:2
        mˢ, nˢ = cells[m, n, k, side, 1], cells[m, n, k, side, 2]
        wᶠ, wᵠ = weights[m, n, k, side, 1], weights[m, n, k, side, 2]
        nˢ⁺ = next_direction(nˢ, Nφ)
        corners = ((mˢ, nˢ, (1 - wᶠ) * (1 - wᵠ)),
                   (mˢ + 1, nˢ, wᶠ * (1 - wᵠ)),
                   (mˢ, nˢ⁺, (1 - wᶠ) * wᵠ),
                   (mˢ + 1, nˢ⁺, wᶠ * wᵠ))

        for (target_m, target_n, fraction) in corners
            1 <= target_m <= Nf && push!(contributions[target_m, target_n], (m, n, k, fraction))
        end
    end

    count = Int32.(length.(contributions))
    K = max(1, maximum(count))
    sources = zeros(Int32, Nf, Nφ, 3, K)
    fractions = zeros(FT, Nf, Nφ, K)

    for n in 1:Nφ, m in 1:Nf
        for (c, (source_m, source_n, k, fraction)) in enumerate(contributions[m, n])
            sources[m, n, 1, c] = source_m
            sources[m, n, 2, c] = source_n
            sources[m, n, 3, c] = k
            fractions[m, n, c] = fraction
        end
    end

    return (count = on_architecture(arch, count),
            sources = on_architecture(arch, sources),
            fractions = on_architecture(arch, fractions))
end

#####
##### Kernels
#####

# The cell-integrated action δA transferred by each of the two mirror-image quadruplets centered on (i, j, m, n),
# with m extending above the grid. Each quadruplet removes 2δA from its central cell and deposits δA around each
# of its outer waves.
@kernel function _compute_quadruplet_interactions!(interactions, N, grid, quadruplet, stencils)
    i, j, m, n = @index(Global, NTuple)

    λ = quadruplet.frequency_offset
    FT = eltype(N)
    _, Nφ = coordinate_size(grid)

    E = extended_energy(N, i, j, stencils, m, n)

    plus_weight = 1 / (1 + λ)^4
    minus_weight = 1 / (1 - λ)^4
    cross_weight = 2 * plus_weight * minus_weight

    # C g⁻⁴ f¹¹, and the conversion of the transfer of variance density δS into cell-integrated action
    @inbounds rate = stencils.rates[m]
    @inbounds action_per_transfer = stencils.action_per_transfer[m]

    for k in 1:2
        δA = zero(FT)

        if E > 0
            cells⁺, weights⁺ = stencil(stencils, m, n, k, 1)
            cells⁻, weights⁻ = stencil(stencils, m, n, k, 2)

            E⁺ = interpolate_energy(N, i, j, stencils, cells⁺, weights⁺, Nφ)
            E⁻ = interpolate_energy(N, i, j, stencils, cells⁻, weights⁻, Nφ)

            interaction = E * (E * (E⁺ * plus_weight + E⁻ * minus_weight) - E⁺ * E⁻ * cross_weight)
            δA = rate * interaction * action_per_transfer
        end

        @inbounds interactions[i, j, m, n, k] = δA
    end
end

# The transfer into the cell (m, n): the loss of the quadruplets centered on it and the gains of the quadruplets
# whose outer waves are interpolated from it, per unit spectral measure
@kernel function _gather_quadruplet_transfer!(transfer, interactions, grid, gather)
    i, j, m, n = @index(Global, NTuple)

    @inbounds begin
        measure = spectral_cell_measure(grid, m, n)
        T = -2 * interactions[i, j, m, n, 1] / measure
        T += -2 * interactions[i, j, m, n, 2] / measure

        for c in 1:gather.count[m, n]
            source_m = gather.sources[m, n, 1, c]
            source_n = gather.sources[m, n, 2, c]
            k = gather.sources[m, n, 3, c]
            T += gather.fractions[m, n, c] * interactions[i, j, source_m, source_n, k] / measure
        end

        transfer[i, j, m, n] = T
    end
end

# Gains are production and losses are an implicit damping rate, which is not bounded so that
# the transfer conserves action; `PrecomputedSources` bounds the net source with its `SourceLimiter`
@inline function source_split(::DiscreteInteractionApproximation, state::QuadrupletTransfer, fields, i, j, m, n)
    FT = eltype(fields.action)
    @inbounds T = state.transfer[i, j, m, n]
    @inbounds Nᵢⱼ = fields.action[i, j, m, n]
    damping = -T / max(Nᵢⱼ, floatmin(FT))
    return ifelse(T >= 0, (T, zero(FT)), (zero(FT), damping))
end
