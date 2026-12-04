#####
##### Source terms add to the tendency of wave action at each physical and spectral cell.
#####
##### Every source term `S` is split into a nonnegative production `P` and a nonnegative damping rate `λ`,
#####
#####     S = P - λ N,
#####
##### so that the damping can be time-stepped implicitly. A source term implements
#####
#####     source_split(source, state, fields, i, j, m, n) -> (P, λ)
#####
##### where `fields` holds the wave `action`, the `grid`, the `spectral_grid`, and the `clock`, and
##### `state` holds whatever the source term precomputes once per tendency evaluation, such as
##### spectral moments of the wave action. Source terms that need `state` also implement
#####
#####     source_state(source, grid, spectral_grid, FT)   # allocates the state
#####     compute_source_state!(state, source, fields)    # fills it in
#####

"""
    AbstractSourceTerm

Abstract supertype for source terms in the wave action equation.
"""
abstract type AbstractSourceTerm end

"""
    source_state(source, grid, spectral_grid, FT)

Return storage for quantities that `source` precomputes before each tendency evaluation, or `nothing`.
"""
source_state(source, grid, spectral_grid, FT) = nothing

"""
    compute_source_state!(state, source, fields)

Compute the `state` of `source` from `fields`.
"""
compute_source_state!(state, source, fields) = nothing

"""
    source_split(source, state, fields, i, j, m, n)

Return the production `P` and damping rate `λ` of `source` at the horizontal cell `(i, j)`
and spectral cell `(m, n)`, so that the source tendency is `P - λ * N`.
"""
function source_split end

"""
    source_tendency(source, state, fields, i, j, m, n)

Return the tendency of wave action due to `source` at the horizontal cell `(i, j)` and spectral cell `(m, n)`.
"""
@inline function source_tendency(source, state, fields, i, j, m, n)
    production, damping = source_split(source, state, fields, i, j, m, n)
    return @inbounds production - damping * fields.action[i, j, m, n]
end

"""
    implicit_source_rate(source, state, fields, i, j, m, n)

Return the damping rate of `source` that is treated implicitly by the `:SemiImplicitEuler` time stepper.
"""
@inline implicit_source_rate(source, state, fields, i, j, m, n) = source_split(source, state, fields, i, j, m, n)[2]

@inline function source_split(::Nothing, state, fields, i, j, m, n)
    FT = eltype(fields.action)
    return zero(FT), zero(FT)
end

@inline growth_split(rate, N) = ifelse(rate >= 0, (rate * N, zero(rate)), (zero(rate), -rate))
@inline damping_split(rate, N) = ifelse(rate >= 0, (zero(rate), rate), (-rate * N, zero(rate)))

"""
    SourceTermSet(terms...)

A collection of source terms whose tendencies are summed.
"""
struct SourceTermSet{T} <: AbstractSourceTerm
    terms :: T
end

SourceTermSet(terms::AbstractSourceTerm...) = SourceTermSet(terms)

Base.length(set::SourceTermSet) = length(set.terms)
Base.getindex(set::SourceTermSet, i) = set.terms[i]
Base.summary(set::SourceTermSet) = string("SourceTermSet(", join(map(summary, set.terms), ", "), ")")

source_state(set::SourceTermSet, grid, spectral_grid, FT) =
    map(term -> source_state(term, grid, spectral_grid, FT), set.terms)

function compute_source_state!(states, set::SourceTermSet, fields)
    map((state, term) -> compute_source_state!(state, term, fields), states, set.terms)
    return nothing
end

@inline source_split(set::SourceTermSet, states, fields, i, j, m, n) =
    sum_source_splits(set.terms, states, fields, i, j, m, n)

@inline function sum_source_splits(terms::Tuple{}, states, fields, i, j, m, n)
    FT = eltype(fields.action)
    return zero(FT), zero(FT)
end

@inline function sum_source_splits(terms, states, fields, i, j, m, n)
    production, damping = source_split(first(terms), first(states), fields, i, j, m, n)
    other_production, other_damping = sum_source_splits(Base.tail(terms), Base.tail(states), fields, i, j, m, n)
    return production + other_production, damping + other_damping
end

# Source terms are rebuilt field by field, so that array-valued parameters move to the device
function Adapt.adapt_structure(to, source::AbstractSourceTerm)
    constructor = Base.typename(typeof(source)).wrapper
    parameters = ntuple(i -> adapt(to, getfield(source, i)), fieldcount(typeof(source)))
    return constructor(parameters...)
end

Base.summary(source::AbstractSourceTerm) = string(nameof(typeof(source)))
Base.show(io::IO, source::AbstractSourceTerm) = print(io, summary(source))

#####
##### Floating point type conversion
#####

function with_float_type(FT, source::AbstractSourceTerm)
    constructor = Base.typename(typeof(source)).wrapper
    parameters = ntuple(i -> with_float_type(FT, getfield(source, i)), fieldcount(typeof(source)))
    return constructor(parameters...)
end

#####
##### The zeroth spectral moment, shared by source terms that depend on the total action
#####

zeroth_moment_state(grid) = zeros(architecture(grid), eltype(grid), size(grid, 1), size(grid, 2))

function compute_zeroth_moment!(m₀, fields)
    grid = fields.grid
    launch!(architecture(grid), grid, size(m₀), _compute_zeroth_moment!,
            m₀, fields.action.data, spectral_cell_measures(fields.spectral_grid))
    return nothing
end

@kernel function _compute_zeroth_moment!(m₀, N, weights)
    i, j = @index(Global, NTuple)
    @inbounds m₀[i, j] = weighted_spectral_sum(i, j, N, weights)
end
