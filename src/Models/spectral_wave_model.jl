function validate_halo(advection, grid)
    Hx, Hy, _ = halo_size(grid)
    TX, TY, _ = topology(grid)
    required_Hx = TX === Flat ? 0 : required_halo_size_x(advection)
    required_Hy = TY === Flat ? 0 : required_halo_size_y(advection)

    Hx >= required_Hx && Hy >= required_Hy ||
        throw(ArgumentError("the grid halo $((Hx, Hy)) is too small for $(summary(advection)), " *
                            "which requires a halo of at least $((required_Hx, required_Hy))"))

    return nothing
end

materialize_horizontal_advection(::Nothing, grid) = nothing
materialize_horizontal_advection(advection, grid) = materialize_horizontal_advection(FluxFormAdvection(advection, advection, nothing), grid)

function materialize_horizontal_advection(advection::FluxFormAdvection, grid)
    advection = materialize_advection(advection, grid)
    validate_halo(advection, grid)
    return advection
end

# The incoming wave action at Bounded horizontal boundaries, tabulated on the spectral cells
function materialize_boundary_action(boundary_action, arch, spectral_grid, FT)
    cpu_spectral_grid = on_architecture(CPU(), spectral_grid)
    Nξ, Nη = coordinate_size(cpu_spectral_grid)
    table = [boundary_spectrum(boundary_action, k_components(cpu_spectral_grid, m, n)...) for m in 1:Nξ, n in 1:Nη]
    all(>=(0), table) || throw(ArgumentError("boundary_action must be nonnegative"))
    return on_architecture(arch, convert(Array{FT}, table))
end

boundary_spectrum(value::Number, kx, ky) = value
boundary_spectrum(func, kx, ky) = func(kx, ky)

# Transport and refraction are Cartesian: on curvilinear grids, rays would also turn along great circles
validate_model_grid(::RectilinearGrid) = nothing
validate_model_grid(grid) =
    throw(ArgumentError("SpectralWaveModel requires a RectilinearGrid, but got a $(nameof(typeof(grid))). " *
                        "Wave propagation on curved grids, which turns rays along great circles, is not implemented."))

validate_spectral_advection(::Nothing) = nothing

function validate_spectral_advection(advection)
    advection isa WENO && required_halo_size_x(advection) == 3 ||
        throw(ArgumentError("spectral_advection must be WENO(order=5) or nothing"))
    return nothing
end

#####
##### SpectralWaveModel
#####

struct SpectralWaveModel{TS, A, G, SG, C, D, W, FT, N, HA, SA, CG, B, S, SS, CO, PS, BA, TF} <: AbstractModel{TS, A}
    architecture :: A
    grid :: G
    spectral_grid :: SG
    clock :: C
    depth :: D
    wet_mask :: W
    gravitational_acceleration :: FT
    action :: N
    tendencies :: N
    horizontal_advection :: HA
    spectral_advection :: SA
    group_velocity :: CG
    bathymetry :: B
    sources :: S
    source_state :: SS
    coupling :: CO
    propagation_smoothing :: PS
    timestepper :: TS
    boundary_action :: BA
    transport_fluxes :: TF
end

"""
    SpectralWaveModel(grid, spectral_grid;
                      clock = Clock(grid),
                      depth = nothing,
                      gravitational_acceleration = 9.81,
                      advection = WENO(),
                      horizontal_advection = advection,
                      spectral_advection = advection,
                      sources = nothing,
                      velocities = nothing,
                      propagation_smoothing = nothing,
                      timestepper = :ForwardEuler,
                      boundary_action = 0)

Return a model for the wave action density ``N(x, y, \\boldsymbol{k}, t)`` on the product of the horizontal
cells of `grid` and the spectral cells of `spectral_grid`, which obeys

```math
∂_t N + ∇_{\\boldsymbol{x}} ⋅ (N ∇_{\\boldsymbol{k}} Ω) - ∇_{\\boldsymbol{k}} ⋅ (N ∇_{\\boldsymbol{x}} Ω) = S ,
```

where ``Ω = σ + \\boldsymbol{k} ⋅ \\boldsymbol{U}`` is the absolute frequency, ``σ`` is the intrinsic frequency,
``\\boldsymbol{U}`` is the Doppler velocity, and ``S`` are source terms.

Keyword arguments
=================

- `clock`: The model clock.
- `depth`: The water depth, which determines the dispersion relation, the refraction and shoaling of waves
           over variable bathymetry, and the Q-transform of the `velocities`: `InfiniteDepth()`, a number,
           a function `depth(x, y)`, a `Field`, or a grid with a vertical coordinate, such as an
           `ImmersedBoundaryGrid` with a bottom, whose column depth is used. By default, the depth is that of
           `grid` if it resolves the vertical, that of the grid of `velocities` otherwise, and `InfiniteDepth()`
           if neither has a vertical coordinate. Columns of zero depth are land, which has no wave action
           and through whose coast no action flows. `InfiniteDepth()` cannot be combined with `velocities`.
- `gravitational_acceleration`: Gravitational acceleration in the dispersion relation.
- `advection`: The default for both `horizontal_advection` and `spectral_advection`.
- `horizontal_advection`: An Oceananigans advection scheme for transport in physical space,
                          or `nothing` for no propagation.
- `spectral_advection`: `WENO(order=5)` for refraction by the gradients of `velocities` and of `depth`,
                        or `nothing` for no refraction.
- `sources`: A source term, a [`SourceTermSet`](@ref), [`PrecomputedSources`](@ref), or `nothing`.
- `velocities`: The Lagrangian-mean velocities that Doppler-shift and refract the waves: `nothing`,
                a `NamedTuple` or [`PrescribedVelocities`](@ref) with `u` and `v`, or [`PseudomomentumVelocities`](@ref).
- `propagation_smoothing`: [`SpatialAveraging`](@ref) or `nothing`.
- `timestepper`: One of `:ForwardEuler`, `:SemiImplicitEuler`, `:AB2`, or `:RK3`.
- `boundary_action`: The wave action spectrum outside the `Bounded` horizontal boundaries of `grid`,
                     which is carried into the domain where the transport velocity points inward:
                     a number or a function `boundary_action(kx, ky)`. Wave action leaves the domain
                     freely where the transport velocity points outward. The default, `0`, describes
                     an open boundary with no incoming waves.

Example
=======

```jldoctest
using Oceananigans, Ripple

grid = RectilinearGrid(size=(16, 16), extent=(1000, 1000), topology=(Periodic, Periodic, Flat))
spectral_grid = PolarWaveVectorGrid(κ=range(0.05, 0.2, length=4), φ=range(0, 2π, length=9)[1:8])
model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)

# output
SpectralWaveModel{CPU, Float64}(time = 0 seconds, iteration = 0)
├── grid: 16×16×1 RectilinearGrid{Float64, Periodic, Periodic, Flat} on CPU with 3×3×0 halo
├── spectral_grid: 4×8 PolarWaveVectorGrid{Float64, Bounded, Periodic} on CPU
├── timestepper: SSPRungeKutta3TimeStepper
├── depth: InfiniteDepth
├── horizontal_advection: WENO(order=5)
├── spectral_advection: WENO(order=5)
├── sources: Nothing
├── coupling: Nothing
└── propagation_smoothing: Nothing
```
"""
function SpectralWaveModel(grid::AbstractGrid, spectral_grid::AbstractSpectralGrid;
                           clock = Clock(grid),
                           depth = nothing,
                           gravitational_acceleration = default_gravitational_acceleration,
                           advection = WENO(),
                           horizontal_advection = advection,
                           spectral_advection = advection,
                           sources = nothing,
                           velocities = nothing,
                           propagation_smoothing = nothing,
                           timestepper = :ForwardEuler,
                           boundary_action = 0)

    validate_model_grid(grid)
    arch = architecture(grid)
    FT = eltype(grid)
    g = convert(FT, gravitational_acceleration)

    horizontal_advection = materialize_horizontal_advection(horizontal_advection, grid)
    velocities = materialize_velocities(velocities)
    depth = isnothing(depth) ? default_depth(grid, velocities) : depth
    depth = materialize_depth(depth, grid)

    action = WaveActionField(grid, spectral_grid)
    tendencies = WaveActionField(grid, spectral_grid)

    coupling = WaveCurrentCoupling(velocities, grid, spectral_grid, depth)
    validate_spectral_advection(spectral_advection)
    group_velocity = group_velocity_tables(grid, spectral_grid, depth, g)
    bathymetry = bathymetric_refraction(depth, grid, spectral_grid, spectral_advection, g)

    sources = with_float_type(FT, sources)
    state = source_state(sources, grid, spectral_grid, FT)
    propagation_smoothing = materialize_propagation_smoothing(propagation_smoothing, action, g)
    timestepper = TimeStepper(timestepper, action)
    boundary_action = materialize_boundary_action(boundary_action, arch, spectral_grid, FT)

    wet = wet_mask(depth, grid)
    refraction = spectral_refraction(coupling, bathymetry, spectral_advection)
    fluxes = transport_fluxes(grid, spectral_grid, horizontal_advection, refraction, FT)

    model = SpectralWaveModel(arch, grid, spectral_grid, clock, depth, wet, g, action, tendencies,
                              horizontal_advection, spectral_advection,
                              group_velocity, bathymetry, sources, state, coupling,
                              propagation_smoothing, timestepper, boundary_action, fluxes)

    update_coupling!(model)

    return model
end

Architectures.architecture(model::SpectralWaveModel) = model.architecture
Base.eltype(model::SpectralWaveModel) = eltype(model.action)

Oceananigans.fields(model::SpectralWaveModel) = (; N = model.action)
Oceananigans.prognostic_fields(model::SpectralWaveModel) = (; N = model.action)

"""
    wave_fields(model)

Return a `NamedTuple` with the `action`, `grid`, `spectral_grid`, and `clock` of `model`,
which is what source terms need to compute tendencies inside kernels.
"""
wave_fields(model::SpectralWaveModel) = (action = model.action,
                                         grid = model.grid,
                                         spectral_grid = model.spectral_grid,
                                         clock = model.clock)

"""
    update_coupling!(model::SpectralWaveModel)

Recompute the Doppler velocity of `model` from its velocities. Call this after changing prescribed velocities.
"""
function update_coupling!(model::SpectralWaveModel)
    update_coupling!(model.coupling, model.action, model.grid, model.spectral_grid)
    return nothing
end

"""
    set!(model::SpectralWaveModel; N)

Set the wave action of `model` to `N`, which may be a number, an array of size `(Nx, Ny, Nξ, Nη)`,
or a function `N(x, y, kx, ky)` of the horizontal position and the wavevector.
"""
function Fields.set!(model::SpectralWaveModel; N)
    set!(model.action, N)
    mask_land!(model.action, model.wet_mask, model.grid)
    TimeSteppers.reset!(model.timestepper)
    update_coupling!(model)
    return nothing
end

#####
##### Source terms evaluated on a model, for inspection and testing
#####

function computed_source_state(source, model::SpectralWaveModel)
    state = source_state(source, model.grid, model.spectral_grid, eltype(model))
    compute_source_state!(state, source, wave_fields(model))
    return state
end

# Source terms are evaluated pointwise on the CPU, with copies of the state and fields of `model`
function host_source_arguments(source, model)
    state = computed_source_state(source, model)
    return adapt(Array, state), adapt(Array, wave_fields(model))
end

"""
    source_tendency(source, model::SpectralWaveModel, i, j, m, n)

Return the tendency of wave action due to `source` for the current state of `model`.
"""
function source_tendency(source, model::SpectralWaveModel, i, j, m, n)
    state, fields = host_source_arguments(source, model)
    return source_tendency(source, state, fields, i, j, m, n)
end

"""
    source_split(source, model::SpectralWaveModel, i, j, m, n)

Return the production and damping rate of `source` for the current state of `model`.
"""
function source_split(source, model::SpectralWaveModel, i, j, m, n)
    state, fields = host_source_arguments(source, model)
    return source_split(source, state, fields, i, j, m, n)
end

"""
    implicit_source_rate(source, model::SpectralWaveModel, i, j, m, n)

Return the implicitly-treated damping rate of `source` for the current state of `model`.
"""
function implicit_source_rate(source, model::SpectralWaveModel, i, j, m, n)
    state, fields = host_source_arguments(source, model)
    return implicit_source_rate(source, state, fields, i, j, m, n)
end

#####
##### Show
#####

function Base.summary(model::SpectralWaveModel)
    A = nameof(typeof(architecture(model)))
    return string("SpectralWaveModel{", A, ", ", eltype(model), "}",
                  "(time = ", prettytime(model.clock.time), ", iteration = ", model.clock.iteration, ")")
end

advection_summary(::Nothing) = "Nothing"
advection_summary(advection::FluxFormAdvection) = advection_summary(advection.x)
advection_summary(advection) = replace(summary(advection), r"\{.*\}" => "")

function Base.show(io::IO, model::SpectralWaveModel)
    print(io, summary(model), '\n',
          "├── grid: ", summary(model.grid), '\n',
          "├── spectral_grid: ", summary(model.spectral_grid), '\n',
          "├── timestepper: ", summary(model.timestepper), '\n',
          "├── depth: ", depth_summary(model.depth), '\n',
          "├── horizontal_advection: ", advection_summary(model.horizontal_advection), '\n',
          "├── spectral_advection: ", advection_summary(model.spectral_advection), '\n',
          "├── sources: ", summary(model.sources), '\n',
          "├── coupling: ", summary(model.coupling), '\n',
          "└── propagation_smoothing: ", summary(model.propagation_smoothing))
    return nothing
end

depth_summary(::InfiniteDepth) = "InfiniteDepth"
depth_summary(depth::Number) = string(depth)
depth_summary(depth) = summary(depth)
