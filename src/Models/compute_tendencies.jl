"""
    compute_tendencies!(model::SpectralWaveModel; Δt=nothing, limiter=nothing, damping_rate=nothing)

Compute the tendency of the wave action of `model` due to transport, refraction, and sources,
and store it in `model.tendencies`.

If `limiter` is a [`WaveActionField`](@ref), the fluxes and sinks are limited so that a forward Euler step
of `Δt` keeps the wave action nonnegative, while conserving wave action. If `damping_rate` is a `WaveActionField`,
the damping rate ``λ`` of the sources is stored in it and excluded from the tendency, so that it can
be treated implicitly.
"""
function compute_tendencies!(model::SpectralWaveModel; Δt=nothing, limiter=nothing, damping_rate=nothing)
    grid = model.grid
    arch = architecture(grid)
    spectral_grid = model.spectral_grid
    N = model.action
    G = model.tendencies
    fluxes = model.transport_fluxes
    fields = wave_fields(model)
    Hx, Hy, _ = halo_size(grid)
    di = min(Hx, 1)
    dj = min(Hy, 1)

    update_evolving_coupling!(model.coupling, model)
    fill_halo_regions!(N)
    compute_source_state!(model.source_state, model.sources, fields)

    refraction = spectral_refraction(model.coupling, model.bathymetry, model.spectral_advection)
    compute_physical_fluxes!(fluxes.x, fluxes.y, N.data, grid, spectral_grid, model.horizontal_advection,
                             model.group_velocity, doppler_velocities(model.coupling), model.wet_mask,
                             model.boundary_action, di, dj)
    compute_refraction_fluxes!(fluxes.κ, fluxes.φ, N.data, grid, spectral_grid, refraction)
    fill!(fluxes.limiting, 0)

    launch!(arch, grid, size(N), _compute_unlimited_tendency!,
            G.data, data_or_nothing(limiter), fluxes.source, N.data, something(Δt, zero(eltype(N))), fluxes,
            grid, spectral_grid,
            model.wet_mask, model.sources, model.source_state, fields, data_or_nothing(damping_rate))

    if needs_limiting(limiter, fluxes)
        fill_halo_regions!(limiter)
        launch!(arch, grid, size(N), _compute_limited_tendency!,
                G.data, limiter.data, fluxes.source, fluxes, grid, spectral_grid, model.wet_mask,
                periodic_directions(refraction), di, dj)
    end

    return nothing
end

data_or_nothing(::Nothing) = nothing
data_or_nothing(field) = field.data

# Whether the unlimited tendency would drive any cell negative
needs_limiting(::Nothing, fluxes) = false
needs_limiting(r, fluxes) = on_architecture(CPU(), fluxes.limiting)[1] == 1

# Only the pseudomomentum of the waves evolves with the wave action
update_evolving_coupling!(coupling, model) = nothing
update_evolving_coupling!(::PseudomomentumCoupling, model) = update_coupling!(model)

doppler_velocities(::Nothing) = nothing
doppler_velocities(coupling) = (; coupling.Ux, coupling.Uy, coupling.∂κUx, coupling.∂κUy)

# Refraction by currents and bathymetry, or `nothing` without spectral advection
spectral_refraction(coupling, bathymetry, ::Nothing) = nothing
spectral_refraction(::Nothing, ::Nothing, ::Nothing) = nothing
spectral_refraction(::Nothing, ::Nothing, spectral_advection) = nothing

spectral_refraction(coupling, bathymetry, spectral_advection) =
    (currents = current_gradients(coupling), bathymetry,
     directions = refraction_directions(coupling, bathymetry))

current_gradients(::Nothing) = nothing
current_gradients(coupling) = (; coupling.∂xUx, coupling.∂yUx, coupling.∂xUy, coupling.∂yUy)

refraction_directions(::Nothing, bathymetry) = bathymetry.directions
refraction_directions(coupling, bathymetry) = coupling.directions
