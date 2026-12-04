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
    N = model.action
    G = model.tendencies
    fields = wave_fields(model)
    Hx, Hy, _ = halo_size(grid)
    di = min(Hx, 1)
    dj = min(Hy, 1)

    update_evolving_coupling!(model.coupling, model)
    fill_halo_regions!(N)
    compute_source_state!(model.source_state, model.sources, fields)

    transport_arguments = (grid, model.spectral_grid, model.horizontal_advection, model.group_velocity,
                           doppler_velocities(model.coupling), model.wet_mask,
                           spectral_refraction(model.coupling, model.bathymetry, model.spectral_advection),
                           model.sources, model.source_state, fields, data_or_nothing(damping_rate),
                           model.boundary_action, di, dj)

    limiting = compute_limiter!(limiter, G, N, Δt, transport_arguments)

    # `_compute_limiter!` has computed the unlimited tendency
    if limiting
        launch!(architecture(grid), grid, size(N), _compute_tendency!,
                G.data, N.data, data_or_nothing(limiter), transport_arguments...)
    end

    return nothing
end

data_or_nothing(::Nothing) = nothing
data_or_nothing(field) = field.data

# Return whether the tendency must be computed with limited fluxes
compute_limiter!(::Nothing, G, N, Δt, transport_arguments) = true

function compute_limiter!(r, G, N, Δt, transport_arguments)
    grid = N.grid
    launch!(architecture(grid), grid, size(N), _compute_limiter!, r.data, G.data, N.data, Δt, transport_arguments...)
    limiting = minimum(interior(r)) < 1
    limiting && fill_halo_regions!(r)
    return limiting
end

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
