"""
    compute_tendencies!(model::SpectralWaveModel)

Compute the tendency of the wave action of `model` due to transport, refraction, and sources,
and store it in `model.tendencies`.
"""
function compute_tendencies!(model::SpectralWaveModel)
    grid = model.grid
    N = model.action
    fields = wave_fields(model)
    Hx, Hy, _ = halo_size(grid)

    update_evolving_coupling!(model.coupling, model)
    fill_halo_regions!(N)
    compute_source_state!(model.source_state, model.sources, fields)

    launch!(architecture(grid), grid, size(N), _compute_tendency!,
            model.tendencies.data, N.data, grid, model.spectral_grid, model.horizontal_advection,
            model.group_velocity,
            doppler_velocities(model.coupling),
            model.wet_mask,
            spectral_refraction(model.coupling, model.bathymetry, model.spectral_advection),
            model.sources, model.source_state, fields, model.boundary_action, min(Hx, 1), min(Hy, 1))

    return nothing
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
