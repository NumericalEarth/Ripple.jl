"""
    compute_tendencies!(model::SpectralWaveModel, damping_rate=nothing)

Compute the tendency of the wave action of `model` due to transport, refraction, and sources,
and store it in `model.tendencies`. The damping rate of the sources, which the semi-implicit
time stepper treats implicitly, is stored in `damping_rate` unless it is `nothing`.
"""
function compute_tendencies!(model::SpectralWaveModel, damping_rate=nothing)
    grid = model.grid
    N = model.action
    fields = wave_fields(model)
    Hx, Hy, _ = halo_size(grid)

    update_evolving_coupling!(model.coupling, model)
    fill_halo_regions!(N)
    compute_source_state!(model.source_state, model.sources, fields)

    launch!(architecture(grid), grid, size(N), _compute_tendency!,
            model.tendencies.data, damping_rate_data(damping_rate), N.data,
            grid, model.spectral_grid, model.horizontal_advection, model.group_velocity,
            doppler_velocities(model.coupling),
            refraction_velocities(model.coupling, model.spectral_advection),
            model.sources, model.source_state, fields, min(Hx, 1), min(Hy, 1))

    return nothing
end

damping_rate_data(::Nothing) = nothing
damping_rate_data(λ::ProductField) = λ.data

# Only the pseudomomentum of the waves evolves with the wave action
update_evolving_coupling!(coupling, model) = nothing
update_evolving_coupling!(::PseudomomentumCoupling, model) = update_coupling!(model)

doppler_velocities(::Nothing) = nothing
doppler_velocities(coupling) = (; coupling.Ux, coupling.Uy, coupling.∂κUx, coupling.∂κUy)

refraction_velocities(::Nothing, spectral_advection) = nothing
refraction_velocities(::Nothing, ::Nothing) = nothing
refraction_velocities(coupling, ::Nothing) = nothing
refraction_velocities(coupling, spectral_advection) =
    merge((; coupling.∂xUx, coupling.∂yUx, coupling.∂xUy, coupling.∂yUy), coupling.directions)
