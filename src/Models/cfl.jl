"""
    cfl(model::SpectralWaveModel, Δt=model.clock.last_Δt)

Return the Courant number ``Δt \\, \\max(|c_x| / Δx + |c_y| / Δy)`` of the intrinsic group velocity.
"""
function cfl(model::SpectralWaveModel, Δt=model.clock.last_Δt)
    isnothing(model.horizontal_advection) && return zero(eltype(model))
    Δx = minimum_xspacing(model.grid)
    Δy = minimum_yspacing(model.grid)
    cx, cy = model.group_velocity
    return Δt * maximum(abs.(parent(cx)) ./ Δx .+ abs.(parent(cy)) ./ Δy)
end
