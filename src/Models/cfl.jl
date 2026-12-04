"""
    cfl(model::SpectralWaveModel, Δt=model.clock.last_Δt)

Return the largest Courant number of the transport of wave action over a time step `Δt`,

```math
Δt \\, \\max \\left ( \\frac{|c_x|}{Δx} + \\frac{|c_y|}{Δy} + \\frac{|κ̇|}{Δκ} + \\frac{|φ̇|}{Δφ} \\right ) ,
```

where ``\\boldsymbol{c} = (cᵍ + \\boldsymbol{k} ⋅ ∂_κ \\boldsymbol{U}) \\hat{\\boldsymbol{k}} + \\boldsymbol{U}`` is the
transport velocity in physical space, ``κ̇`` and ``φ̇`` are the refraction velocities, and the maximum is taken
over all cells. Flat horizontal directions do not contribute.
"""
function cfl(model::SpectralWaveModel, Δt=model.clock.last_Δt)
    grid = model.grid
    TX, TY, _ = topology(grid)
    FT = eltype(model)
    advects = !isnothing(model.horizontal_advection)
    Δx⁻¹ = advects & (TX !== Flat) ? 1 / convert(FT, minimum_xspacing(grid)) : zero(FT)
    Δy⁻¹ = advects & (TY !== Flat) ? 1 / convert(FT, minimum_yspacing(grid)) : zero(FT)

    rates = zeros(architecture(grid), FT, size(model.action)...)
    Hx, Hy, _ = halo_size(grid)

    launch!(architecture(grid), grid, size(rates), _compute_courant_rates!, rates, model.spectral_grid,
            model.group_velocity, doppler_velocities(model.coupling), model.wet_mask, spectral_courant_terms(model),
            Δx⁻¹, Δy⁻¹, min(Hx, 1), min(Hy, 1))

    return Δt * maximum(rates)
end

# Every process that moves wave action through spectral space contributes |κ̇| / Δκ + |φ̇| / Δφ.
# To include a new process, add it to this tuple and extend `refraction_courant_rate` for its type.
spectral_courant_terms(model) = (current_refraction_term(model.coupling, model.spectral_advection), model.bathymetry)

current_refraction_term(coupling, ::Nothing) = nothing
current_refraction_term(::Nothing, spectral_advection) = nothing
current_refraction_term(::Nothing, ::Nothing) = nothing
current_refraction_term(coupling, spectral_advection) = merge(current_gradients(coupling), coupling.directions)

@inline refraction_courant_rate(i, j, m, n, spectral_grid, ::Nothing) = 0

@inline total_refraction_courant_rate(i, j, m, n, spectral_grid, ::Tuple{}) = 0
@inline total_refraction_courant_rate(i, j, m, n, spectral_grid, terms::Tuple) =
    refraction_courant_rate(i, j, m, n, spectral_grid, first(terms)) +
    total_refraction_courant_rate(i, j, m, n, spectral_grid, Base.tail(terms))

# |κ̇| / Δκ + |φ̇| / Δφ at the center of the spectral cell (m, n), with κ̇ = -κ k̂ ⋅ ∇U ⋅ k̂ and
# φ̇ = cosφ sinφ (∂x Ux - ∂y Uy) + sin²φ ∂x Uy - cos²φ ∂y Ux
@inline function refraction_courant_rate(i, j, m, n, spectral_grid, D)
    @inbounds begin
        κ = spectral_grid.κ[m]
        cosφ = D.cosφᶜ[n]
        sinφ = D.sinφᶜ[n]
        Δκ = spectral_grid.κ_faces[m + 1] - spectral_grid.κ_faces[m]
        Δφ = spectral_grid.φ_faces[n + 1] - spectral_grid.φ_faces[n]
        κ̇ = -κ * along_wave_strain(D, i, j, m, cosφ, sinφ)
        φ̇ = cosφ * sinφ * (D.∂xUx[i, j, m] - D.∂yUy[i, j, m]) + sinφ^2 * D.∂xUy[i, j, m] - cosφ^2 * D.∂yUx[i, j, m]
    end
    return abs(κ̇) / Δκ + abs(φ̇) / Δφ
end

# Refraction by bathymetry: κ̇ = -∂σ/∂d (cosφ ∂x d + sinφ ∂y d) and φ̇ = (∂σ/∂d / κ) (sinφ ∂x d - cosφ ∂y d)
@inline function refraction_courant_rate(i, j, m, n, spectral_grid, b::BathymetricRefraction)
    @inbounds begin
        κ = spectral_grid.κ[m]
        cosφ = b.directions.cosφᶜ[n]
        sinφ = b.directions.sinφᶜ[n]
        Δκ = spectral_grid.κ_faces[m + 1] - spectral_grid.κ_faces[m]
        Δφ = spectral_grid.φ_faces[n + 1] - spectral_grid.φ_faces[n]
    end
    κ̇ = bathymetric_κκ̇(b, i, j, κ, cosφ, sinφ) / κ
    φ̇ = bathymetric_φ̇(b, i, j, κ, cosφ, sinφ)
    return abs(κ̇) / Δκ + abs(φ̇) / Δφ
end

@kernel function _compute_courant_rates!(rates, spectral_grid, group_velocity, doppler, wet, spectral_terms, Δx⁻¹, Δy⁻¹, di, dj)
    i, j, m, n = @index(Global, NTuple)

    κ, cosφ, sinφ = bin_direction(spectral_grid, m, n)
    u = BinVelocity{1}(group_velocity.x, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
    v = BinVelocity{2}(group_velocity.y, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
    physical = abs(centered_velocity(u, i, j)) * Δx⁻¹ + abs(centered_velocity(v, i, j)) * Δy⁻¹
    spectral = total_refraction_courant_rate(i, j, m, n, spectral_grid, spectral_terms)

    rate = physical + spectral
    @inbounds rates[i, j, m, n] = ifelse(is_wet(wet, i, j), rate, zero(rate))
end
