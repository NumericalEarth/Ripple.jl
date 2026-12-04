#####
##### Transport of wave action in physical and spectral space, in flux form:
#####
#####     ∂t N = - ∇ₓ ⋅ (c N) - (1/κ) ∂κ (κ κ̇ N) - ∂φ (φ̇ N)
#####
##### Physical transport uses Oceananigans' advective fluxes: each spectral bin is a tracer that is
##### advected by the velocity c = (cᵍ + k ⋅ ∂κU) k̂ + U, where cᵍ is the intrinsic group speed and U is
##### the Doppler velocity. Spectral transport, or refraction, uses fifth-order WENO reconstruction on the non-uniform spectral grid.
##### A positivity-preserving flux limiter keeps N ≥ 0 without breaking conservation.
#####

"""
    SpectralBin(data, m, n)

The horizontal slab of wave action in the spectral cell `(m, n)`, indexed with `(i, j, k)` like a tracer field.
"""
struct SpectralBin{D}
    data :: D
    m :: Int
    n :: Int
end

@inline Base.getindex(c::SpectralBin, i, j, k) = @inbounds c.data[i, j, 1, c.m, c.n]

"""
    BinVelocity{dim}(group_velocity, doppler, κ, cosφ, sinφ, m, n, di, dj)

The component `dim` of the velocity that advects the spectral cell `(m, n)` in physical space,
evaluated on cell faces by averaging the two adjacent cell centers.
"""
struct BinVelocity{dim, C, D, FT}
    group_velocity :: C
    doppler :: D
    κ :: FT
    cosφ :: FT
    sinφ :: FT
    m :: Int
    n :: Int
    di :: Int
    dj :: Int

    BinVelocity{dim}(group_velocity::C, doppler::D, κ::FT, cosφ, sinφ, m, n, di, dj) where {dim, C, D, FT} =
        new{dim, C, D, FT}(group_velocity, doppler, κ, cosφ, sinφ, m, n, di, dj)
end

@inline direction_cosine(u::BinVelocity{1}) = u.cosφ
@inline direction_cosine(u::BinVelocity{2}) = u.sinφ

@inline doppler_component(::BinVelocity{1, <:Any, Nothing}, i, j) = 0
@inline doppler_component(::BinVelocity{2, <:Any, Nothing}, i, j) = 0

# U + (k ⋅ ∂κU) k̂ at cell centers
@inline function doppler_component(u::BinVelocity{1}, i, j)
    D = u.doppler
    @inbounds radial = u.κ * (u.cosφ * D.∂κUx[i, j, u.m] + u.sinφ * D.∂κUy[i, j, u.m])
    return @inbounds D.Ux[i, j, u.m] + radial * u.cosφ
end

@inline function doppler_component(u::BinVelocity{2}, i, j)
    D = u.doppler
    @inbounds radial = u.κ * (u.cosφ * D.∂κUx[i, j, u.m] + u.sinφ * D.∂κUy[i, j, u.m])
    return @inbounds D.Uy[i, j, u.m] + radial * u.sinφ
end

@inline centered_velocity(u::BinVelocity, i, j) =
    group_velocity_component(u.group_velocity, i, j, u.m, u.n) + doppler_component(u, i, j)

@inline Base.getindex(u::BinVelocity{1}, i, j, k) = (centered_velocity(u, i - u.di, j) + centered_velocity(u, i, j)) / 2
@inline Base.getindex(u::BinVelocity{2}, i, j, k) = (centered_velocity(u, i, j - u.dj) + centered_velocity(u, i, j)) / 2

#####
##### Reconstruction of wave action at the faces of spectral cells, with the WENO coefficients of spectral_weno.jl
#####

@inline periodic_index(i, N) = mod1(i, N)
@inline clamped_index(i, N) = ifelse(i < 1, 1, ifelse(i > N, N, i))

# Wave action at the wavenumber face between the cells m and m+1. The stencil shrinks to first-order
# upwind next to the ends of the bounded wavenumber coordinate.
@inline function κ_face_action(N, i, j, m, n, velocity, coefficients)
    Nκ = size(N, 4)
    has_stencil = (m - 2 >= 1) & (m + 3 <= Nκ)
    @inbounds return upwind_face_value(N[i, j, 1, clamped_index(m - 2, Nκ), n],
                                       N[i, j, 1, clamped_index(m - 1, Nκ), n],
                                       N[i, j, 1, clamped_index(m, Nκ), n],
                                       N[i, j, 1, clamped_index(m + 1, Nκ), n],
                                       N[i, j, 1, clamped_index(m + 2, Nκ), n],
                                       N[i, j, 1, clamped_index(m + 3, Nκ), n], velocity, has_stencil,
                                       coefficients, m + 1)
end

@inline direction_index(n, Nφ, periodic) = ifelse(periodic, periodic_index(n, Nφ), clamped_index(n, Nφ))

# Wave action at the direction face between the cells n and n+1
@inline function φ_face_action(N, i, j, m, n, velocity, periodic, coefficients)
    Nφ = size(N, 5)
    has_stencil = ifelse(periodic, Nφ >= 5, (n - 2 >= 1) & (n + 3 <= Nφ))
    @inbounds return upwind_face_value(N[i, j, 1, m, direction_index(n - 2, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n - 1, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n + 1, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n + 2, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n + 3, Nφ, periodic)], velocity, has_stencil,
                                       coefficients, n + 1)
end

#####
##### Refraction velocities
#####

# Rate of strain of the Doppler velocity along the wave direction: k̂ ⋅ ∇U ⋅ k̂
@inline along_wave_strain(D, i, j, m, cosφ, sinφ) =
    @inbounds cosφ^2 * D.∂xUx[i, j, m] + cosφ * sinφ * (D.∂xUy[i, j, m] + D.∂yUx[i, j, m]) + sinφ^2 * D.∂yUy[i, j, m]

# κ κ̇ = -κ² k̂ ⋅ ∇U ⋅ k̂ at the wavenumber face between the cells m and m+1, from the strains of the two cells
@inline function κ_face_flux_velocity(spectral_grid, m, strain⁻, strain⁺)
    Nκ = length(spectral_grid.κ)
    strain = (strain⁻ + strain⁺) / 2
    @inbounds κᶠ = spectral_grid.κ_faces[m + 1]
    interior_face = (m >= 1) & (m < Nκ)
    return ifelse(interior_face, -κᶠ^2 * strain, zero(strain))
end

# φ̇ = cosφ sinφ (∂x Ux - ∂y Uy) + sin²φ ∂x Uy - cos²φ ∂y Ux at the direction face between the cells n and n+1
@inline function φ_face_velocity(D, i, j, m, n)
    Nφ = length(D.cosφᶜ)
    @inbounds cosφ = D.cosφᶠ[n + 1]
    @inbounds sinφ = D.sinφᶠ[n + 1]
    φ̇ = @inbounds cosφ * sinφ * (D.∂xUx[i, j, m] - D.∂yUy[i, j, m]) + sinφ^2 * D.∂xUy[i, j, m] - cosφ^2 * D.∂yUx[i, j, m]
    interior_face = D.periodic_φ | ((n >= 1) & (n < Nφ))
    return ifelse(interior_face, φ̇, zero(φ̇))
end

#####
##### Face fluxes
#####
##### Each spectral cell exchanges wave action with its neighbors through eight faces: two in each of x, y, κ, and φ.
##### Each face flux is computed identically by the two cells that share the face, so transport conserves
##### wave action exactly. The fluxes are returned along with the inverse measure of the cell, so that
##### the tendency due to the fluxes through the faces f⁻ and f⁺ in one direction is -(F⁺ - F⁻) * measure⁻¹.
#####

# Fluxes of wave action through the faces of the spectral cell (m, n) in κ and φ
@inline function refraction_fluxes(i, j, m, n, spectral_grid, ::Nothing, N)
    FT = eltype(N)
    return zero(FT), zero(FT), zero(FT), zero(FT), one(FT), one(FT)
end

@inline function refraction_fluxes(i, j, m, n, spectral_grid, D, N)
    @inbounds begin
        cosφ = D.cosφᶜ[n]
        sinφ = D.sinφᶜ[n]
        Δφ = spectral_grid.φ_faces[n + 1] - spectral_grid.φ_faces[n]
        half_Δκ² = (spectral_grid.κ_faces[m + 1]^2 - spectral_grid.κ_faces[m]^2) / 2
    end

    # The strain of the cells m - 1, m, and m + 1 is shared by the two wavenumber faces
    Nκ = length(spectral_grid.κ)
    strain⁻ = along_wave_strain(D, i, j, clamped_index(m - 1, Nκ), cosφ, sinφ)
    strain₀ = along_wave_strain(D, i, j, m, cosφ, sinφ)
    strain⁺ = along_wave_strain(D, i, j, clamped_index(m + 1, Nκ), cosφ, sinφ)

    κκ̇⁺ = κ_face_flux_velocity(spectral_grid, m, strain₀, strain⁺)
    κκ̇⁻ = κ_face_flux_velocity(spectral_grid, m - 1, strain⁻, strain₀)
    Fκ⁺ = κκ̇⁺ * κ_face_action(N, i, j, m, n, κκ̇⁺, D.κ_weno)
    Fκ⁻ = κκ̇⁻ * κ_face_action(N, i, j, m - 1, n, κκ̇⁻, D.κ_weno)

    φ̇⁺ = φ_face_velocity(D, i, j, m, n)
    φ̇⁻ = φ_face_velocity(D, i, j, m, n - 1)
    Fφ⁺ = φ̇⁺ * φ_face_action(N, i, j, m, n, φ̇⁺, D.periodic_φ, D.φ_weno)
    Fφ⁻ = φ̇⁻ * φ_face_action(N, i, j, m, n - 1, φ̇⁻, D.periodic_φ, D.φ_weno)

    return Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, 1 / half_Δκ², 1 / Δφ
end

@inline bin_direction(grid::PolarSpectralGrid, m, n) = @inbounds (grid.κ[m], cos(grid.φ[n]), sin(grid.φ[n]))

@inline function bin_direction(grid, m, n)
    kx, ky = k_components(grid, m, n)
    κ = hypot(kx, ky)
    return κ, kx / κ, ky / κ
end

# Fluxes of wave action through the faces of the physical cell (i, j) in x and y
@inline function physical_fluxes(i, j, m, n, grid, spectral_grid, advection, group_velocity, doppler, N, di, dj)
    κ, cosφ, sinφ = bin_direction(spectral_grid, m, n)
    u = BinVelocity{1}(group_velocity.x, doppler, κ, cosφ, sinφ, m, n, di, dj)
    v = BinVelocity{2}(group_velocity.y, doppler, κ, cosφ, sinφ, m, n, di, dj)
    c = SpectralBin(N, m, n)
    k = size(grid, 3)

    Fx⁻ = _advective_tracer_flux_x(i, j, k, grid, advection, u, c)
    Fx⁺ = _advective_tracer_flux_x(i + 1, j, k, grid, advection, u, c)
    Fy⁻ = _advective_tracer_flux_y(i, j, k, grid, advection, v, c)
    Fy⁺ = _advective_tracer_flux_y(i, j + 1, k, grid, advection, v, c)

    return Fx⁻, Fx⁺, Fy⁻, Fy⁺, V⁻¹ᶜᶜᶜ(i, j, k, grid)
end

#####
##### Source terms, split into an explicit part and a damping rate λ that may be treated implicitly
#####

# Without `damping_rate` storage, the damping is explicit: S = P - λ N
@inline explicit_source(::Nothing, P, λ, N) = P - λ * N
@inline explicit_source(damping_rate, P, λ, N) = P

@inline store_damping_rate!(::Nothing, λ, i, j, m, n) = nothing
@inline store_damping_rate!(damping_rate, λ, i, j, m, n) = @inbounds damping_rate[i, j, 1, m, n] = λ

@inline function bin_source(sources, state, fields, damping_rate, N, i, j, m, n)
    P, λ = source_split(sources, state, fields, i, j, m, n)
    store_damping_rate!(damping_rate, λ, i, j, m, n)
    return @inbounds explicit_source(damping_rate, P, λ, N[i, j, 1, m, n])
end

@inline bin_source(::Nothing, state, fields, damping_rate, N, i, j, m, n) = zero(eltype(N))

#####
##### Positivity-preserving flux limiter
#####
##### A forward Euler step N + Δt G with the face fluxes F and source S keeps N ≥ 0 if no cell loses more
##### wave action than it holds. The outflow rate Q of a cell is the sum of the fluxes that leave it,
##### divided by its measure, plus the sink -min(S, 0). Every flux that leaves a cell, and its sink, are scaled by
#####
#####     r = min(1, N / (Δt Q)) ,
#####
##### so that the cell loses at most N. Fluxes are scaled by the r of the cell that they leave, which is the
##### same for both cells that share a face, so the limited transport conserves wave action exactly.
##### Gains are not limited. The first kernel also computes the unlimited tendency, which is final when no
##### cell needs limiting, as is usual for smooth spectra; otherwise a second kernel computes the limited tendency.
##### SSP-RK3 is a convex combination of forward Euler steps, so it preserves
##### positivity too. See Zalesak (1979) and Hu, Adams and Shu (2013).
#####

@inline outflow(F⁻, F⁺) = max(F⁺, zero(F⁺)) - min(F⁻, zero(F⁻))

@inline limited_flux(F, r⁻, r⁺) = F * ifelse(F >= 0, r⁻, r⁺)

@inline limiter_value(::Nothing, i, j, m, n) = 1
@inline limiter_value(r, i, j, m, n) = @inbounds r[i, j, 1, m, n]

@kernel function _compute_limiter!(r, G, N, Δt, grid, spectral_grid, advection, group_velocity, doppler, refraction,
                                   sources, source_state, fields, damping_rate, di, dj)
    i, j, m, n = @index(Global, NTuple)

    Fx⁻, Fx⁺, Fy⁻, Fy⁺, V⁻¹ = physical_fluxes(i, j, m, n, grid, spectral_grid, advection, group_velocity, doppler, N, di, dj)
    Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, κ_measure⁻¹, φ_measure⁻¹ = refraction_fluxes(i, j, m, n, spectral_grid, refraction, N)
    S = bin_source(sources, source_state, fields, damping_rate, N, i, j, m, n)

    Q = (outflow(Fx⁻, Fx⁺) + outflow(Fy⁻, Fy⁺)) * V⁻¹ +
        outflow(Fκ⁻, Fκ⁺) * κ_measure⁻¹ +
        outflow(Fφ⁻, Fφ⁺) * φ_measure⁻¹ -
        min(S, zero(S))

    FT = eltype(N)
    @inbounds Nᵢⱼ = N[i, j, 1, m, n]
    loss = Δt * Q

    # A margin of a few round-off errors ensures that N + Δt G ≥ 0 in floating point arithmetic
    margin = 1 - 16 * eps(FT)
    limited_fraction = margin * max(Nᵢⱼ, zero(FT)) / max(loss, floatmin(FT))

    # The unlimited tendency, which is final if no cell needs limiting
    transport = (Fx⁺ - Fx⁻ + Fy⁺ - Fy⁻) * V⁻¹ + (Fκ⁺ - Fκ⁻) * κ_measure⁻¹ + (Fφ⁺ - Fφ⁻) * φ_measure⁻¹

    @inbounds begin
        r[i, j, 1, m, n] = ifelse(loss > Nᵢⱼ, limited_fraction, one(FT))
        G[i, j, 1, m, n] = S - transport
    end
end

#####
##### Tendency kernel
#####

@kernel function _compute_tendency!(G, N, r, grid, spectral_grid, advection, group_velocity, doppler, refraction,
                                    sources, source_state, fields, damping_rate, di, dj)
    i, j, m, n = @index(Global, NTuple)

    Fx⁻, Fx⁺, Fy⁻, Fy⁺, V⁻¹ = physical_fluxes(i, j, m, n, grid, spectral_grid, advection, group_velocity, doppler, N, di, dj)
    Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, κ_measure⁻¹, φ_measure⁻¹ = refraction_fluxes(i, j, m, n, spectral_grid, refraction, N)
    S = bin_source(sources, source_state, fields, damping_rate, N, i, j, m, n)

    Nκ = size(N, 4)
    Nφ = size(N, 5)
    periodic_φ = periodic_directions(refraction)
    m⁻ = clamped_index(m - 1, Nκ)
    m⁺ = clamped_index(m + 1, Nκ)
    n⁻ = direction_index(n - 1, Nφ, periodic_φ)
    n⁺ = direction_index(n + 1, Nφ, periodic_φ)

    r₀ = limiter_value(r, i, j, m, n)

    transport = (limited_flux(Fx⁺, r₀, limiter_value(r, i + di, j, m, n)) -
                 limited_flux(Fx⁻, limiter_value(r, i - di, j, m, n), r₀) +
                 limited_flux(Fy⁺, r₀, limiter_value(r, i, j + dj, m, n)) -
                 limited_flux(Fy⁻, limiter_value(r, i, j - dj, m, n), r₀)) * V⁻¹ +
                (limited_flux(Fκ⁺, r₀, limiter_value(r, i, j, m⁺, n)) -
                 limited_flux(Fκ⁻, limiter_value(r, i, j, m⁻, n), r₀)) * κ_measure⁻¹ +
                (limited_flux(Fφ⁺, r₀, limiter_value(r, i, j, m, n⁺)) -
                 limited_flux(Fφ⁻, limiter_value(r, i, j, m, n⁻), r₀)) * φ_measure⁻¹

    @inbounds G[i, j, 1, m, n] = ifelse(S < 0, r₀ * S, S) - transport
end

@inline periodic_directions(::Nothing) = true
@inline periodic_directions(D) = D.periodic_φ
