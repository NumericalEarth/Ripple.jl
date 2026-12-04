#####
##### Transport of wave action in physical and spectral space, in flux form:
#####
#####     ∂t N = - ∇ₓ ⋅ (c N) - (1/κ) ∂κ (κ κ̇ N) - ∂φ (φ̇ N)
#####
##### where κ̇ and φ̇ include refraction by currents and by bathymetry (see bathymetric_refraction.jl).
##### Physical transport uses Oceananigans' advection schemes: each spectral bin is a tracer that is
##### advected by the velocity c = (cᵍ + k ⋅ ∂κU) k̂ + U, where cᵍ is the intrinsic group speed and U is
##### the Doppler velocity. Spectral transport, or refraction, uses fifth-order WENO reconstruction.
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
    BinVelocity{dim}(group_velocity, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)

The component `dim` of the velocity that advects the spectral cell `(m, n)` in physical space,
evaluated on cell faces by averaging the two adjacent cell centers. The velocity vanishes on faces
next to land, where the `wet` mask is zero.
"""
struct BinVelocity{dim, C, D, W, FT}
    group_velocity :: C
    doppler :: D
    wet :: W
    κ :: FT
    cosφ :: FT
    sinφ :: FT
    m :: Int
    n :: Int
    di :: Int
    dj :: Int

    BinVelocity{dim}(group_velocity::C, doppler::D, wet::W, κ::FT, cosφ, sinφ, m, n, di, dj) where {dim, C, D, W, FT} =
        new{dim, C, D, W, FT}(group_velocity, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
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

@inline function Base.getindex(u::BinVelocity{1}, i, j, k)
    velocity = (centered_velocity(u, i - u.di, j) + centered_velocity(u, i, j)) / 2
    wet_face = is_wet(u.wet, i - u.di, j) & is_wet(u.wet, i, j)
    return ifelse(wet_face, velocity, zero(velocity))
end

@inline function Base.getindex(u::BinVelocity{2}, i, j, k)
    velocity = (centered_velocity(u, i, j - u.dj) + centered_velocity(u, i, j)) / 2
    wet_face = is_wet(u.wet, i, j - u.dj) & is_wet(u.wet, i, j)
    return ifelse(wet_face, velocity, zero(velocity))
end

#####
##### Fifth-order WENO reconstruction (Jiang and Shu, 1996) for spectral advection
#####

@inline function weno5_reconstruction(ψ₋₂, ψ₋₁, ψ₀, ψ₊₁, ψ₊₂)
    FT = typeof(ψ₀)
    ε = 10^4 * eps(FT)

    p₀ = ( 2 * ψ₋₂ - 7 * ψ₋₁ + 11 * ψ₀) / 6
    p₁ = (-ψ₋₁ + 5 * ψ₀ + 2 * ψ₊₁) / 6
    p₂ = ( 2 * ψ₀ + 5 * ψ₊₁ - ψ₊₂) / 6

    β₀ = 13 * (ψ₋₂ - 2 * ψ₋₁ + ψ₀)^2 / 12 + (ψ₋₂ - 4 * ψ₋₁ + 3 * ψ₀)^2 / 4
    β₁ = 13 * (ψ₋₁ - 2 * ψ₀ + ψ₊₁)^2 / 12 + (ψ₋₁ - ψ₊₁)^2 / 4
    β₂ = 13 * (ψ₀ - 2 * ψ₊₁ + ψ₊₂)^2 / 12 + (3 * ψ₀ - 4 * ψ₊₁ + ψ₊₂)^2 / 4

    α₀ = 1 / (10 * (ε + β₀)^2)
    α₁ = 6 / (10 * (ε + β₁)^2)
    α₂ = 3 / (10 * (ε + β₂)^2)

    return (α₀ * p₀ + α₁ * p₁ + α₂ * p₂) / (α₀ + α₁ + α₂)
end

"""
    upwind_face_value(ψ₋₂, ψ₋₁, ψ₀, ψ₊₁, ψ₊₂, ψ₊₃, velocity, has_stencil)

Return the upwind-biased reconstruction of `ψ` at the face between `ψ₀` and `ψ₊₁`: fifth-order WENO
if `has_stencil`, and first-order upwind otherwise.
"""
@inline function upwind_face_value(ψ₋₂, ψ₋₁, ψ₀, ψ₊₁, ψ₊₂, ψ₊₃, velocity, has_stencil)
    rightward = velocity >= 0

    # The stencil is mirrored for leftward velocities
    a = ifelse(rightward, ψ₋₂, ψ₊₃)
    b = ifelse(rightward, ψ₋₁, ψ₊₂)
    c = ifelse(rightward, ψ₀, ψ₊₁)
    d = ifelse(rightward, ψ₊₁, ψ₀)
    e = ifelse(rightward, ψ₊₂, ψ₋₁)

    return ifelse(has_stencil, weno5_reconstruction(a, b, c, d, e), c)
end

@inline periodic_index(i, N) = mod1(i, N)
@inline clamped_index(i, N) = ifelse(i < 1, 1, ifelse(i > N, N, i))

# Wave action at the wavenumber face between the cells m and m+1. The stencil shrinks to first-order
# upwind next to the ends of the bounded wavenumber coordinate.
@inline function κ_face_action(N, i, j, m, n, velocity)
    Nκ = size(N, 4)
    has_stencil = (m - 2 >= 1) & (m + 3 <= Nκ)
    @inbounds return upwind_face_value(N[i, j, 1, clamped_index(m - 2, Nκ), n],
                                       N[i, j, 1, clamped_index(m - 1, Nκ), n],
                                       N[i, j, 1, clamped_index(m, Nκ), n],
                                       N[i, j, 1, clamped_index(m + 1, Nκ), n],
                                       N[i, j, 1, clamped_index(m + 2, Nκ), n],
                                       N[i, j, 1, clamped_index(m + 3, Nκ), n], velocity, has_stencil)
end

@inline direction_index(n, Nφ, periodic) = ifelse(periodic, periodic_index(n, Nφ), clamped_index(n, Nφ))

# Wave action at the direction face between the cells n and n+1
@inline function φ_face_action(N, i, j, m, n, velocity, periodic)
    Nφ = size(N, 5)
    has_stencil = ifelse(periodic, Nφ >= 5, (n - 2 >= 1) & (n + 3 <= Nφ))
    @inbounds return upwind_face_value(N[i, j, 1, m, direction_index(n - 2, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n - 1, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n + 1, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n + 2, Nφ, periodic)],
                                       N[i, j, 1, m, direction_index(n + 3, Nφ, periodic)], velocity, has_stencil)
end

#####
##### Refraction velocities
#####

# Rate of strain of the Doppler velocity along the wave direction: k̂ ⋅ ∇U ⋅ k̂
@inline along_wave_strain(D, i, j, m, cosφ, sinφ) =
    @inbounds cosφ^2 * D.∂xUx[i, j, m] + cosφ * sinφ * (D.∂xUy[i, j, m] + D.∂yUx[i, j, m]) + sinφ^2 * D.∂yUy[i, j, m]

# κ κ̇ = -κ² k̂ ⋅ ∇U ⋅ k̂ due to currents at the wavenumber face between the cells m and m+1
@inline current_κκ̇(::Nothing, spectral_grid, i, j, m, κᶠ, cosφ, sinφ) = zero(κᶠ)

@inline function current_κκ̇(D, spectral_grid, i, j, m, κᶠ, cosφ, sinφ)
    Nκ = length(spectral_grid.κ)
    m⁻ = clamped_index(m, Nκ)
    m⁺ = clamped_index(m + 1, Nκ)
    strain = (along_wave_strain(D, i, j, m⁻, cosφ, sinφ) + along_wave_strain(D, i, j, m⁺, cosφ, sinφ)) / 2
    return -κᶠ^2 * strain
end

# κ κ̇ at the wavenumber face between the cells m and m+1, due to currents and bathymetry
@inline function κ_face_flux_velocity(R, spectral_grid, i, j, m, cosφ, sinφ)
    Nκ = length(spectral_grid.κ)
    @inbounds κᶠ = spectral_grid.κ_faces[m + 1]
    κκ̇ = current_κκ̇(R.currents, spectral_grid, i, j, m, κᶠ, cosφ, sinφ) +
         bathymetric_κκ̇(R.bathymetry, i, j, κᶠ, cosφ, sinφ)
    interior_face = (m >= 1) & (m < Nκ)
    return ifelse(interior_face, κκ̇, zero(κκ̇))
end

# φ̇ = cosφ sinφ (∂x Ux - ∂y Uy) + sin²φ ∂x Uy - cos²φ ∂y Ux due to currents
@inline current_φ̇(::Nothing, i, j, m, cosφ, sinφ) = 0

@inline current_φ̇(D, i, j, m, cosφ, sinφ) =
    @inbounds cosφ * sinφ * (D.∂xUx[i, j, m] - D.∂yUy[i, j, m]) + sinφ^2 * D.∂xUy[i, j, m] - cosφ^2 * D.∂yUx[i, j, m]

# φ̇ at the direction face between the cells n and n+1, due to currents and bathymetry
@inline function φ_face_velocity(R, spectral_grid, i, j, m, n)
    directions = R.directions
    Nφ = length(directions.cosφᶜ)
    @inbounds cosφ = directions.cosφᶠ[n + 1]
    @inbounds sinφ = directions.sinφᶠ[n + 1]
    @inbounds κ = spectral_grid.κ[m]
    φ̇ = current_φ̇(R.currents, i, j, m, cosφ, sinφ) + bathymetric_φ̇(R.bathymetry, i, j, κ, cosφ, sinφ)
    interior_face = directions.periodic_φ | ((n >= 1) & (n < Nφ))
    return ifelse(interior_face, φ̇, zero(φ̇))
end

@inline refraction_tendency(i, j, m, n, spectral_grid, ::Nothing, N) = 0

@inline function refraction_tendency(i, j, m, n, spectral_grid, R, N)
    @inbounds begin
        cosφ = R.directions.cosφᶜ[n]
        sinφ = R.directions.sinφᶜ[n]
        Δφ = spectral_grid.φ_faces[n + 1] - spectral_grid.φ_faces[n]
        half_Δκ² = (spectral_grid.κ_faces[m + 1]^2 - spectral_grid.κ_faces[m]^2) / 2
    end

    κκ̇⁺ = κ_face_flux_velocity(R, spectral_grid, i, j, m, cosφ, sinφ)
    κκ̇⁻ = κ_face_flux_velocity(R, spectral_grid, i, j, m - 1, cosφ, sinφ)
    κ_flux⁺ = κκ̇⁺ * κ_face_action(N, i, j, m, n, κκ̇⁺)
    κ_flux⁻ = κκ̇⁻ * κ_face_action(N, i, j, m - 1, n, κκ̇⁻)

    periodic_φ = R.directions.periodic_φ
    φ̇⁺ = φ_face_velocity(R, spectral_grid, i, j, m, n)
    φ̇⁻ = φ_face_velocity(R, spectral_grid, i, j, m, n - 1)
    φ_flux⁺ = φ̇⁺ * φ_face_action(N, i, j, m, n, φ̇⁺, periodic_φ)
    φ_flux⁻ = φ̇⁻ * φ_face_action(N, i, j, m, n - 1, φ̇⁻, periodic_φ)

    return -(κ_flux⁺ - κ_flux⁻) / half_Δκ² - (φ_flux⁺ - φ_flux⁻) / Δφ
end

#####
##### Upwind fluxes through Bounded horizontal boundaries
#####

# Oceananigans' advection schemes interpolate the wave action symmetrically across a boundary face,
# which, with halos that mirror the interior, carries the interior wave action into the domain where
# the velocity points inward. We replace the boundary flux with the upwind flux: wave action leaves
# with its interior value, and enters with the value `Nᵇ` of the boundary spectrum.
@inline upwind_flux(A, velocity, upstream_left, upstream_right) =
    A * (max(velocity, 0) * upstream_left + min(velocity, 0) * upstream_right)

@inline x_boundary_flux_correction(i, j, k, grid, topology, advection, u, c, Nᵇ) = zero(grid)
@inline y_boundary_flux_correction(i, j, k, grid, topology, advection, v, c, Nᵇ) = zero(grid)

@inline function x_boundary_flux_correction(i, j, k, grid, ::Type{Bounded}, advection, u, c, Nᵇ)
    Nx = size(grid, 1)
    @inbounds begin
        west = upwind_flux(Axᶠᶜᶜ(1, j, k, grid), u[1, j, k], Nᵇ, c[1, j, k]) -
               _advective_tracer_flux_x(1, j, k, grid, advection, u, c)
        east = _advective_tracer_flux_x(Nx + 1, j, k, grid, advection, u, c) -
               upwind_flux(Axᶠᶜᶜ(Nx + 1, j, k, grid), u[Nx + 1, j, k], c[Nx, j, k], Nᵇ)
    end
    correction = ifelse(i == 1, west, zero(west)) + ifelse(i == Nx, east, zero(east))
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * correction
end

@inline function y_boundary_flux_correction(i, j, k, grid, ::Type{Bounded}, advection, v, c, Nᵇ)
    Ny = size(grid, 2)
    @inbounds begin
        south = upwind_flux(Ayᶜᶠᶜ(i, 1, k, grid), v[i, 1, k], Nᵇ, c[i, 1, k]) -
                _advective_tracer_flux_y(i, 1, k, grid, advection, v, c)
        north = _advective_tracer_flux_y(i, Ny + 1, k, grid, advection, v, c) -
                upwind_flux(Ayᶜᶠᶜ(i, Ny + 1, k, grid), v[i, Ny + 1, k], c[i, Ny, k], Nᵇ)
    end
    correction = ifelse(j == 1, south, zero(south)) + ifelse(j == Ny, north, zero(north))
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * correction
end

@inline function boundary_flux_correction(i, j, k, grid, advection, velocities, c, Nᵇ)
    return x_boundary_flux_correction(i, j, k, grid, topology(grid, 1), advection, velocities.u, c, Nᵇ) +
           y_boundary_flux_correction(i, j, k, grid, topology(grid, 2), advection, velocities.v, c, Nᵇ)
end

@inline boundary_flux_correction(i, j, k, grid, ::Nothing, velocities, c, Nᵇ) = zero(grid)

#####
##### Tendency kernel
#####

@inline bin_direction(grid::PolarSpectralGrid, m, n) = @inbounds (grid.κ[m], cos(grid.φ[n]), sin(grid.φ[n]))

@inline function bin_direction(grid, m, n)
    kx, ky = k_components(grid, m, n)
    κ = hypot(kx, ky)
    return κ, kx / κ, ky / κ
end

@kernel function _compute_tendency!(G, N, grid, spectral_grid, advection, group_velocity, doppler, wet, refraction,
                                    sources, source_state, fields, boundary_action, di, dj)
    i, j, m, n = @index(Global, NTuple)

    κ, cosφ, sinφ = bin_direction(spectral_grid, m, n)
    u = BinVelocity{1}(group_velocity.x, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
    v = BinVelocity{2}(group_velocity.y, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
    velocities = (; u, v, w = ZeroField(eltype(grid)))
    c = SpectralBin(N, m, n)
    k = size(grid, 3)

    Nᵇ = @inbounds boundary_action[m, n]
    transport = -div_Uc(i, j, k, grid, advection, velocities, c) +
                boundary_flux_correction(i, j, k, grid, advection, velocities, c, Nᵇ)
    refraction_term = refraction_tendency(i, j, m, n, spectral_grid, refraction, N)
    source = bin_source_tendency(sources, source_state, fields, i, j, m, n)

    tendency = transport + refraction_term + source
    @inbounds G[i, j, 1, m, n] = ifelse(is_wet(wet, i, j), tendency, zero(tendency))
end

@inline bin_source_tendency(::Nothing, state, fields, i, j, m, n) = 0
@inline bin_source_tendency(sources, state, fields, i, j, m, n) = source_tendency(sources, state, fields, i, j, m, n)
