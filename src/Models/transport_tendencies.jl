#####
##### Transport of wave action in physical and spectral space, in flux form:
#####
#####     ∂t N = - ∇ₓ ⋅ (c N) - (1/κ) ∂κ (κ κ̇ N) - ∂φ (φ̇ N)
#####
##### Physical transport uses Oceananigans' advective fluxes: each spectral bin is a tracer that is
##### advected by the velocity c = (cᵍ + k ⋅ ∂κU) k̂ + U, where cᵍ is the intrinsic group speed and U is
##### the Doppler velocity. Spectral transport, or refraction, by currents and by bathymetry (see bathymetric_refraction.jl)
##### uses fifth-order WENO reconstruction on the non-uniform spectral grid.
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

# Equivalent to `periodic_index(i, N)` for -3N < i ≤ 4N, which includes the WENO stencils of all direction faces,
# but without the integer division of `mod1`, which is slow on GPUs
@inline wrap_once(i, N) = ifelse(i < 1, i + N, ifelse(i > N, i - N, i))
@inline nearby_periodic_index(i, N) = wrap_once(wrap_once(wrap_once(i, N), N), N)

@inline direction_index(n, Nφ, periodic) = ifelse(periodic, nearby_periodic_index(n, Nφ), clamped_index(n, Nφ))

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
##### Refraction velocities, due to currents and to bathymetry
#####

# Rate of strain of the Doppler velocity along the wave direction: k̂ ⋅ ∇U ⋅ k̂
@inline along_wave_strain(D, i, j, m, cosφ, sinφ) =
    @inbounds cosφ^2 * D.∂xUx[i, j, m] + cosφ * sinφ * (D.∂xUy[i, j, m] + D.∂yUx[i, j, m]) + sinφ^2 * D.∂yUy[i, j, m]

# κ κ̇ = -κ² k̂ ⋅ ∇U ⋅ k̂ due to currents at the wavenumber face κᶠ between the cells m and m+1
@inline current_κκ̇(::Nothing, spectral_grid, i, j, m, κᶠ, cosφ, sinφ) = zero(κᶠ)

@inline function current_κκ̇(D, spectral_grid, i, j, m, κᶠ, cosφ, sinφ)
    Nκ = length(spectral_grid.κ)
    strain⁻ = along_wave_strain(D, i, j, clamped_index(m, Nκ), cosφ, sinφ)
    strain⁺ = along_wave_strain(D, i, j, clamped_index(m + 1, Nκ), cosφ, sinφ)
    return -κᶠ^2 * (strain⁻ + strain⁺) / 2
end

# κ κ̇ at the wavenumber face between the cells m and m+1; the first and last faces carry no flux
@inline function κ_face_flux_velocity(R, spectral_grid, i, j, m, cosφ, sinφ)
    Nκ = length(spectral_grid.κ)
    @inbounds κᶠ = spectral_grid.κ_faces[clamped_index(m + 1, Nκ + 1)]
    κκ̇ = current_κκ̇(R.currents, spectral_grid, i, j, m, κᶠ, cosφ, sinφ) +
         bathymetric_κκ̇(R.bathymetry, i, j, κᶠ, cosφ, sinφ)
    interior_face = (m >= 1) & (m < Nκ)
    return ifelse(interior_face, κκ̇, zero(κκ̇))
end

# φ̇ = cosφ sinφ (∂x Ux - ∂y Uy) + sin²φ ∂x Uy - cos²φ ∂y Ux due to currents
@inline current_φ̇(::Nothing, i, j, m, cosφ, sinφ) = 0

@inline current_φ̇(D, i, j, m, cosφ, sinφ) =
    @inbounds cosφ * sinφ * (D.∂xUx[i, j, m] - D.∂yUy[i, j, m]) + sinφ^2 * D.∂xUy[i, j, m] - cosφ^2 * D.∂yUx[i, j, m]

# φ̇ at the direction face between the cells n and n+1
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

#####
##### Face fluxes
#####
##### Each spectral cell exchanges wave action with its neighbors through eight faces: two in each of x, y, κ, and φ.
##### Each face flux is computed once, by a kernel over the faces in each direction, and stored in `TransportFluxes`.
##### The two cells that share a face thus see the same flux, so transport conserves wave action exactly.
##### The tendency due to the fluxes through the faces f⁻ and f⁺ in one direction is -(F⁺ - F⁻) * measure⁻¹.
#####

"""
    TransportFluxes

Storage for the fluxes of wave action through the faces of the cells of the product grid, of sizes
`(Nx+1, Ny, Nξ, Nη)` in `x`, `(Nx, Ny+1, Nξ, Nη)` in `y`, `(Nx, Ny, Nξ+1, Nη)` in `κ`, and `(Nx, Ny, Nξ, Nη+1)`
in `φ`, together with the `source` of each cell, which the flux limiter needs twice. Fluxes are `nothing`
in directions without transport. The flux through the face below the cell `(i, j, m, n)` in each direction
is stored at the index `(i, j, m, n)`. `limiting` is set to 1 when any cell needs its fluxes to be limited.
"""
struct TransportFluxes{X, Y, K, P, S, L}
    x :: X
    y :: Y
    κ :: K
    φ :: P
    source :: S
    limiting :: L
end

Adapt.adapt_structure(to, F::TransportFluxes) =
    TransportFluxes(adapt(to, F.x), adapt(to, F.y), adapt(to, F.κ), adapt(to, F.φ), adapt(to, F.source),
                    adapt(to, F.limiting))

function transport_fluxes(grid, spectral_grid, horizontal_advection, refraction, FT)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    Nξ, Nη = coordinate_size(spectral_grid)
    physical = !isnothing(horizontal_advection)
    spectral = !isnothing(refraction)
    x = physical ? zeros(arch, FT, Nx + 1, Ny, Nξ, Nη) : nothing
    y = physical ? zeros(arch, FT, Nx, Ny + 1, Nξ, Nη) : nothing
    κ = spectral ? zeros(arch, FT, Nx, Ny, Nξ + 1, Nη) : nothing
    φ = spectral ? zeros(arch, FT, Nx, Ny, Nξ, Nη + 1) : nothing
    source = zeros(arch, FT, Nx, Ny, Nξ, Nη)
    limiting = zeros(arch, Int32, 1)
    return TransportFluxes(x, y, κ, φ, source, limiting)
end

#####
##### Fluxes through the faces of spectral cells in κ and φ
#####

# Flux κ κ̇ N through the wavenumber face between the cells m and m+1
@inline function κ_face_flux(R, spectral_grid, N, i, j, m, n)
    directions = R.directions
    @inbounds cosφ = directions.cosφᶜ[n]
    @inbounds sinφ = directions.sinφᶜ[n]
    κκ̇ = κ_face_flux_velocity(R, spectral_grid, i, j, m, cosφ, sinφ)
    return κκ̇ * κ_face_action(N, i, j, m, n, κκ̇, directions.κ_weno)
end

# Flux φ̇ N through the direction face between the cells n and n+1
@inline function φ_face_flux(R, spectral_grid, N, i, j, m, n)
    directions = R.directions
    φ̇ = φ_face_velocity(R, spectral_grid, i, j, m, n)
    return φ̇ * φ_face_action(N, i, j, m, n, φ̇, directions.periodic_φ, directions.φ_weno)
end

@inline function refraction_measures(i, j, m, n, spectral_grid)
    @inbounds begin
        Δφ = spectral_grid.φ_faces[n + 1] - spectral_grid.φ_faces[n]
        half_Δκ² = (spectral_grid.κ_faces[m + 1]^2 - spectral_grid.κ_faces[m]^2) / 2
    end
    return 1 / half_Δκ², 1 / Δφ
end

# Fluxes of wave action through the faces of the spectral cell (m, n) in κ and φ,
# along with the inverse measures of the cell in κ and φ
@inline function refraction_fluxes(i, j, m, n, spectral_grid, ::Nothing, N)
    FT = eltype(N)
    return zero(FT), zero(FT), zero(FT), zero(FT), one(FT), one(FT)
end

@inline function refraction_fluxes(i, j, m, n, spectral_grid, R, N)
    Fκ⁻ = κ_face_flux(R, spectral_grid, N, i, j, m - 1, n)
    Fκ⁺ = κ_face_flux(R, spectral_grid, N, i, j, m, n)
    Fφ⁻ = φ_face_flux(R, spectral_grid, N, i, j, m, n - 1)
    Fφ⁺ = φ_face_flux(R, spectral_grid, N, i, j, m, n)
    return Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, refraction_measures(i, j, m, n, spectral_grid)...
end

@inline bin_direction(grid::PolarSpectralGrid, m, n) = @inbounds (grid.κ[m], cos(grid.φ[n]), sin(grid.φ[n]))

@inline function bin_direction(grid, m, n)
    kx, ky = k_components(grid, m, n)
    κ = hypot(kx, ky)
    return κ, kx / κ, ky / κ
end

#####
##### Physical fluxes, with upwind fluxes through Bounded horizontal boundaries
#####
##### Oceananigans' advection schemes interpolate the wave action symmetrically across a boundary face,
##### which, with halos that mirror the interior, would carry the interior wave action into the domain where
##### the velocity points inward. Instead, the flux through a boundary face is upwind: wave action leaves
##### with its interior value, and enters with the value `Nᵇ` of the boundary spectrum. Faces next to land
##### carry no flux, because the velocity vanishes there.
#####

@inline upwind_flux(A, velocity, upstream_left, upstream_right) =
    A * (max(velocity, 0) * upstream_left + min(velocity, 0) * upstream_right)

# Flux through the x-face i, which is a boundary face if i == 1 or i == Nx + 1
@inline x_flux(i, j, k, grid, topology, advection, u, c, Nᵇ) = _advective_tracer_flux_x(i, j, k, grid, advection, u, c)
@inline y_flux(i, j, k, grid, topology, advection, v, c, Nᵇ) = _advective_tracer_flux_y(i, j, k, grid, advection, v, c)

@inline function x_flux(i, j, k, grid, ::Type{Bounded}, advection, u, c, Nᵇ)
    Nx = size(grid, 1)
    interior_flux = _advective_tracer_flux_x(i, j, k, grid, advection, u, c)
    @inbounds begin
        west = upwind_flux(Axᶠᶜᶜ(i, j, k, grid), u[i, j, k], Nᵇ, c[i, j, k])
        east = upwind_flux(Axᶠᶜᶜ(i, j, k, grid), u[i, j, k], c[i - 1, j, k], Nᵇ)
    end
    return ifelse(i == 1, west, ifelse(i == Nx + 1, east, interior_flux))
end

@inline function y_flux(i, j, k, grid, ::Type{Bounded}, advection, v, c, Nᵇ)
    Ny = size(grid, 2)
    interior_flux = _advective_tracer_flux_y(i, j, k, grid, advection, v, c)
    @inbounds begin
        south = upwind_flux(Ayᶜᶠᶜ(i, j, k, grid), v[i, j, k], Nᵇ, c[i, j, k])
        north = upwind_flux(Ayᶜᶠᶜ(i, j, k, grid), v[i, j, k], c[i, j - 1, k], Nᵇ)
    end
    return ifelse(j == 1, south, ifelse(j == Ny + 1, north, interior_flux))
end

#####
##### Face flux kernels
#####

@kernel function _compute_x_fluxes!(Fx, N, grid, spectral_grid, advection, group_velocity, doppler, wet,
                                    boundary_action, di, dj)
    i, j, m, n = @index(Global, NTuple)
    κ, cosφ, sinφ = bin_direction(spectral_grid, m, n)
    u = BinVelocity{1}(group_velocity.x, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
    c = SpectralBin(N, m, n)
    TX, _, _ = topology(grid)
    @inbounds Nᵇ = boundary_action[m, n]
    @inbounds Fx[i, j, m, n] = x_flux(i, j, size(grid, 3), grid, TX, advection, u, c, Nᵇ)
end

@kernel function _compute_y_fluxes!(Fy, N, grid, spectral_grid, advection, group_velocity, doppler, wet,
                                    boundary_action, di, dj)
    i, j, m, n = @index(Global, NTuple)
    κ, cosφ, sinφ = bin_direction(spectral_grid, m, n)
    v = BinVelocity{2}(group_velocity.y, doppler, wet, κ, cosφ, sinφ, m, n, di, dj)
    c = SpectralBin(N, m, n)
    _, TY, _ = topology(grid)
    @inbounds Nᵇ = boundary_action[m, n]
    @inbounds Fy[i, j, m, n] = y_flux(i, j, size(grid, 3), grid, TY, advection, v, c, Nᵇ)
end

# The flux through the face below the cell m in κ, and n in φ
@kernel function _compute_κ_fluxes!(Fκ, N, spectral_grid, R)
    i, j, m, n = @index(Global, NTuple)
    @inbounds Fκ[i, j, m, n] = κ_face_flux(R, spectral_grid, N, i, j, m - 1, n)
end

@kernel function _compute_φ_fluxes!(Fφ, N, spectral_grid, R)
    i, j, m, n = @index(Global, NTuple)
    @inbounds Fφ[i, j, m, n] = φ_face_flux(R, spectral_grid, N, i, j, m, n - 1)
end

compute_physical_fluxes!(::Nothing, ::Nothing, N, grid, spectral_grid, advection, group_velocity, doppler, wet,
                         boundary_action, di, dj) = nothing

function compute_physical_fluxes!(Fx, Fy, N, grid, spectral_grid, advection, group_velocity, doppler, wet,
                                  boundary_action, di, dj)
    arch = architecture(grid)
    launch!(arch, grid, size(Fx), _compute_x_fluxes!, Fx, N, grid, spectral_grid, advection, group_velocity,
            doppler, wet, boundary_action, di, dj)
    launch!(arch, grid, size(Fy), _compute_y_fluxes!, Fy, N, grid, spectral_grid, advection, group_velocity,
            doppler, wet, boundary_action, di, dj)
    return nothing
end

compute_refraction_fluxes!(::Nothing, ::Nothing, N, grid, spectral_grid, R) = nothing

function compute_refraction_fluxes!(Fκ, Fφ, N, grid, spectral_grid, R)
    arch = architecture(grid)
    launch!(arch, grid, size(Fκ), _compute_κ_fluxes!, Fκ, N, spectral_grid, R)
    launch!(arch, grid, size(Fφ), _compute_φ_fluxes!, Fφ, N, spectral_grid, R)
    return nothing
end

# Stored fluxes through the faces of the cell (i, j, m, n), and the inverse measures of the cell
@inline function stored_physical_fluxes(i, j, m, n, grid, Fx, Fy)
    @inbounds begin
        Fx⁻ = Fx[i, j, m, n]
        Fx⁺ = Fx[i + 1, j, m, n]
        Fy⁻ = Fy[i, j, m, n]
        Fy⁺ = Fy[i, j + 1, m, n]
    end
    return Fx⁻, Fx⁺, Fy⁻, Fy⁺, V⁻¹ᶜᶜᶜ(i, j, size(grid, 3), grid)
end

@inline function stored_physical_fluxes(i, j, m, n, grid, ::Nothing, ::Nothing)
    FT = eltype(grid)
    return zero(FT), zero(FT), zero(FT), zero(FT), one(FT)
end

@inline function stored_refraction_fluxes(i, j, m, n, grid, spectral_grid, Fκ, Fφ)
    @inbounds begin
        Fκ⁻ = Fκ[i, j, m, n]
        Fκ⁺ = Fκ[i, j, m + 1, n]
        Fφ⁻ = Fφ[i, j, m, n]
        Fφ⁺ = Fφ[i, j, m, n + 1]
    end
    return Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, refraction_measures(i, j, m, n, spectral_grid)...
end

@inline function stored_refraction_fluxes(i, j, m, n, grid, spectral_grid, ::Nothing, ::Nothing)
    FT = eltype(grid)
    return zero(FT), zero(FT), zero(FT), zero(FT), one(FT), one(FT)
end

#####
##### Source terms, split into an explicit part and a damping rate λ that may be treated implicitly
#####

# Without `damping_rate` storage, the damping is explicit: S = P - λ N
@inline explicit_source(::Nothing, P, λ, N) = P - λ * N
@inline explicit_source(damping_rate, P, λ, N) = P

@inline store_damping_rate!(::Nothing, λ, i, j, m, n) = nothing
@inline store_damping_rate!(damping_rate, λ, i, j, m, n) = @inbounds damping_rate[i, j, 1, m, n] = λ

# There are no waves, and no sources, over land
@inline function bin_source(sources, state, fields, damping_rate, wet, N, i, j, m, n)
    P, λ = source_split(sources, state, fields, i, j, m, n)
    wet_cell = is_wet(wet, i, j)
    λ = ifelse(wet_cell, λ, zero(λ))
    store_damping_rate!(damping_rate, λ, i, j, m, n)
    S = @inbounds explicit_source(damping_rate, P, λ, N[i, j, 1, m, n])
    return ifelse(wet_cell, S, zero(S))
end

@inline bin_source(::Nothing, state, fields, damping_rate, wet, N, i, j, m, n) = zero(eltype(N))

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
##### Gains are not limited. The first kernel computes the unlimited tendency, which is final when no
##### cell needs limiting, as is usual for smooth spectra; otherwise a second kernel computes the limited tendency
##### from the stored face fluxes and sources. SSP-RK3 is a convex combination of forward Euler steps, so it
##### preserves positivity too. See Zalesak (1979) and Hu, Adams and Shu (2013).
#####

@inline outflow(F⁻, F⁺) = max(F⁺, zero(F⁺)) - min(F⁻, zero(F⁻))

@inline limited_flux(F, r⁻, r⁺) = F * ifelse(F >= 0, r⁻, r⁺)

##### Wave action that enters through an open boundary comes from outside the domain, where it is not limited.
#####

@inline limiter_value(::Nothing, i, j, m, n, grid) = 1

@inline function limiter_value(r, i, j, m, n, grid)
    Nx, Ny, _ = size(grid)
    TX, TY, _ = topology(grid)
    outside = ((TX === Bounded) & ((i < 1) | (i > Nx))) | ((TY === Bounded) & ((j < 1) | (j > Ny)))
    @inbounds rᵢⱼ = r[i, j, 1, m, n]
    return ifelse(outside, one(rᵢⱼ), rᵢⱼ)
end

@inline store_limiter!(::Nothing, limiting, i, j, m, n, loss, available, limited_fraction) = nothing

# Every cell that needs limiting sets the same flag, so the race between cells is benign
@inline function store_limiter!(r, limiting, i, j, m, n, loss, available, limited_fraction)
    needs_limiting = loss > available
    @inbounds r[i, j, 1, m, n] = ifelse(needs_limiting, limited_fraction, one(limited_fraction))
    if needs_limiting
        @inbounds limiting[1] = 1
    end
    return nothing
end

# The unlimited tendency and, if `r` is not `nothing`, the limiter
@kernel function _compute_unlimited_tendency!(G, r, S, N, Δt, fluxes, grid, spectral_grid, wet,
                                              sources, source_state, fields, damping_rate)
    i, j, m, n = @index(Global, NTuple)

    Fx⁻, Fx⁺, Fy⁻, Fy⁺, V⁻¹ = stored_physical_fluxes(i, j, m, n, grid, fluxes.x, fluxes.y)
    Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, κ_measure⁻¹, φ_measure⁻¹ =
        stored_refraction_fluxes(i, j, m, n, grid, spectral_grid, fluxes.κ, fluxes.φ)
    Sᵢⱼ = bin_source(sources, source_state, fields, damping_rate, wet, N, i, j, m, n)

    Q = (outflow(Fx⁻, Fx⁺) + outflow(Fy⁻, Fy⁺)) * V⁻¹ +
        outflow(Fκ⁻, Fκ⁺) * κ_measure⁻¹ +
        outflow(Fφ⁻, Fφ⁺) * φ_measure⁻¹ -
        min(Sᵢⱼ, zero(Sᵢⱼ))

    FT = eltype(N)
    @inbounds Nᵢⱼ = N[i, j, 1, m, n]
    loss = Δt * Q

    # A margin of a few round-off errors ensures that N + Δt G ≥ 0 in floating point arithmetic.
    # The margin is lost where the action, the limiter, or the limited fluxes are close to underflow,
    # so action that is negligibly small, and fractions smaller than eps, may not leave the cell at all.
    margin = 1 - 16 * eps(FT)
    available = ifelse(Nᵢⱼ < floatmin(FT) / eps(FT)^2, zero(FT), Nᵢⱼ)
    limited_fraction = margin * available / max(loss, floatmin(FT))
    limited_fraction = ifelse(limited_fraction < eps(FT), zero(FT), limited_fraction)

    transport = (Fx⁺ - Fx⁻ + Fy⁺ - Fy⁻) * V⁻¹ + (Fκ⁺ - Fκ⁻) * κ_measure⁻¹ + (Fφ⁺ - Fφ⁻) * φ_measure⁻¹
    tendency = Sᵢⱼ - transport

    store_limiter!(r, fluxes.limiting, i, j, m, n, loss, available, limited_fraction)

    @inbounds begin
        S[i, j, m, n] = Sᵢⱼ
        G[i, j, 1, m, n] = ifelse(is_wet(wet, i, j), tendency, zero(tendency))
    end
end

# The tendency with the fluxes and sinks of each cell scaled by its limiter r
@kernel function _compute_limited_tendency!(G, r, S, fluxes, grid, spectral_grid, wet, periodic_φ, di, dj)
    i, j, m, n = @index(Global, NTuple)

    Fx⁻, Fx⁺, Fy⁻, Fy⁺, V⁻¹ = stored_physical_fluxes(i, j, m, n, grid, fluxes.x, fluxes.y)
    Fκ⁻, Fκ⁺, Fφ⁻, Fφ⁺, κ_measure⁻¹, φ_measure⁻¹ =
        stored_refraction_fluxes(i, j, m, n, grid, spectral_grid, fluxes.κ, fluxes.φ)
    @inbounds Sᵢⱼ = S[i, j, m, n]

    Nκ = size(G, 4)
    Nφ = size(G, 5)
    m⁻ = clamped_index(m - 1, Nκ)
    m⁺ = clamped_index(m + 1, Nκ)
    n⁻ = direction_index(n - 1, Nφ, periodic_φ)
    n⁺ = direction_index(n + 1, Nφ, periodic_φ)

    r₀ = limiter_value(r, i, j, m, n, grid)

    transport = (limited_flux(Fx⁺, r₀, limiter_value(r, i + di, j, m, n, grid)) -
                 limited_flux(Fx⁻, limiter_value(r, i - di, j, m, n, grid), r₀) +
                 limited_flux(Fy⁺, r₀, limiter_value(r, i, j + dj, m, n, grid)) -
                 limited_flux(Fy⁻, limiter_value(r, i, j - dj, m, n, grid), r₀)) * V⁻¹ +
                (limited_flux(Fκ⁺, r₀, limiter_value(r, i, j, m⁺, n, grid)) -
                 limited_flux(Fκ⁻, limiter_value(r, i, j, m⁻, n, grid), r₀)) * κ_measure⁻¹ +
                (limited_flux(Fφ⁺, r₀, limiter_value(r, i, j, m, n⁺, grid)) -
                 limited_flux(Fφ⁻, limiter_value(r, i, j, m, n⁻, grid), r₀)) * φ_measure⁻¹

    tendency = ifelse(Sᵢⱼ < 0, r₀ * Sᵢⱼ, Sᵢⱼ) - transport
    @inbounds G[i, j, 1, m, n] = ifelse(is_wet(wet, i, j), tendency, zero(tendency))
end

@inline periodic_directions(::Nothing) = true
@inline periodic_directions(R) = R.directions.periodic_φ
