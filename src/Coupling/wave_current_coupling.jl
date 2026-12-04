"""
    WaveCurrentCoupling

Storage for the coupling of waves to the Lagrangian-mean `velocities`, following Vanneste and Young (2026):

- `Ux`, `Uy`: the Doppler velocity ``U(x, y, κ) = ∫ u^L Q(z, κ) \\, dz``, which advects wave action in physical space;
- `∂κUx`, `∂κUy`: its derivative with respect to wavenumber magnitude;
- `∂xUx`, `∂yUx`, `∂xUy`, `∂yUy`: its horizontal gradients, which refract wave action in spectral space.

All are arrays of size `(Nx, Ny, Nκ)`.
"""
struct WaveCurrentCoupling{V, Q, D, A, S, R, T}
    velocities :: V
    qtransform :: Q
    depth :: D
    Ux :: A
    Uy :: A
    ∂κUx :: A
    ∂κUy :: A
    ∂xUx :: S
    ∂yUx :: S
    ∂xUy :: S
    ∂yUy :: S
    directions :: R
    tables :: T
end

WaveCurrentCoupling(::Nothing, grid, spectral_grid, depth) = nothing

function WaveCurrentCoupling(velocities, grid, spectral_grid, depth)
    spectral_grid isa PolarWaveVectorGrid ||
        throw(ArgumentError("coupling waves to currents requires a PolarWaveVectorGrid"))

    depth isa InfiniteDepth &&
        throw(ArgumentError("coupling waves to currents requires a finite depth for the Q-transform, " *
                            "and the same depth must determine the dispersion relation. Omit `depth` " *
                            "to use the depth of the grid of the velocities, or give a finite `depth`."))

    arch = architecture(grid)
    FT = eltype(grid)
    qtransform = QTransform(QKernel(FT), q_grid(velocities, grid, spectral_grid, depth))
    size(qtransform.grid)[1:2] == size(grid)[1:2] ||
        throw(ArgumentError("the velocity grid must match the model grid in the horizontal"))

    q_depth = q_projection_depth(depth)
    Nx, Ny, _ = size(grid)
    Nκ, Nφ = coordinate_size(spectral_grid)
    doppler_velocities = ntuple(_ -> horizontal_array(grid, FT, Nκ), 4)
    gradients = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nκ), 4)

    directions = spectral_directions(spectral_grid, arch, FT)
    tables = coupling_tables(velocities, qtransform, spectral_grid, q_depth, FT)

    return WaveCurrentCoupling(velocities, qtransform, q_depth, doppler_velocities..., gradients..., directions, tables)
end

"""
    spectral_directions(spectral_grid, arch, FT)

Return a `NamedTuple` with the cosines and sines of the direction centers (`cosφᶜ`, `sinφᶜ`) and faces
(`cosφᶠ`, `sinφᶠ`) of the polar `spectral_grid`, and whether the directions span the circle (`periodic_φ`).
"""
function spectral_directions(spectral_grid, arch, FT)
    φᶜ = Array(spectral_grid.φ)
    φᶠ = Array(spectral_grid.φ_faces)
    table(values) = on_architecture(arch, convert(Array{FT}, values))
    # Directions that do not span the circle are bounded by faces through which there is no flux
    periodic_φ = φᶠ[end] - φᶠ[1] ≈ 2π
    return (cosφᶜ = table(cos.(φᶜ)), sinφᶜ = table(sin.(φᶜ)),
            cosφᶠ = table(cos.(φᶠ)), sinφᶠ = table(sin.(φᶠ)), periodic_φ = periodic_φ)
end

coupling_tables(::PrescribedVelocities, qtransform, spectral_grid, depth, FT) = nothing

function coupling_tables(::PseudomomentumVelocities, qtransform, spectral_grid, depth, FT)
    kx_measure, ky_measure = spectral_table(spectral_first_moment_measures, spectral_grid, FT)
    overlap, κ_derivative_overlap = q_overlap_tables(qtransform, spectral_grid.κ, depth, FT)
    return (; kx_measure, ky_measure, overlap, κ_derivative_overlap)
end

const PrescribedCurrentCoupling = WaveCurrentCoupling{<:PrescribedVelocities}
const PseudomomentumCoupling = WaveCurrentCoupling{<:PseudomomentumVelocities}

Base.summary(c::WaveCurrentCoupling) = string("WaveCurrentCoupling with ", nameof(typeof(c.velocities)))
Base.show(io::IO, c::WaveCurrentCoupling) = print(io, summary(c))

"""
    update_coupling!(coupling, N, grid, spectral_grid)

Recompute the Doppler velocity and its gradients from the velocities of `coupling` and the wave action `N`.
"""
update_coupling!(::Nothing, N, grid, spectral_grid) = nothing

# Velocities on staggered grids are interpolated to cell centers
centered_velocity(u::AbstractArray) = u
centered_velocity(u::Field{Center, Center, Center}) = u
centered_velocity(u::AbstractField) = compute!(Field(@at (Center, Center, Center) u))

function update_coupling!(coupling::PrescribedCurrentCoupling, N, grid, spectral_grid)
    u = centered_velocity(coupling.velocities.u)
    v = centered_velocity(coupling.velocities.v)
    κ = spectral_grid.κ
    compute_doppler_velocity!(coupling.Ux, coupling.Uy, u, v, coupling.depth, κ, coupling.qtransform)
    compute_doppler_velocity_derivative!(coupling.∂κUx, coupling.∂κUy, u, v, coupling.depth, κ, coupling.qtransform)
    finalize_doppler_velocity!(coupling, grid)
    return nothing
end

function update_coupling!(coupling::PseudomomentumCoupling, N, grid, spectral_grid)
    Nx, Ny, _ = size(grid)
    Nκ = length(spectral_grid.κ)
    launch!(architecture(grid), grid, (Nx, Ny, Nκ), _compute_pseudomomentum_doppler_velocity!,
            coupling.Ux, coupling.Uy, coupling.∂κUx, coupling.∂κUy, N.data, coupling.tables)
    finalize_doppler_velocity!(coupling, grid)
    return nothing
end

# Fill halos and compute the horizontal gradients of the Doppler velocity
function finalize_doppler_velocity!(coupling, grid)
    fill_horizontal_halos!(coupling.Ux, grid)
    fill_horizontal_halos!(coupling.Uy, grid)
    fill_horizontal_halos!(coupling.∂κUx, grid)
    fill_horizontal_halos!(coupling.∂κUy, grid)

    Hx, Hy, _ = halo_size(grid)
    launch!(architecture(grid), grid, size(coupling.∂xUx), _compute_doppler_velocity_gradients!,
            coupling.∂xUx, coupling.∂yUx, coupling.∂xUy, coupling.∂yUy, coupling.Ux, coupling.Uy, grid,
            min(Hx, 1), min(Hy, 1))

    return nothing
end

# Centered differences between the neighboring cell centers; `di` and `dj` are zero in Flat directions
@kernel function _compute_doppler_velocity_gradients!(∂xUx, ∂yUx, ∂xUy, ∂yUy, Ux, Uy, grid, di, dj)
    i, j, m = @index(Global, NTuple)
    Δx = Δxᶠᶜᶜ(i, j, 1, grid) + Δxᶠᶜᶜ(i + 1, j, 1, grid)
    Δy = Δyᶜᶠᶜ(i, j, 1, grid) + Δyᶜᶠᶜ(i, j + 1, 1, grid)

    @inbounds begin
        ∂xUx[i, j, m] = (Ux[i + di, j, m] - Ux[i - di, j, m]) / Δx
        ∂yUx[i, j, m] = (Ux[i, j + dj, m] - Ux[i, j - dj, m]) / Δy
        ∂xUy[i, j, m] = (Uy[i + di, j, m] - Uy[i - di, j, m]) / Δx
        ∂yUy[i, j, m] = (Uy[i, j + dj, m] - Uy[i, j - dj, m]) / Δy
    end
end
