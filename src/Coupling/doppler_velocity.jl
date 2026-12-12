velocity_data(u::AbstractField) = interior(u)
velocity_data(u::AbstractArray) = u

"""
    compute_doppler_velocity!(Ux, Uy, u, v, depth, κ, qtransform)

Compute the Doppler velocity ``U(x, y, κ) = ∫ u Q(z, κ) \\, dz`` from the velocity components `u`, `v`
on the grid of `qtransform`, and store it in the `(Nx, Ny, Nκ)` arrays `Ux`, `Uy`.
`depth` is a number or an `(Nx, Ny)` array.
"""
function compute_doppler_velocity!(Ux, Uy, u, v, depth, κ, qtransform::QTransform)
    grid = qtransform.grid
    worksize = (size(grid, 1), size(grid, 2), length(κ))
    launch!(architecture(grid), grid, worksize, _compute_doppler_velocity!,
            Ux, Uy, velocity_data(u), velocity_data(v), depth, κ, qtransform.z_faces, qtransform.kernel, q_cell_integral)
    return nothing
end

"""
    compute_doppler_velocity_derivative!(∂κUx, ∂κUy, u, v, depth, κ, qtransform)

Compute the derivative of the Doppler velocity with respect to ``κ``. See [`compute_doppler_velocity!`](@ref).
"""
function compute_doppler_velocity_derivative!(∂κUx, ∂κUy, u, v, depth, κ, qtransform::QTransform)
    grid = qtransform.grid
    worksize = (size(grid, 1), size(grid, 2), length(κ))
    launch!(architecture(grid), grid, worksize, _compute_doppler_velocity!,
            ∂κUx, ∂κUy, velocity_data(u), velocity_data(v), depth, κ, qtransform.z_faces, qtransform.kernel,
            q_cell_integral_κ_derivative)
    return nothing
end

@kernel function _compute_doppler_velocity!(Ux, Uy, u, v, depth, κ, z_faces, q_kernel, cell_weight)
    i, j, m = @index(Global, NTuple)
    d = depth_at(i, j, depth)
    Nz = length(z_faces) - 1
    Uxᵢⱼₘ = zero(eltype(Ux))
    Uyᵢⱼₘ = zero(eltype(Uy))

    @inbounds for k in 1:Nz
        qΔz = cell_weight(q_kernel, κ[m], z_faces[k], z_faces[k+1], d)
        Uxᵢⱼₘ += u[i, j, k] * qΔz
        Uyᵢⱼₘ += v[i, j, k] * qΔz
    end

    @inbounds Ux[i, j, m] = Uxᵢⱼₘ
    @inbounds Uy[i, j, m] = Uyᵢⱼₘ
end
