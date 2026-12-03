#####
##### The wave pseudomomentum per unit mass,
#####
#####     p(x, y, z) = ∫∫ k N Q(z, κ) d²k,
#####
##### averaged over the vertical cells of a QTransform grid.
#####

function pseudomomentum_tables(N::ProductField)
    κ = spectral_table(radial_wavenumber, N.spectral_grid, eltype(N))
    kx_measure, ky_measure = spectral_table(spectral_first_moment_measures, N.spectral_grid, eltype(N))
    return (; κ, kx_measure, ky_measure)
end

function compute_pseudomomentum_cells!(px, py, N::ProductField, depth, qtransform::QTransform, cell_average)
    grid = qtransform.grid
    px_data = velocity_data(px)
    py_data = velocity_data(py)
    tables = pseudomomentum_tables(N)
    launch!(architecture(grid), grid, size(px_data), _compute_pseudomomentum_cells!,
            px_data, py_data, N.data, depth, qtransform.z_faces, tables, qtransform.kernel, cell_average)
    return px, py
end

"""
    compute_pseudomomentum_cell_integrals!(px, py, N, depth, qtransform)

Compute the vertical integral of the pseudomomentum over each cell of the `qtransform` grid.
"""
compute_pseudomomentum_cell_integrals!(px, py, N::ProductField, depth, qtransform::QTransform) =
    compute_pseudomomentum_cells!(px, py, N, depth, qtransform, false)

"""
    compute_pseudomomentum_cell_averages!(px, py, N, depth, qtransform)

Compute the average of the pseudomomentum over each cell of the `qtransform` grid.
"""
compute_pseudomomentum_cell_averages!(px, py, N::ProductField, depth, qtransform::QTransform) =
    compute_pseudomomentum_cells!(px, py, N, depth, qtransform, true)

"""
    pseudomomentum_fields(N, depth, qtransform)

Return two `CenterField`s on the `qtransform` grid with the cell-averaged components of the pseudomomentum of `N`.
"""
function pseudomomentum_fields(N::ProductField, depth, qtransform::QTransform)
    px = CenterField(qtransform.grid)
    py = CenterField(qtransform.grid)
    compute_pseudomomentum_cell_averages!(px, py, N, depth, qtransform)
    return px, py
end

"""
    compute_pseudomomentum_tendency!(∂t_px, ∂t_py, N⁺, N⁻, Δt, depth, qtransform; coefficient=1)

Compute `coefficient` times the cell-averaged pseudomomentum of ``(N⁺ - N⁻) / Δt``: the pseudomomentum
tendency between two wave action states separated by `Δt`. With `coefficient = -1`, this is the
wave-induced acceleration of the Lagrangian-mean flow in the coupled model of Vanneste and Young (2026).
"""
function compute_pseudomomentum_tendency!(∂t_px, ∂t_py, N⁺::ProductField, N⁻::ProductField, Δt, depth,
                                          qtransform::QTransform; coefficient=1)
    grid = qtransform.grid
    px_data = velocity_data(∂t_px)
    py_data = velocity_data(∂t_py)
    tables = pseudomomentum_tables(N⁺)
    FT = eltype(N⁺)
    launch!(architecture(grid), grid, size(px_data), _compute_pseudomomentum_tendency!,
            px_data, py_data, N⁺.data, N⁻.data, convert(FT, coefficient) / convert(FT, Δt),
            depth, qtransform.z_faces, tables, qtransform.kernel)
    return ∂t_px, ∂t_py
end

@kernel function _compute_pseudomomentum_cells!(px, py, N, depth, z_faces, tables, q_kernel, cell_average)
    i, j, k = @index(Global, NTuple)
    d = depth_at(i, j, depth)
    Nξ, Nη = size(tables.κ)
    pxᵢⱼₖ = zero(eltype(px))
    pyᵢⱼₖ = zero(eltype(py))

    @inbounds begin
        z₁ = z_faces[k]
        z₂ = z_faces[k+1]

        for n in 1:Nη, m in 1:Nξ
            qΔz = q_cell_integral(q_kernel, tables.κ[m, n], z₁, z₂, d)
            pxᵢⱼₖ += qΔz * N[i, j, 1, m, n] * tables.kx_measure[m, n]
            pyᵢⱼₖ += qΔz * N[i, j, 1, m, n] * tables.ky_measure[m, n]
        end

        scale = ifelse(cell_average, 1 / abs(z₂ - z₁), one(z₁))
        px[i, j, k] = pxᵢⱼₖ * scale
        py[i, j, k] = pyᵢⱼₖ * scale
    end
end

@kernel function _compute_pseudomomentum_tendency!(∂t_px, ∂t_py, N⁺, N⁻, rate, depth, z_faces, tables, q_kernel)
    i, j, k = @index(Global, NTuple)
    d = depth_at(i, j, depth)
    Nξ, Nη = size(tables.κ)
    pxᵢⱼₖ = zero(eltype(∂t_px))
    pyᵢⱼₖ = zero(eltype(∂t_py))

    @inbounds begin
        z₁ = z_faces[k]
        z₂ = z_faces[k+1]

        for n in 1:Nη, m in 1:Nξ
            qΔz = q_cell_integral(q_kernel, tables.κ[m, n], z₁, z₂, d)
            ΔN = N⁺[i, j, 1, m, n] - N⁻[i, j, 1, m, n]
            pxᵢⱼₖ += qΔz * ΔN * tables.kx_measure[m, n]
            pyᵢⱼₖ += qΔz * ΔN * tables.ky_measure[m, n]
        end

        ∂t_px[i, j, k] = pxᵢⱼₖ * rate / abs(z₂ - z₁)
        ∂t_py[i, j, k] = pyᵢⱼₖ * rate / abs(z₂ - z₁)
    end
end

#####
##### Doppler velocity induced by the pseudomomentum of the waves themselves:
#####
#####     U(κ) = ∫ p Q(z, κ) dz = ∫∫ k' N(k') [∫ Q(z, κ) Q(z, κ') dz] d²k'
#####
##### The vertical "overlap" integral of the two kernels is precomputed for each pair of wavenumbers.
#####

function q_overlap(qtransform::QTransform, z_faces, κ, m, m′, depth)
    overlap = zero(depth)
    κ_derivative_overlap = zero(depth)

    for k in 1:length(z_faces)-1
        z₁ = z_faces[k]
        z₂ = z_faces[k+1]
        Δz = abs(z₂ - z₁)
        source_weight = q_cell_integral(qtransform.kernel, κ[m′], z₁, z₂, depth)
        target_weight = q_cell_integral(qtransform.kernel, κ[m], z₁, z₂, depth)
        target_derivative = q_cell_integral_κ_derivative(qtransform.kernel, κ[m], z₁, z₂, depth)
        overlap += target_weight * source_weight / Δz
        κ_derivative_overlap += target_derivative * source_weight / Δz
    end

    return overlap, κ_derivative_overlap
end

function q_overlap_tables(qtransform::QTransform, κ, depth::Number, FT)
    z_faces = convert(Array{FT}, Array(qtransform.z_faces))
    κ = convert(Array{FT}, Array(κ))
    Nκ = length(κ)
    overlaps = [q_overlap(qtransform, z_faces, κ, m, m′, convert(FT, depth)) for m in 1:Nκ, m′ in 1:Nκ]
    return table_on_architecture(architecture(qtransform.grid), FT, overlaps)
end

function q_overlap_tables(qtransform::QTransform, κ, depth::AbstractMatrix, FT)
    z_faces = convert(Array{FT}, Array(qtransform.z_faces))
    κ = convert(Array{FT}, Array(κ))
    depth = convert(Array{FT}, Array(depth))
    Nx, Ny = size(depth)
    Nκ = length(κ)
    overlaps = [q_overlap(qtransform, z_faces, κ, m, m′, depth[i, j]) for i in 1:Nx, j in 1:Ny, m in 1:Nκ, m′ in 1:Nκ]
    return table_on_architecture(architecture(qtransform.grid), FT, overlaps)
end

@inline overlap_at(overlap::AbstractArray{<:Any, 2}, i, j, m, m′) = @inbounds overlap[m, m′]
@inline overlap_at(overlap::AbstractArray{<:Any, 4}, i, j, m, m′) = @inbounds overlap[i, j, m, m′]

@kernel function _compute_pseudomomentum_doppler_velocity!(Ux, Uy, ∂κUx, ∂κUy, N, tables)
    i, j, m = @index(Global, NTuple)
    Nκ, Nφ = size(tables.kx_measure)
    FT = eltype(Ux)
    Uxᵢⱼₘ = zero(FT)
    Uyᵢⱼₘ = zero(FT)
    ∂κUxᵢⱼₘ = zero(FT)
    ∂κUyᵢⱼₘ = zero(FT)

    @inbounds for n in 1:Nφ, m′ in 1:Nκ
        Nᵢⱼ = N[i, j, 1, m′, n]
        overlap = overlap_at(tables.overlap, i, j, m, m′)
        κ_derivative_overlap = overlap_at(tables.κ_derivative_overlap, i, j, m, m′)
        Uxᵢⱼₘ += overlap * Nᵢⱼ * tables.kx_measure[m′, n]
        Uyᵢⱼₘ += overlap * Nᵢⱼ * tables.ky_measure[m′, n]
        ∂κUxᵢⱼₘ += κ_derivative_overlap * Nᵢⱼ * tables.kx_measure[m′, n]
        ∂κUyᵢⱼₘ += κ_derivative_overlap * Nᵢⱼ * tables.ky_measure[m′, n]
    end

    @inbounds begin
        Ux[i, j, m] = Uxᵢⱼₘ
        Uy[i, j, m] = Uyᵢⱼₘ
        ∂κUx[i, j, m] = ∂κUxᵢⱼₘ
        ∂κUy[i, j, m] = ∂κUyᵢⱼₘ
    end
end
