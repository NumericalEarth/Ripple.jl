"""
    integrate_spectrum(values, grid::AbstractSpectralGrid)

Integrate cell-averaged spectral `values` over `grid`. The entries of `values` are
exact averages over spectral cells, so the integral is the sum of cell averages times
cell measures rather than a point-sample quadrature.
"""
function integrate_spectrum(values::AbstractMatrix, grid::AbstractSpectralGrid)
    measures = spectral_cell_measures(grid)
    size(values) == size(measures) ||
        throw(ArgumentError("values and spectral cell measures must have matching size"))
    return sum(values .* measures)
end

@inline annular_radial_power_measure(k₁, k₂, φ₁, φ₂, p) = (φ₂ - φ₁) * (k₂^(p + 2) - k₁^(p + 2)) / (p + 2)

"""
    spectral_radial_power_measure(grid, m, n, p)

Return the exact integral ``∫∫ κ^p \\, d²k`` over the spectral cell `(m, n)`.
Polar grids support any `p > -2`; `CartesianWaveVectorGrid` supports `p ∈ (0, 1, 2)`.
"""
@inline spectral_radial_power_measure(grid::PolarSpectralGrid, m, n, p) =
    @inbounds annular_radial_power_measure(grid.κ_faces[m], grid.κ_faces[m+1],
                                           grid.φ_faces[n], grid.φ_faces[n+1], p)

@inline function cartesian_radial_first_moment_antiderivative(kx, ky)
    r = hypot(kx, ky)
    x_term = ifelse(iszero(kx), zero(r), kx^3 * asinh(ky / abs(kx)) / 6)
    y_term = ifelse(iszero(ky), zero(r), ky^3 * asinh(kx / abs(ky)) / 6)
    return kx * ky * r / 3 + x_term + y_term
end

@inline function cartesian_radial_first_moment(x₁, x₂, y₁, y₂)
    F = cartesian_radial_first_moment_antiderivative
    return F(x₂, y₂) - F(x₁, y₂) - F(x₂, y₁) + F(x₁, y₁)
end

@inline function spectral_radial_power_measure(grid::CartesianWaveVectorGrid, m, n, p)
    @inbounds begin
        x₁, x₂ = grid.kx_faces[m], grid.kx_faces[m+1]
        y₁, y₂ = grid.ky_faces[n], grid.ky_faces[n+1]
    end

    xx, xy, yy = spectral_second_moment_measures(grid, m, n)
    zeroth = spectral_cell_measure(grid, m, n)
    first = cartesian_radial_first_moment(x₁, x₂, y₁, y₂)

    return ifelse(p == 0, zeroth, ifelse(p == 1, first, xx + yy))
end

"""
    spectral_radial_power_average(grid, m, n, p)

Return the average of ``κ^p`` over the spectral cell `(m, n)`.
"""
@inline spectral_radial_power_average(grid, m, n, p) =
    spectral_radial_power_measure(grid, m, n, p) / spectral_cell_measure(grid, m, n)

"""
    spectral_frequency_power_measure(grid::FrequencyDirectionGrid, m, n, p)

Return the exact integral ``∫∫ f^p \\, d²k`` over the spectral cell `(m, n)`.
"""
@inline function spectral_frequency_power_measure(grid::FrequencyDirectionGrid, m, n, p)
    @inbounds begin
        f₁, f₂ = grid.frequency_faces[m], grid.frequency_faces[m+1]
        Δφ = grid.φ_faces[n+1] - grid.φ_faces[n]
        κ_per_f² = grid.κ_faces[m+1] / f₂^2
    end
    return Δφ * 2 * κ_per_f²^2 * (f₂^(p + 4) - f₁^(p + 4)) / (p + 4)
end

"""
    spectral_frequency_power_average(grid::FrequencyDirectionGrid, m, n, p)

Return the average of ``f^p`` over the spectral cell `(m, n)`.
"""
@inline spectral_frequency_power_average(grid, m, n, p) =
    spectral_frequency_power_measure(grid, m, n, p) / spectral_cell_measure(grid, m, n)
