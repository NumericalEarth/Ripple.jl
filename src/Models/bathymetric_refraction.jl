#####
##### Refraction and shoaling over variable bathymetry
#####
##### Over a water column of depth d(x, y), the intrinsic frequency σ(κ, d) = √(g κ tanh(κ d)) varies in space,
##### and the wavevector changes at the rate
#####
#####     k̇ = -∂σ/∂d ∇d ,    where    ∂σ/∂d = κ σ / sinh(2 κ d) .
#####
##### In polar coordinates k = κ (cos φ, sin φ), the components of k̇ are
#####
#####     κ̇ = -∂σ/∂d (cos φ ∂x d + sin φ ∂y d) ,
#####     φ̇ = (∂σ/∂d / κ) (sin φ ∂x d - cos φ ∂y d) .
#####

"""
    BathymetricRefraction

The water depth `depth`, its horizontal gradients `∂x_depth`, `∂y_depth` at cell centers,
the gravitational acceleration `g`, and the `directions` of the spectral grid (see `spectral_directions`),
all of which determine the refraction of waves by bathymetry. The depth arrays have size `(Nx, Ny)`.
"""
struct BathymetricRefraction{A, FT, R}
    depth :: A
    ∂x_depth :: A
    ∂y_depth :: A
    g :: FT
    directions :: R
end

Adapt.adapt_structure(to, b::BathymetricRefraction) =
    BathymetricRefraction(adapt(to, b.depth), adapt(to, b.∂x_depth), adapt(to, b.∂y_depth), b.g,
                          adapt(to, b.directions))

Base.summary(::BathymetricRefraction) = "BathymetricRefraction"

# Uniform depth does not refract waves, and neither does a model without spectral advection
bathymetric_refraction(depth, grid, spectral_grid, spectral_advection, g) = nothing
bathymetric_refraction(depth::AbstractField, grid, spectral_grid, ::Nothing, g) = nothing

function bathymetric_refraction(depth::AbstractField, grid, spectral_grid, spectral_advection, g)
    spectral_grid isa PolarWaveVectorGrid ||
        throw(ArgumentError("refraction by variable depth requires a PolarWaveVectorGrid; " *
                            "use `spectral_advection = nothing` to neglect it"))

    arch = architecture(grid)
    FT = eltype(grid)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)

    fill_halo_regions!(depth)
    ∂x_depth = zeros(arch, FT, Nx, Ny)
    ∂y_depth = zeros(arch, FT, Nx, Ny)
    launch!(arch, grid, (Nx, Ny), _compute_depth_gradients!, ∂x_depth, ∂y_depth, depth, grid, min(Hx, 1), min(Hy, 1))

    depth_array = zeros(arch, FT, Nx, Ny)
    depth_array .= depth_values(depth)

    directions = spectral_directions(spectral_grid, arch, FT)

    return BathymetricRefraction(depth_array, ∂x_depth, ∂y_depth, g, directions)
end

# Centered differences between neighboring cell centers; `di` and `dj` are zero in Flat directions
@kernel function _compute_depth_gradients!(∂x_depth, ∂y_depth, depth, grid, di, dj)
    i, j = @index(Global, NTuple)
    Δx = Δxᶠᶜᶜ(i, j, 1, grid) + Δxᶠᶜᶜ(i + 1, j, 1, grid)
    Δy = Δyᶜᶠᶜ(i, j, 1, grid) + Δyᶜᶠᶜ(i, j + 1, 1, grid)

    @inbounds begin
        ∂x_depth[i, j] = ifelse(di == 0, zero(Δx), (depth[i + di, j, 1] - depth[i - di, j, 1]) / Δx)
        ∂y_depth[i, j] = ifelse(dj == 0, zero(Δy), (depth[i, j + dj, 1] - depth[i, j - dj, 1]) / Δy)
    end
end

"""
    depth_derivative_of_frequency(κ, depth, g)

Return ``∂σ/∂d = g κ² \\mathrm{sech}²(κ d) / 2σ`` for the dispersion relation ``σ² = g κ \\tanh(κ d)``.
"""
@inline function depth_derivative_of_frequency(κ, depth, g)
    μ = κ * depth
    σ = sqrt(g * κ * tanh(μ))
    ∂σ∂d = g * κ^2 / (2 * σ * cosh(μ)^2)
    # Land, where the depth is zero, has no waves
    return ifelse(depth > 0, ∂σ∂d, zero(∂σ∂d))
end

# κ κ̇ due to bathymetry at the wavenumber face κᶠ, in the direction (cosφ, sinφ)
@inline bathymetric_κκ̇(::Nothing, i, j, κᶠ, cosφ, sinφ) = zero(κᶠ)

@inline function bathymetric_κκ̇(b::BathymetricRefraction, i, j, κᶠ, cosφ, sinφ)
    @inbounds begin
        d = b.depth[i, j]
        along_wave_slope = cosφ * b.∂x_depth[i, j] + sinφ * b.∂y_depth[i, j]
    end
    # The wavenumber face at κ = 0 carries no flux
    ∂σ∂d = ifelse(κᶠ > 0, depth_derivative_of_frequency(κᶠ, d, b.g), zero(κᶠ))
    return -κᶠ * ∂σ∂d * along_wave_slope
end

# φ̇ due to bathymetry at the wavenumber κ, on the direction face (cosφ, sinφ)
@inline bathymetric_φ̇(::Nothing, i, j, κ, cosφ, sinφ) = zero(κ)

@inline function bathymetric_φ̇(b::BathymetricRefraction, i, j, κ, cosφ, sinφ)
    @inbounds begin
        d = b.depth[i, j]
        cross_wave_slope = sinφ * b.∂x_depth[i, j] - cosφ * b.∂y_depth[i, j]
    end
    return depth_derivative_of_frequency(κ, d, b.g) / κ * cross_wave_slope
end
