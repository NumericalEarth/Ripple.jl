#####
##### Spectral peaks. Peaks are located at the maximum of the density of the variance spectrum,
##### rather than of cell-integrated action, so that they are not biased on non-uniform grids and agree
##### with the peak of the frequency spectrum E(f). Peaks of one-dimensional spectra are refined by fitting
##### a parabola through the density at the peak cell and its two neighbors.
#####

"""
    BandPeak{dims}(data, weights, widths, coordinates, transform, refine)

Kernel function for the peak of the one-dimensional spectral density

```math
D_ℓ = \\frac{1}{Δξ_ℓ} ∑ N w,
```

where the sum is over `dims` (`dims = 2` sums over direction and returns a peak in the radial
coordinate; `dims = 1` sums over the radial coordinate and returns a peak in direction),
`w` are the cell integrals of ``σ ∝ \\sqrt{κ}`` (so that ``N w`` is proportional to the variance in each cell), and `Δξ_ℓ` are the `widths` of the bands.
The kernel returns `transform(ξ★)`, where `ξ★` is the coordinate of the largest ``D_ℓ``.
If `refine` is true, `ξ★` is the vertex of the parabola through the density at the peak band and its neighbors.
"""
struct BandPeak{dims, D, W, B, C, T}
    data :: D
    weights :: W
    widths :: B
    coordinates :: C
    transform :: T
    refine :: Bool

    BandPeak{dims}(data::D, weights::W, widths::B, coordinates::C, transform::T, refine) where {dims, D, W, B, C, T} =
        new{dims, D, W, B, C, T}(data, weights, widths, coordinates, transform, refine)
end

Adapt.adapt_structure(to, p::BandPeak{dims}) where dims =
    BandPeak{dims}(adapt(to, p.data), adapt(to, p.weights), adapt(to, p.widths), adapt(to, p.coordinates),
                   p.transform, p.refine)

@inline function band_integral(p::BandPeak{2}, i, j, ℓ)
    total = zero(eltype(p.data))
    @inbounds for n in 1:size(p.weights, 2)
        total += p.data[i, j, 1, ℓ, n] * p.weights[ℓ, n]
    end
    return total
end

@inline function band_integral(p::BandPeak{1}, i, j, ℓ)
    total = zero(eltype(p.data))
    @inbounds for m in 1:size(p.weights, 1)
        total += p.data[i, j, 1, m, ℓ] * p.weights[m, ℓ]
    end
    return total
end

# Vertex of the parabola through (ξ₁, D₁), (ξ₂, D₂), (ξ₃, D₃), where D₂ is the largest
@inline function parabolic_vertex(ξ₁, ξ₂, ξ₃, D₁, D₂, D₃)
    a = ξ₂ - ξ₁
    b = ξ₂ - ξ₃
    numerator = a^2 * (D₂ - D₃) - b^2 * (D₂ - D₁)
    denominator = a * (D₂ - D₃) - b * (D₂ - D₁)
    ξ★ = ξ₂ - numerator / (2 * ifelse(denominator == 0, one(denominator), denominator))
    ξ★ = ifelse(denominator == 0, ξ₂, ξ★)
    return clamp(ξ★, min(ξ₁, ξ₃), max(ξ₁, ξ₃))
end

@inline function (p::BandPeak)(i, j, k, grid)
    Nℓ = length(p.widths)
    FT = eltype(p.data)
    peak = typemin(FT)
    peak_band = 1
    previous = zero(FT)
    left = zero(FT)
    right = zero(FT)

    @inbounds for ℓ in 1:Nℓ
        density = band_integral(p, i, j, ℓ) / p.widths[ℓ]
        right = ifelse(ℓ == peak_band + 1, density, right)
        larger = density > peak
        left = ifelse(larger, previous, left)
        right = ifelse(larger, zero(FT), right)
        peak_band = ifelse(larger, ℓ, peak_band)
        peak = ifelse(larger, density, peak)
        previous = density
    end

    interior_peak = p.refine & (peak_band > 1) & (peak_band < Nℓ)
    @inbounds begin
        ξ₁ = p.coordinates[max(peak_band - 1, 1)]
        ξ₂ = p.coordinates[peak_band]
        ξ₃ = p.coordinates[min(peak_band + 1, Nℓ)]
    end
    ξ★ = ifelse(interior_peak, parabolic_vertex(ξ₁, ξ₂, ξ₃, left, peak, right), ξ₂)

    return p.transform(ξ★)
end

"""
    CellPeak(data, scale, values)

Kernel function that returns `values[m, n]` in the spectral cell with the largest `N * scale`.
"""
struct CellPeak{D, S, V}
    data :: D
    scale :: S
    values :: V
end

Adapt.adapt_structure(to, p::CellPeak) = CellPeak(adapt(to, p.data), adapt(to, p.scale), adapt(to, p.values))

@inline function (p::CellPeak)(i, j, k, grid)
    Nξ, Nη = size(p.values)
    FT = eltype(p.data)
    peak = typemin(FT)
    peak_value = zero(eltype(p.values))
    @inbounds for n in 1:Nη, m in 1:Nξ
        density = p.data[i, j, 1, m, n] * p.scale[m, n]
        larger = density > peak
        peak = ifelse(larger, density, peak)
        peak_value = ifelse(larger, p.values[m, n], peak_value)
    end
    return peak_value
end

host_vector(FT, v) = convert(Array{FT}, Array(v))

# Peaks are peaks of the variance spectrum, whose density in each cell is ∝ σ N with σ ∝ √κ.
# The deep-water energy measures ∫ σ d²k are exact over polar cells; `g` scales all of them equally.
variance_weights(N) = deep_water_energy_measures(N, default_gravitational_acceleration)

function band_peak(N::ProductField, dims, centers, faces, transform; refine=true)
    FT = eltype(N)
    arch = architecture(N.spectral_grid)
    widths = on_architecture(arch, diff(host_vector(FT, faces)))
    coordinates = on_architecture(arch, host_vector(FT, centers))
    peak = BandPeak{dims}(N.data, variance_weights(N), widths, coordinates, transform, refine)
    return spectral_reduction(peak, N)
end

function cell_peak(N::ProductField, values)
    scale = spectral_table((grid, m, n) -> sqrt(radial_wavenumber(grid, m, n)), N.spectral_grid, eltype(N))
    return spectral_reduction(CellPeak(N.data, scale, values), N)
end

# The radial peak of polar spectra is the peak of the variance density per unit frequency,
# located with the coordinate s = √κ ∝ σ, and transformed to `f(κ) = f(s²)`.
struct SquaredArgument{F}
    func :: F
end

@inline (t::SquaredArgument)(s) = t.func(s^2)

struct DeepWaterPhaseSpeed{FT}
    gravitational_acceleration :: FT
end

@inline (c::DeepWaterPhaseSpeed)(κ) = sqrt(c.gravitational_acceleration / κ)

radial_peak(f, N::ProductField, grid::PolarSpectralGrid) =
    band_peak(N, 2, sqrt.(host_vector(eltype(N), grid.κ)), sqrt.(host_vector(eltype(N), grid.κ_faces)), SquaredArgument(f))

radial_peak(f, N::ProductField, grid) =
    cell_peak(N, spectral_table((grid, m, n) -> f(radial_wavenumber(grid, m, n)), grid, eltype(N)))

"""
    peak_wavenumber(N::ProductField)

Return a `Field` for the wavenumber magnitude at the peak of the variance spectrum.
On polar grids, this is the wavenumber of the peak of the frequency spectrum ``E(f)``,
located with parabolic refinement so that it is not biased on non-uniform grids.
"""
peak_wavenumber(N::ProductField) = radial_peak(identity, N, N.spectral_grid)

"""
    peak_direction(N::ProductField)

Return a `Field` for the direction (in radians) at the peak of the spectrum.
"""
peak_direction(N::ProductField) = peak_direction(N, N.spectral_grid)
# Directions are periodic, so the direction peak is not refined
peak_direction(N, grid::PolarSpectralGrid) = band_peak(N, 1, grid.φ, grid.φ_faces, identity; refine=false)
peak_direction(N, grid) = cell_peak(N, spectral_table(spectral_direction, grid, eltype(N)))

"""
    deep_water_peak_phase_speed(N::ProductField; gravitational_acceleration=9.81)

Return a `Field` for the deep-water phase speed ``\\sqrt{g / κ}`` at the [`peak_wavenumber`](@ref).
"""
function deep_water_peak_phase_speed(N::ProductField; gravitational_acceleration=default_gravitational_acceleration)
    g = convert(eltype(N), gravitational_acceleration)
    return radial_peak(DeepWaterPhaseSpeed(g), N, N.spectral_grid)
end

"""
    wave_age(N::ProductField, wind; time=0, gravitational_acceleration=9.81)

Return a `Field` for the wave age: the [`deep_water_peak_phase_speed`](@ref) divided by the wind speed.
`wind` may be a number, an array with the horizontal size of `N`, a `Field`, or a function `wind(x, y, time)`.
"""
function wave_age(N::ProductField, wind; time=0, gravitational_acceleration=default_gravitational_acceleration)
    phase_speed = deep_water_peak_phase_speed(N; gravitational_acceleration)
    return Field(phase_speed / wind_speed_operand(wind, N.grid, time))
end

wind_speed_operand(wind::Number, grid, time) = wind
wind_speed_operand(wind::AbstractField, grid, time) = wind

function wind_speed_operand(wind, grid, time)
    speed = Field(surface_location, grid; indices=surface_indices(grid))
    set!(speed, wind_speed_values(wind, grid, time))
    return speed
end

wind_speed_values(wind::AbstractArray, grid, time) = reshape(wind, size(wind, 1), size(wind, 2), 1)
wind_speed_values(wind, grid, time) = horizontal_function((x, y, kx, ky) -> wind(x, y, time), nothing, nothing, grid)

"""
    peak_frequency(N::ProductField)

Return a `Field` for the frequency at the peak of the direction-integrated spectrum.
Requires a `FrequencyDirectionGrid`.
"""
function peak_frequency(N::ProductField)
    require_frequency_direction_grid(N.spectral_grid, "peak_frequency")
    grid = N.spectral_grid
    return band_peak(N, 2, grid.frequency, grid.frequency_faces, identity)
end

"""
    peak_period(N::ProductField)

Return a `Field` for the inverse of the [`peak_frequency`](@ref). Requires a `FrequencyDirectionGrid`.
"""
function peak_period(N::ProductField)
    require_frequency_direction_grid(N.spectral_grid, "peak_period")
    grid = N.spectral_grid
    return band_peak(N, 2, grid.frequency, grid.frequency_faces, inv)
end
