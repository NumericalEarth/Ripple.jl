"""
    SpatialAveraging(; αs=0.5, αn=0.5)

Alleviation of the "garden sprinkler effect" by the spatial averaging of Tolman (2002). After each time step,
the wave action in each spectral cell is replaced by the average of four values interpolated bilinearly
at the corners of a rectangle, aligned with the propagation direction, with half-widths

```math
L_s = α_s Δc_g Δt \\qquad \\text{and} \\qquad L_n = α_n c_g Δφ Δt
```

along and across the propagation direction. Here ``Δc_g`` is the difference of the deep-water group speed
across a spectral cell and ``Δφ`` is the directional width of the cell. This mimics the dispersion of the
continuous spectrum that a discrete spectral cell represents.

`SpatialAveraging` requires a polar spectral grid with uniform ``Δφ`` and a horizontally-uniform physical grid.
"""
struct SpatialAveraging{FT, T, F}
    αs :: FT
    αn :: FT
    tables :: T
    scratch :: F
end

SpatialAveraging(; αs=0.5, αn=0.5) = SpatialAveraging(promote(float(αs), float(αn))..., nothing, nothing)

Base.summary(s::SpatialAveraging) = string("SpatialAveraging(αs=", s.αs, ", αn=", s.αn, ")")
Base.show(io::IO, s::SpatialAveraging) = print(io, summary(s))

materialize_propagation_smoothing(::Nothing, action, g) = nothing

function materialize_propagation_smoothing(smoothing::SpatialAveraging, action, g)
    spectral_grid = action.spectral_grid
    spectral_grid isa PolarSpectralGrid ||
        throw(ArgumentError("SpatialAveraging requires a PolarWaveVectorGrid or FrequencyDirectionGrid"))

    FT = eltype(action)
    arch = architecture(action)
    κ = Array(spectral_grid.κ)
    φ = Array(spectral_grid.φ)
    Nκ = length(κ)

    group_speed = @. sqrt(g / κ) / 2
    group_speed_difference = [abs(group_speed[max(m - 1, 1)] - group_speed[min(m + 1, Nκ)]) / 2 for m in 1:Nκ]

    tables = (group_speed = on_architecture(arch, convert(Array{FT}, group_speed)),
              group_speed_difference = on_architecture(arch, convert(Array{FT}, group_speed_difference)),
              cosφ = on_architecture(arch, convert(Array{FT}, cos.(φ))),
              sinφ = on_architecture(arch, convert(Array{FT}, sin.(φ))),
              Δφ = convert(FT, first(Array(coordinate_spacings(spectral_grid, 2)))))

    return SpatialAveraging(convert(FT, smoothing.αs), convert(FT, smoothing.αn), tables, similar(action))
end

"""
    apply_propagation_smoothing!(model, smoothing, Δt)

Smooth the wave action of `model` after a time step of `Δt`.
"""
apply_propagation_smoothing!(model, ::Nothing, Δt) = nothing

function apply_propagation_smoothing!(model, smoothing::SpatialAveraging, Δt)
    grid = model.grid
    N = model.action
    Ñ = smoothing.scratch
    # The rectangle has no extent in Flat directions
    Δx⁻¹ = topology(grid, 1) === Flat ? zero(eltype(N)) : 1 / uniform_spacing(grid, 1)
    Δy⁻¹ = topology(grid, 2) === Flat ? zero(eltype(N)) : 1 / uniform_spacing(grid, 2)
    periodic_x = topology(grid, 1) === Periodic
    periodic_y = topology(grid, 2) === Periodic

    launch!(architecture(grid), grid, size(N), _average_over_propagation_rectangle!,
            Ñ.data, N.data, smoothing.tables, smoothing.αs, smoothing.αn, convert(eltype(N), Δt),
            Δx⁻¹, Δy⁻¹, size(grid, 1), size(grid, 2), periodic_x, periodic_y)

    copyto!(N, Ñ)

    return nothing
end

@inline wrapped_index(i, N, periodic) = ifelse(periodic, periodic_index(i, N), clamped_index(i, N))

@kernel function _average_over_propagation_rectangle!(Ñ, N, tables, αs, αn, Δt, Δx⁻¹, Δy⁻¹, Nx, Ny, periodic_x, periodic_y)
    i, j, m, n = @index(Global, NTuple)

    @inbounds begin
        Ls = αs * tables.group_speed_difference[m] * Δt
        Ln = αn * tables.group_speed[m] * tables.Δφ * Δt
        cosφ = tables.cosφ[n]
        sinφ = tables.sinφ[n]
    end

    # Half-widths of the averaging rectangle in index space
    Ls_x = Ls * cosφ * Δx⁻¹
    Ls_y = Ls * sinφ * Δy⁻¹
    Ln_x = -Ln * sinφ * Δx⁻¹
    Ln_y = Ln * cosφ * Δy⁻¹

    total = zero(eltype(Ñ))

    @inbounds for s₁ in (-1, 1), s₂ in (-1, 1)
        x = i + s₁ * Ls_x + s₂ * Ln_x
        y = j + s₁ * Ls_y + s₂ * Ln_y
        i₀ = unsafe_trunc(Int, floor(x))
        j₀ = unsafe_trunc(Int, floor(y))
        wx = x - i₀
        wy = y - j₀

        i₁ = wrapped_index(i₀ + 1, Nx, periodic_x)
        j₁ = wrapped_index(j₀ + 1, Ny, periodic_y)
        i₀ = wrapped_index(i₀, Nx, periodic_x)
        j₀ = wrapped_index(j₀, Ny, periodic_y)

        total += (1 - wx) * (1 - wy) * N[i₀, j₀, 1, m, n] + wx * (1 - wy) * N[i₁, j₀, 1, m, n] +
                 (1 - wx) * wy * N[i₀, j₁, 1, m, n] + wx * wy * N[i₁, j₁, 1, m, n]
    end

    @inbounds Ñ[i, j, 1, m, n] = total / 4
end
