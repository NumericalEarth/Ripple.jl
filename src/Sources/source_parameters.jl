#####
##### Source term parameters may be numbers, horizontal arrays, or functions of (x, y, t), (x, y), or (t).
#####

"""
    SourceFunction{S}(func)

A function-valued source parameter with signature `S`: `:xyt` for `func(x, y, t)`,
`:xy` for `func(x, y)`, and `:t` for `func(t)`.
"""
struct SourceFunction{S, F}
    func :: F
    SourceFunction{S}(func::F) where {S, F} = new{S, F}(func)
end

source_parameter(value) = value
source_parameter(value::Number) = float(value)

function source_parameter(func::Function)
    x = y = t = zero(Oceananigans.defaults.FloatType)
    applicable(func, x, y, t) && return SourceFunction{:xyt}(func)
    applicable(func, x, y) && return SourceFunction{:xy}(func)
    applicable(func, t) && return SourceFunction{:t}(func)
    throw(ArgumentError("function-valued source parameters must accept (x, y, t), (x, y), or (t)"))
end

@inline cell_center(i, j, grid) = (xnode(i, j, 1, grid, Center(), Center(), Center()),
                                   ynode(i, j, 1, grid, Center(), Center(), Center()))

@inline source_value(value::Number, fields, i, j) = value
@inline source_value(value::AbstractArray, fields, i, j) = @inbounds value[i, j]
@inline source_value(p::SourceFunction{:t}, fields, i, j) = p.func(fields.clock.time)

@inline function source_value(p::SourceFunction{:xy}, fields, i, j)
    x, y = cell_center(i, j, fields.grid)
    return p.func(x, y)
end

@inline function source_value(p::SourceFunction{:xyt}, fields, i, j)
    x, y = cell_center(i, j, fields.grid)
    return p.func(x, y, fields.clock.time)
end

# Callable objects, such as winds, are called with (x, y, t)
@inline function source_value(value, fields, i, j)
    x, y = cell_center(i, j, fields.grid)
    return value(x, y, fields.clock.time)
end

@inline wind_direction(direction, fields, i, j) = source_value(direction, fields, i, j)

@inline function wind_direction(wind::AbstractWind, fields, i, j)
    x, y = cell_center(i, j, fields.grid)
    return wind_angle(wind, x, y, fields.clock.time)
end

#####
##### Directional weights cosᵖ(φ - φ_wind), averaged over a spectral cell
#####

# Antiderivative of cosᵖ(α), from the reduction formula ∫cosᵖ = sin cosᵖ⁻¹ / p + (p-1)/p ∫cosᵖ⁻²
@inline function cosine_power_antiderivative(α, p::Int)
    FT = typeof(α)
    F = ifelse(iseven(p), α, sin(α))
    q = ifelse(iseven(p), 2, 3)
    while q <= p
        F = sin(α) * cos(α)^(q - 1) / q + convert(FT, q - 1) / q * F
        q += 2
    end
    return F
end

# Integral of max(cos(α), 0)ᵖ from α₁ to α₂ > α₁
@inline function positive_cosine_power_integral(α₁, α₂, p::Int)
    FT = typeof(α₁)
    period = 2 * convert(FT, π)
    quarter_period = period / 4
    first_period = floor(Int, (α₁ - quarter_period) / period) - 1
    last_period = ceil(Int, (α₂ + quarter_period) / period) + 1
    integral = zero(FT)

    for q in first_period:last_period
        shift = q * period
        left = max(α₁, shift - quarter_period)
        right = min(α₂, shift + quarter_period)
        segment = cosine_power_antiderivative(right - shift, p) - cosine_power_antiderivative(left - shift, p)
        integral += ifelse(right > left, segment, zero(FT))
    end

    return integral
end

"""
    wind_directional_weight(spectral_grid, m, n, direction, spreading_power)

Return the average of ``\\max(\\cos(φ - φ_w), 0)^p`` over the spectral cell `(m, n)`, where ``φ_w`` is the wind
`direction` and ``p`` is the `spreading_power`. The average is exact on polar grids; the constructors of
the source terms that use it require ``p`` to be an integer.
"""
@inline function wind_directional_weight(grid::PolarSpectralGrid, m, n, direction, spreading_power)
    p = unsafe_trunc(Int, spreading_power)
    @inbounds φ₁ = grid.φ_faces[n]
    @inbounds φ₂ = grid.φ_faces[n+1]
    α₁ = φ₁ - direction
    α₂ = φ₂ - direction
    integral = ifelse(p == 0, α₂ - α₁, positive_cosine_power_integral(α₁, α₂, p))
    return integral / (φ₂ - φ₁)
end

@inline function wind_directional_weight(grid, m, n, direction, spreading_power)
    kx, ky = k_components(grid, m, n)
    κ = hypot(kx, ky)
    alignment = (kx * cos(direction) + ky * sin(direction)) / κ
    return ifelse(κ == 0, zero(κ), max(alignment, zero(alignment))^spreading_power)
end

"""
    radial_power_factor(spectral_grid, m, n, power, reference_wavenumber)

Return the average of ``(κ / κ_r)^p`` over the spectral cell `(m, n)`.
"""
@inline function radial_power_factor(grid, m, n, power, reference_wavenumber)
    average = spectral_radial_power_average(grid, m, n, power)
    return ifelse(power == 0, one(average), average / reference_wavenumber^power)
end

"""
    frequency_power_factor(spectral_grid, m, n, power, reference_frequency)

Return the average of ``(f / f_r)^p`` over the spectral cell `(m, n)`.
"""
@inline function frequency_power_factor(grid, m, n, power, reference_frequency)
    average = spectral_frequency_power_average(grid, m, n, power)
    return ifelse(power == 0, one(average), average / reference_frequency^power)
end
