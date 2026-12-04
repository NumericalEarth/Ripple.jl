#####
##### The forcing of the Lagrangian-mean flow by waves in the Craik-Leibovich equations of
##### Vanneste and Young (2026),
#####
#####     ∂t uᴸ + (uᴸ ⋅ ∇) uᴸ + f × uᴸ + ∇π = ∂t p + (∇ × p) × uᴸ ,
#####
##### where p = (px, py, 0) is the pseudomomentum. The vortex force (∇ × p) × uᴸ is discretized
##### on the C-grid so that it does no work: it is built from products of the curl of p on the
##### edges of the cells and velocities interpolated to the same edges, like an energy-conserving
##### Coriolis scheme.
#####

"""
    CraikLeibovichForcing(grid)

Storage for the forcing of a Lagrangian-mean flow on `grid` by surface waves,

```math
\\boldsymbol{F} = ∂_t \\boldsymbol{p} + (∇ × \\boldsymbol{p}) × \\boldsymbol{u}^L ,
```

where ``\\boldsymbol{p} = (p_x, p_y, 0)`` is the wave pseudomomentum. With this forcing, the momentum
equation of an Oceananigans `NonhydrostaticModel` whose velocities are ``\\boldsymbol{u}^L`` becomes the
Craik-Leibovich equation of [VannesteYoung2026](@citet),

```math
∂_t (\\boldsymbol{u}^L - \\boldsymbol{p}) + [\\boldsymbol{f} + ∇ × (\\boldsymbol{u}^L - \\boldsymbol{p})] × \\boldsymbol{u}^L + ∇ π = 0 ,
```

once the model's advection, ``(\\boldsymbol{u}^L ⋅ ∇) \\boldsymbol{u}^L = (∇ × \\boldsymbol{u}^L) × \\boldsymbol{u}^L + ∇ |\\boldsymbol{u}^L|² / 2``,
and pressure absorb the gradient.

The cell-centered fields `px`, `py` hold the pseudomomentum that enters the vortex force, and `∂t_px`, `∂t_py`
its time derivative. Compute both with [`compute_craik_leibovich_forcing!`](@ref), and pass
[`momentum_forcing`](@ref) to the model. The vortex force is discretized so that it does no work.
"""
struct CraikLeibovichForcing{F}
    px :: F
    py :: F
    ∂t_px :: F
    ∂t_py :: F
end

CraikLeibovichForcing(grid::AbstractGrid) = CraikLeibovichForcing(ntuple(_ -> CenterField(grid), 4)...)

Base.summary(forcing::CraikLeibovichForcing) = string("CraikLeibovichForcing on ", summary(forcing.px.grid))
Base.show(io::IO, forcing::CraikLeibovichForcing) = print(io, summary(forcing))

"""
    momentum_forcing(forcing::CraikLeibovichForcing)

Return a `NamedTuple` of discrete-form `Forcing`s for the velocity components `u`, `v`, and `w`
of an Oceananigans model.
"""
function momentum_forcing(forcing::CraikLeibovichForcing)
    parameters = (; forcing.px, forcing.py, forcing.∂t_px, forcing.∂t_py)
    u = Forcing(x_craik_leibovich_forcing; discrete_form=true, parameters)
    v = Forcing(y_craik_leibovich_forcing; discrete_form=true, parameters)
    w = Forcing(z_craik_leibovich_forcing; discrete_form=true, parameters)
    return (; u, v, w)
end

"""
    compute_craik_leibovich_forcing!(forcing, N⁺, N⁻, Δt, coupling)

Compute the pseudomomentum tendency ``(\\boldsymbol{p}⁺ - \\boldsymbol{p}⁻) / Δt`` between the wave actions `N⁻` and `N⁺`
separated by `Δt`, and the pseudomomentum ``(\\boldsymbol{p}⁺ + \\boldsymbol{p}⁻) / 2`` at the middle of the
interval, on the vertical grid of the [`WaveCurrentCoupling`](@ref) `coupling`, which must be the grid of `forcing`.
"""
function compute_craik_leibovich_forcing!(forcing::CraikLeibovichForcing, N⁺::ProductField, N⁻::ProductField, Δt,
                                          coupling::WaveCurrentCoupling)
    qtransform = coupling.qtransform
    size(qtransform.grid) == size(forcing.px.grid) ||
        throw(ArgumentError("the grid of the Craik-Leibovich forcing must be the vertical grid of the coupling"))

    compute_pseudomomentum_tendency!(forcing.∂t_px, forcing.∂t_py, N⁺, N⁻, Δt, coupling.depth, qtransform)
    compute_pseudomomentum_cell_averages!(forcing.px, forcing.py, N⁺, coupling.depth, qtransform)

    FT = eltype(forcing.px)
    half_Δt = convert(FT, Δt) / 2
    interior(forcing.px) .-= half_Δt .* interior(forcing.∂t_px)
    interior(forcing.py) .-= half_Δt .* interior(forcing.∂t_py)

    fill_halo_regions!((forcing.px, forcing.py, forcing.∂t_px, forcing.∂t_py))

    return forcing
end

#####
##### The curl of the pseudomomentum on the edges of the cells
#####

@inline Δx_pxᶠᶜᶜ(i, j, k, grid, px) = Δxᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, px)
@inline Δy_pyᶜᶠᶜ(i, j, k, grid, py) = Δyᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, py)

# The vertical component, ∂x py - ∂y px
@inline pseudomomentum_curlᶠᶠᶜ(i, j, k, grid, px, py) =
    (δxᶠᵃᵃ(i, j, k, grid, Δy_pyᶜᶠᶜ, py) - δyᵃᶠᵃ(i, j, k, grid, Δx_pxᶠᶜᶜ, px)) / Azᶠᶠᶜ(i, j, k, grid)

# ∂z px, the y-component of the curl
@inline ∂z_pxᶠᶜᶠ(i, j, k, grid, px) = ∂zᶠᶜᶠ(i, j, k, grid, ℑxᶠᵃᵃ, px)

# ∂z py, minus the x-component of the curl
@inline ∂z_pyᶜᶠᶠ(i, j, k, grid, py) = ∂zᶜᶠᶠ(i, j, k, grid, ℑyᵃᶠᵃ, py)

#####
##### Volume-weighted products of the curl and the velocity on the edges
#####

@inline V_curl_vᶠᶠᶜ(i, j, k, grid, px, py, v) =
    Vᶠᶠᶜ(i, j, k, grid) * pseudomomentum_curlᶠᶠᶜ(i, j, k, grid, px, py) * ℑxᶠᵃᵃ(i, j, k, grid, v)

@inline V_curl_uᶠᶠᶜ(i, j, k, grid, px, py, u) =
    Vᶠᶠᶜ(i, j, k, grid) * pseudomomentum_curlᶠᶠᶜ(i, j, k, grid, px, py) * ℑyᵃᶠᵃ(i, j, k, grid, u)

@inline V_∂z_px_wᶠᶜᶠ(i, j, k, grid, px, w) = Vᶠᶜᶠ(i, j, k, grid) * ∂z_pxᶠᶜᶠ(i, j, k, grid, px) * ℑxᶠᵃᵃ(i, j, k, grid, w)
@inline V_∂z_py_wᶜᶠᶠ(i, j, k, grid, py, w) = Vᶜᶠᶠ(i, j, k, grid) * ∂z_pyᶜᶠᶠ(i, j, k, grid, py) * ℑyᵃᶠᵃ(i, j, k, grid, w)
@inline V_∂z_px_uᶠᶜᶠ(i, j, k, grid, px, u) = Vᶠᶜᶠ(i, j, k, grid) * ∂z_pxᶠᶜᶠ(i, j, k, grid, px) * ℑzᵃᵃᶠ(i, j, k, grid, u)
@inline V_∂z_py_vᶜᶠᶠ(i, j, k, grid, py, v) = Vᶜᶠᶠ(i, j, k, grid) * ∂z_pyᶜᶠᶠ(i, j, k, grid, py) * ℑzᵃᵃᶠ(i, j, k, grid, v)

#####
##### Components of the forcing
#####

"""
    x_vortex_force(i, j, k, grid, px, py, u, v, w)

The ``x``-component of ``(∇ × \\boldsymbol{p}) × \\boldsymbol{u}``, ``w ∂_z p_x - v (∂_x p_y - ∂_y p_x)``, at `(Face, Center, Center)`.
"""
@inline function x_vortex_force(i, j, k, grid, px, py, u, v, w)
    horizontal = ℑyᵃᶜᵃ(i, j, k, grid, V_curl_vᶠᶠᶜ, px, py, v)
    vertical = ℑzᵃᵃᶜ(i, j, k, grid, V_∂z_px_wᶠᶜᶠ, px, w)
    return (vertical - horizontal) / Vᶠᶜᶜ(i, j, k, grid)
end

"""
    y_vortex_force(i, j, k, grid, px, py, u, v, w)

The ``y``-component of ``(∇ × \\boldsymbol{p}) × \\boldsymbol{u}``, ``u (∂_x p_y - ∂_y p_x) + w ∂_z p_y``, at `(Center, Face, Center)`.
"""
@inline function y_vortex_force(i, j, k, grid, px, py, u, v, w)
    horizontal = ℑxᶜᵃᵃ(i, j, k, grid, V_curl_uᶠᶠᶜ, px, py, u)
    vertical = ℑzᵃᵃᶜ(i, j, k, grid, V_∂z_py_wᶜᶠᶠ, py, w)
    return (horizontal + vertical) / Vᶜᶠᶜ(i, j, k, grid)
end

"""
    z_vortex_force(i, j, k, grid, px, py, u, v, w)

The ``z``-component of ``(∇ × \\boldsymbol{p}) × \\boldsymbol{u}``, ``-u ∂_z p_x - v ∂_z p_y``, at `(Center, Center, Face)`.
"""
@inline function z_vortex_force(i, j, k, grid, px, py, u, v, w)
    x_contribution = ℑxᶜᵃᵃ(i, j, k, grid, V_∂z_px_uᶠᶜᶠ, px, u)
    y_contribution = ℑyᵃᶜᵃ(i, j, k, grid, V_∂z_py_vᶜᶠᶠ, py, v)
    return - (x_contribution + y_contribution) / Vᶜᶜᶠ(i, j, k, grid)
end

@inline function x_craik_leibovich_forcing(i, j, k, grid, clock, fields, p)
    vortex_force = x_vortex_force(i, j, k, grid, p.px, p.py, fields.u, fields.v, fields.w)
    return ℑxᶠᵃᵃ(i, j, k, grid, p.∂t_px) + vortex_force
end

@inline function y_craik_leibovich_forcing(i, j, k, grid, clock, fields, p)
    vortex_force = y_vortex_force(i, j, k, grid, p.px, p.py, fields.u, fields.v, fields.w)
    return ℑyᵃᶠᵃ(i, j, k, grid, p.∂t_py) + vortex_force
end

@inline z_craik_leibovich_forcing(i, j, k, grid, clock, fields, p) =
    z_vortex_force(i, j, k, grid, p.px, p.py, fields.u, fields.v, fields.w)
