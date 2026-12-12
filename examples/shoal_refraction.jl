# # Swell refracting over a submerged shoal
#
# Over variable depth ``d(x, y)``, the intrinsic frequency of surface gravity waves,
# ``σ = \sqrt{g κ \tanh(κ d)}``, varies in space. Waves of fixed frequency shorten and slow down
# as they enter shallow water, and their wavevector changes at the rate
#
# ```math
# \dot{\boldsymbol{k}} = -\frac{∂σ}{∂d} ∇ d .
# ```
#
# Rays bend towards shallow water, so that a submerged shoal acts as a lens: swell that crosses it
# converges into a focus behind the shoal, where the wave height is larger than offshore.
# At the same time, the conservation of action flux makes waves grow as their group speed decreases,
# which is called shoaling.
#
# This example shows how to
#
#   * set the bathymetry of a `SpectralWaveModel` with the `depth` keyword,
#   * diagnose the significant wave height in finite depth, and
#   * save output with `JLD2Writer` and make a movie.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## Grids
#
# The domain is 12 km long in ``x``, where swell enters through the western boundary,
# and periodic in ``y``.

Lx = 12kilometers
Ly = 12kilometers
grid = RectilinearGrid(size=(64, 64), halo=(3, 3), x=(0, Lx), y=(-Ly/2, Ly/2), topology=(Bounded, Periodic, Flat))

# The swell has a period of 10 seconds. Its wavenumber in deep water is ``κ₀ = ω² / g ≈ 0.04``
# and grows to about 0.075 over the crest of the shoal. The spectral grid resolves this range of wavenumbers,
# and directions within ``±50°`` of the ``x``-axis.

g = 9.81
ω = 2π / 10
κ = range(0.03, 0.1, length=20)
φ_faces = collect(range(-5π/18, 5π/18, length=21))
φ = (φ_faces[1:end-1] .+ φ_faces[2:end]) ./ 2
spectral_grid = PolarWaveVectorGrid(; κ, φ, φ_faces)

# ## Bathymetry
#
# The water is 40 m deep, except over a Gaussian shoal whose crest is 8 m below the surface.

shoal_x = 4kilometers
shoal_width = 1.2kilometers
depth(x, y) = 40 - 32 * exp(-((x - shoal_x)^2 + y^2) / 2shoal_width^2)

# ## Model
#
# The model computes the depth gradient once, and uses it to refract the waves in spectral space.

model = SpectralWaveModel(grid, spectral_grid; depth, timestepper=:RK3)

# Initially, swell with wavenumber ``κ₀`` and a narrow spread of directions fills a strip next to the
# western boundary. Because the boundary halo has zero gradient, the strip keeps feeding swell into the domain.

function dispersion_wavenumber(d)
    wavenumber = ω^2 / g
    for _ in 1:100
        wavenumber = ω^2 / (g * tanh(wavenumber * d))
    end
    return wavenumber
end

κ₀ = dispersion_wavenumber(40)
swell(x, y, kx, ky) = x < 1kilometer ? exp(-(hypot(kx, ky) - κ₀)^2 / 2(0.004)^2 - atan(ky, kx)^2 / 2(0.1)^2) : 0.0
set!(model, N=swell)

# ## Simulation
#
# The swell crosses the domain at about 8 m/s, so it takes about half an hour to reach the eastern boundary.

simulation = Simulation(model, Δt=10, stop_time=1hour)

progress(sim) = @info @sprintf("Time: %s, total action: %.4e", prettytime(sim), total_action(sim.model.action))
add_callback!(simulation, progress, IterationInterval(60))

# We save the significant wave height, computed with the finite-depth dispersion relation, and the mean direction.

Hs = significant_wave_height(model.action; depth=model.depth)
θ = mean_direction(model.action)

simulation.output_writers[:waves] = JLD2Writer(model, (; Hs, θ),
                                               filename = "shoal_refraction.jld2",
                                               schedule = TimeInterval(2minutes),
                                               overwrite_files = true)

run!(simulation)

# ## Results

Hs_series = FieldTimeSeries("shoal_refraction.jld2", "Hs")
θ_series = FieldTimeSeries("shoal_refraction.jld2", "θ")
times = Hs_series.times
x = xnodes(Hs_series) ./ 1kilometer
y = ynodes(Hs_series) ./ 1kilometer
d = [depth(xi * 1kilometer, yi * 1kilometer) for xi in x, yi in y]

# The offshore wave height, at the western boundary, normalizes the wave height.

Nt = length(times)
H = interior(Hs_series, :, :, 1, Nt)
H₀ = H[2, 32]
θ_final = interior(θ_series, :, :, 1, Nt)

fig = Figure(size=(1000, 450))
ax1 = Axis(fig[1, 1], xlabel="x (km)", ylabel="y (km)", title="Hs / Hs₀ after $(prettytime(times[end]))", aspect=1)
hm = heatmap!(ax1, x, y, H ./ H₀, colormap=:thermal, colorrange=(0, 2))
contour!(ax1, x, y, d, levels=10:5:35, color=:white, linewidth=1)
Colorbar(fig[1, 2], hm, label="Hs / Hs₀")

ax2 = Axis(fig[1, 3], xlabel="x (km)", ylabel="y (km)", title="Mean direction (degrees)", aspect=1)
hm = heatmap!(ax2, x, y, rad2deg.(θ_final), colormap=:balance, colorrange=(-30, 30))
contour!(ax2, x, y, d, levels=10:5:35, color=:black, linewidth=1)
Colorbar(fig[1, 4], hm, label="θ (°)")

save("shoal_refraction.png", fig)
nothing #hide

# ![](shoal_refraction.png)
#
# Rays that cross the flanks of the shoal turn towards its crest: over the northern flank the mean
# direction is negative, and over the southern flank it is positive. The rays converge into a focus
# about 1 km behind the crest, then cross and fan out, so that downstream of the focus the waves north
# of the center line travel northward. The edges of the fan are bright caustics where rays bunch up,
# and they reenter the domain through its periodic northern and southern boundaries.
# Along the center line, shoaling alone would raise the wave height by less than 10%;
# refraction doubles it at the focus.

fig = Figure(size=(800, 350))
ax = Axis(fig[1, 1], xlabel="x (km)", ylabel="Hs / Hs₀", title="Wave height along y = 0")
lines!(ax, x, H[:, 32] ./ H₀, linewidth=3, label="Ripple")

# Linear shoaling theory without refraction, ``Hs / Hs₀ = \sqrt{c_{g0} / c_g}``, for comparison
group_speed(κ, d) = (1 + 2κ * d / sinh(2κ * d)) / 2 * sqrt(g * tanh(κ * d) / κ)
cg₀ = group_speed(κ₀, 40)
shoaling = [sqrt(cg₀ / group_speed(dispersion_wavenumber(dᵢ), dᵢ)) for dᵢ in d[:, 32]]
lines!(ax, x, shoaling, linestyle=:dash, color=:black, label="Shoaling only")
axislegend(ax, position=:lt)
save("shoal_refraction_centerline.png", fig)
nothing #hide

# ![](shoal_refraction_centerline.png)
#
# Finally, we animate the arrival of the swell.

n = Observable(1)
Hn = @lift interior(Hs_series, :, :, 1, $n) ./ H₀
title = @lift "Hs / Hs₀ after " * prettytime(times[$n])

fig = Figure(size=(600, 500))
ax = Axis(fig[1, 1]; xlabel="x (km)", ylabel="y (km)", title, aspect=1)
hm = heatmap!(ax, x, y, Hn, colormap=:thermal, colorrange=(0, 2))
contour!(ax, x, y, d, levels=10:5:35, color=:white, linewidth=1)
Colorbar(fig[1, 2], hm, label="Hs / Hs₀")

record(fig, "shoal_refraction.mp4", 1:Nt, framerate=8) do nn
    n[] = nn
end
nothing #hide

# ![](shoal_refraction.mp4)
