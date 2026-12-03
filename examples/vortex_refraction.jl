# # Swell crossing an ocean eddy
#
# Ocean eddies refract swell, and focus it into streaks of enhanced and reduced wave height.
# In this example, a uniform field of 150-meter swell crosses an eddy that is 50 km wide.
#
# Waves are coupled to currents through the Doppler-shifted dispersion relation of
# [VannesteYoung2026](@citet),
#
# ```math
# Ω = σ(κ) + \boldsymbol{k} ⋅ \boldsymbol{U}(x, y, κ) ,
# \qquad \text{where} \qquad
# \boldsymbol{U} = \int_{-d}^0 \boldsymbol{u}^L(x, y, z) \, Q(z, κ) \, \mathrm{d} z ,
# ```
#
# is a vertical average of the Lagrangian-mean current, weighted towards the depths that the waves feel.
# The current advects the wave action, and its gradients refract it.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## Grids
#
# The domain is periodic, 200 km on a side and 200 m deep.

L = 200kilometers
grid = RectilinearGrid(size=(96, 96, 8), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-200, 0),
                       topology=(Periodic, Periodic, Bounded))

# The spectral grid resolves wavelengths between 100 and 300 meters and 36 directions.

spectral_grid = PolarWaveVectorGrid(κ=range(2π / 300, 2π / 100, length=12),
                                    φ=range(-π, π, length=37)[1:36])

# ## An eddy
#
# The eddy has the Gaussian streamfunction ``ψ = ψ₀ \exp(-r² / 2R²)``, where ``r`` is the distance from the
# center of the domain, and decays with depth over 100 m. Computing the velocities ``u = -∂_y ψ`` and
# ``v = ∂_x ψ`` from a streamfunction ensures that the current is non-divergent.

R = 25kilometers
maximum_speed = 1 # m s⁻¹
ψ₀ = maximum_speed * R * exp(1/2)

ψ = Field{Face, Face, Center}(grid)
set!(ψ, (x, y, z) -> ψ₀ * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2) * exp(z / 100))

u = Field(-∂y(ψ))
v = Field(∂x(ψ))
nothing #hide

# ## Model

model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper=:RK3)

# The swell initially has a significant wave height of 2 m and a peak period of 10 s,
# and travels in the ``+x`` direction with a directional spread of 10 degrees.

swell = JONSWAPSpectrum(Hs=2, Tp=10, direction=0, spread=deg2rad(10))
set!(model, N=swell)

# ## Simulation
#
# Swell with a peak period of 10 s travels at 8 m s⁻¹, and crosses the eddy in less than two hours.
# We stop before the swell that has crossed the eddy re-enters the periodic domain and reaches the eddy again.

simulation = Simulation(model, Δt=1minute, stop_time=5hours)

Hs = significant_wave_height(model.action)
φ̄ = mean_direction(model.action)

function progress(sim)
    compute!(Hs)
    @info @sprintf("Time: %s, extrema(Hs): (%.2f, %.2f) m", prettytime(sim), minimum(Hs), maximum(Hs))
    return nothing
end

add_callback!(simulation, progress, IterationInterval(100))

simulation.output_writers[:waves] = JLD2Writer(model, (; Hs, φ̄),
                                               filename = "vortex_refraction.jld2",
                                               schedule = TimeInterval(10minutes),
                                               overwrite_files = true)

run!(simulation)

# ## Results
#
# The eddy steers the swell, which converges into streaks of enhanced
# significant wave height downstream of the eddy, flanked by regions of reduced wave height.

Hs = FieldTimeSeries("vortex_refraction.jld2", "Hs")
φ̄ = FieldTimeSeries("vortex_refraction.jld2", "φ̄")
times = Hs.times
x, y, _ = nodes(Hs)
x = x ./ 1kilometer
y = y ./ 1kilometer

speed = Field(sqrt(u^2 + v^2))
surface_speed = interior(speed, :, :, size(grid, 3))

n = Observable(length(times))
Hsₙ = @lift interior(Hs[$n], :, :, 1)
φ̄ₙ = @lift rad2deg.(interior(φ̄[$n], :, :, 1))
title = @lift "Swell crossing an eddy after " * prettytime(times[$n])

fig = Figure(size=(1000, 480))
Label(fig[0, 1:4], title, fontsize=18)
ax_h = Axis(fig[1, 1], xlabel="x (km)", ylabel="y (km)", aspect=1, title="Significant wave height (m)")
ax_φ = Axis(fig[1, 3], xlabel="x (km)", ylabel="y (km)", aspect=1, title="Mean wave direction (degrees)")

hm = heatmap!(ax_h, x, y, Hsₙ, colormap=:balance, colorrange=(1, 3))
Colorbar(fig[1, 2], hm)
hm = heatmap!(ax_φ, x, y, φ̄ₙ, colormap=:balance, colorrange=(-15, 15))
Colorbar(fig[1, 4], hm)

for ax in (ax_h, ax_φ)
    contour!(ax, x, y, surface_speed, levels=[0.25, 0.5, 0.75], color=(:black, 0.4), linewidth=1)
end

save("vortex_refraction.png", fig)
nothing #hide

# ![](vortex_refraction.png)
#
# Contours show the surface speed of the eddy. And now a movie:

record(fig, "vortex_refraction.mp4", 1:length(times), framerate=12) do nn
    n[] = nn
end
nothing #hide

# ![](vortex_refraction.mp4)
