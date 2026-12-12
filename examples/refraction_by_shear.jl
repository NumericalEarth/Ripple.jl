# # Refraction by a sheared current
#
# Currents refract waves. For waves that travel in the ``x`` direction over a current ``U(y)``,
# ray theory predicts that the wave direction ``φ`` turns at the rate
#
# ```math
# \frac{\mathrm{d} φ}{\mathrm{d} t} = - \cos^2 φ \, \frac{∂ U}{∂ y} ,
# ```
#
# so that waves turn toward regions of slower current.
# This example isolates this effect, and compares the mean direction of an initially uniform
# field of swell with the prediction ``φ ≈ - t \, ∂U / ∂y`` for small angles.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie

# ## Grids
#
# The current varies in ``y``, over a channel 100 km wide and 100 m deep.
# The spectral grid has a single wavenumber, for 150-meter swell, and 72 directions.

Ly = 100kilometers
grid = RectilinearGrid(size=(4, 64, 8), halo=(3, 3, 3), x=(0, 10kilometers), y=(0, Ly), z=(-100, 0),
                       topology=(Periodic, Periodic, Bounded))

κ₀ = 2π / 150
Nφ = 72
spectral_grid = PolarWaveVectorGrid(κ=[κ₀], φ=range(-π, π, length=Nφ+1)[1:Nφ])

# ## A sheared current
#
# The current is a depth-independent jet, ``u = u₀ \sin(2π y / L_y)``.

u₀ = 1
u = XFaceField(grid)
v = YFaceField(grid)
set!(u, (x, y, z) -> u₀ * sin(2π * y / Ly))

# ## Model
#
# We pass the current to the model with the `velocities` keyword argument. To isolate
# refraction, the propagation of waves in physical space is switched off with `horizontal_advection = nothing`.

model = SpectralWaveModel(grid, spectral_grid;
                          velocities = (; u, v),
                          horizontal_advection = nothing,
                          timestepper = :RK3)

# Initially, the waves are uniform in space and travel within a narrow range of directions around ``φ = 0``.

spread = 0.2
set!(model, N = (x, y, kx, ky) -> exp(-atan(ky, kx)^2 / 2spread^2))

# ## Simulation

simulation = Simulation(model, Δt=1minute, stop_time=1.5hours)

φ̄ = mean_direction(model.action)
simulation.output_writers[:direction] = JLD2Writer(model, (; φ̄),
                                                   filename = "refraction_by_shear.jld2",
                                                   schedule = TimeInterval(30minutes),
                                                   overwrite_files = true)

run!(simulation)

# ## Results
#
# The mean direction of the waves follows the prediction of ray theory.
# The agreement degrades with time as the turning angle grows and ``\cos^2 φ`` departs from one.

φ̄ = FieldTimeSeries("refraction_by_shear.jld2", "φ̄")
y = ynodes(φ̄)
shear = @. u₀ * 2π / Ly * cos(2π * y / Ly)

fig = Figure(size=(800, 400))
ax = Axis(fig[1, 1], xlabel="Mean wave direction (degrees)", ylabel="y (km)")

for (n, t) in enumerate(φ̄.times)
    n == 1 && continue
    lines!(ax, rad2deg.(interior(φ̄, 1, :, 1, n)), y ./ 1kilometer, linewidth=3, label=prettytime(t))
    lines!(ax, rad2deg.(-t .* shear), y ./ 1kilometer, color=:black, linestyle=:dash)
end

axislegend(ax, position=:rt)
save("refraction_by_shear.png", fig)
nothing #hide

# ![](refraction_by_shear.png)
#
# Dashed lines show the prediction ``φ = - t \, ∂U / ∂y``.
