# # Dispersion of a wave packet
#
# Deep-water surface gravity waves are dispersive: their group speed,
# ``c_g = \tfrac{1}{2} \sqrt{g / \kappa}``, is larger for longer waves.
# In this example, a compact packet of swell with a range of wavelengths
# crosses a one-dimensional basin and spreads out as it goes.
# An observer downstream sees the longest waves arrive first.
#
# The example shows how to
#
#   * build a `SpectralWaveModel` on a horizontal grid and a spectral grid,
#   * run it with an Oceananigans `Simulation` and save output with `JLD2Writer`,
#   * and load and plot the output with `FieldTimeSeries`.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## Grids
#
# Wave action lives on the product of a physical grid and a spectral grid.
# The physical grid spans 1000 km in `x`. It is `Bounded`, so that waves leave through its ends.

Lx = 1000kilometers
grid = RectilinearGrid(size=256, x=(0, Lx), topology=(Bounded, Flat, Flat))

# The spectral grid has 24 wavenumbers, for wavelengths between 100 and 400 meters,
# and a single wedge of directions around ``φ = 0``: all waves travel in the ``+x`` direction.

Nκ = 24
κ = range(2π / 400, 2π / 100, length=Nκ)
spectral_grid = PolarWaveVectorGrid(; κ, φ=[0], φ_faces=[-π/36, π/36])

# ## Model
#
# The model advects each spectral cell at its group velocity with
# Oceananigans' fifth-order WENO scheme, which is the default.

model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)

# The wave action is initially uniform in wavenumber, within a packet centered on ``x = 100`` km.

x₀ = 100kilometers
width = 25kilometers
packet(x, y, kx, ky) = exp(-(x - x₀)^2 / 2width^2)
set!(model, N=packet)

# ## Simulation
#
# The longest waves cross a grid cell in about five minutes, so a two-minute time step is stable.

simulation = Simulation(model, Δt=2minutes, stop_time=36hours)

progress(sim) = @info @sprintf("Time: %s, max(N): %.3f", prettytime(sim), maximum(interior(sim.model.action)))
add_callback!(simulation, progress, IterationInterval(200))

# We save the zeroth moment of the spectrum ``m₀ = ∫ N \, d²k``, which is the wave action per unit area,
# along with the root-mean-square wavenumber, and the wave action in every spectral cell.
# Each spectral cell of a `ProductField` is an Oceananigans `Field`, which `physical_field` returns.

N = model.action
bins = NamedTuple(Symbol(:N, m) => physical_field(N, m, 1) for m in 1:Nκ)
outputs = merge((; m₀ = m0(N), κ_rms = root_mean_square_wavenumber(N)), bins)

simulation.output_writers[:waves] = JLD2Writer(model, outputs,
                                               filename = "wave_packet_dispersion.jld2",
                                               schedule = TimeInterval(20minutes),
                                               overwrite_files = true)

run!(simulation)

# ## Results
#
# We load the output as `FieldTimeSeries`.

m₀ = FieldTimeSeries("wave_packet_dispersion.jld2", "m₀")
κ_rms = FieldTimeSeries("wave_packet_dispersion.jld2", "κ_rms")
action = [FieldTimeSeries("wave_packet_dispersion.jld2", "N$m") for m in 1:Nκ]

times = m₀.times
x = xnodes(m₀) ./ 1kilometer
elapsed_hours = times ./ 1hour
nothing #hide

# A Hovmöller diagram of the wave action shows the packet fanning out between the rays
# of the slowest and fastest waves.

g = model.gravitational_acceleration
group_speed(κ) = sqrt(g / κ) / 2

fig = Figure(size=(800, 450))
ax = Axis(fig[1, 1], xlabel="x (km)", ylabel="Time (hours)", title="Wave action per unit area, m₀(x, t)")
hm = heatmap!(ax, x, elapsed_hours, interior(m₀, :, 1, 1, :), colormap=:dense)
Colorbar(fig[1, 2], hm, label="m₀")

for (speed, label) in ((group_speed(first(κ)), "fastest waves"), (group_speed(last(κ)), "slowest waves"))
    lines!(ax, (x₀ .+ speed .* times) ./ 1kilometer, elapsed_hours; linestyle=:dash, linewidth=2, label)
end

xlims!(ax, 0, Lx / 1kilometer)
axislegend(ax, position=:rb)
save("wave_packet_hovmoller.png", fig)
nothing #hide

# ![](wave_packet_hovmoller.png)
#
# An observer at ``x = 600`` km sees wavenumbers that increase with time. Waves of wavenumber ``κ`` arrive
# from a distance ``D`` at the time ``t = D / c_g``, so the observed wavenumber is ``κ = g t² / 4 D²``.

x_observer = 600kilometers
i = searchsortedfirst(xnodes(m₀), x_observer)
D = xnodes(m₀)[i] - x₀

observed = interior(κ_rms, i, 1, 1, :)
present = interior(m₀, i, 1, 1, :) .> 1e-3 * maximum(m₀)
predicted = [clamp(g * t^2 / 4D^2, first(κ), last(κ)) for t in times]

fig = Figure(size=(800, 350))
ax = Axis(fig[1, 1], xlabel="Time (hours)", ylabel="Wavenumber (rad m⁻¹)", title="Waves observed at x = 600 km")
lines!(ax, elapsed_hours[present], observed[present], linewidth=3, label="Root-mean-square wavenumber")
lines!(ax, elapsed_hours, predicted, linestyle=:dash, color=:black, label="g t² / 4 D²")
axislegend(ax, position=:rb)
save("wave_packet_observer.png", fig)
nothing #hide

# ![](wave_packet_observer.png)
#
# Finally, we animate the wave action in ``(x, κ)`` space.

n = Observable(1)
spectrum = @lift [action[m][i, 1, 1, $n] for i in 1:size(grid, 1), m in 1:Nκ]
title = @lift "Wave action after " * prettytime(times[$n])

fig = Figure(size=(800, 400))
ax = Axis(fig[1, 1]; xlabel="x (km)", ylabel="Wavenumber (rad m⁻¹)", title)
hm = heatmap!(ax, x, κ, spectrum, colormap=:dense, colorrange=(0, 1))
Colorbar(fig[1, 2], hm, label="N")

record(fig, "wave_packet_dispersion.mp4", 1:length(times), framerate=16) do nn
    n[] = nn
end
nothing #hide

# ![](wave_packet_dispersion.mp4)
