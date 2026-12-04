# # The garden sprinkler effect
#
# A spectral wave model represents the continuous spectrum with a finite number of cells.
# Over long distances, swell from a compact source disintegrates into one beam for each
# spectral cell, like the jets of a garden sprinkler, rather than dispersing smoothly.
#
# This example reproduces the test case of [Tolman2002](@citet): swell propagates for five days from
# a compact source across a 5000-km basin. We run the test twice, without and with
# [`SpatialAveraging`](@ref), which alleviates the garden sprinkler effect by mimicking
# the dispersion of the continuous spectrum within each spectral cell.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie

# ## Grids
#
# The basin is bounded, with 50-km grid cells. The spectral grid has frequencies that increase
# by a factor of 1.1, and directions that are 15 degrees wide.

Lx, Ly = 5000kilometers, 4000kilometers
grid = RectilinearGrid(size=(100, 80), x=(0, Lx), y=(0, Ly), topology=(Bounded, Bounded, Flat))

frequency = [0.06 * 1.1^(m - 1) for m in 1:12]
Nφ = 24
spectral_grid = FrequencyDirectionGrid(; frequency, φ=range(0, 2π, length=Nφ+1)[1:Nφ])

# ## Initial condition
#
# The swell has a peak frequency of 0.1 Hz and travels toward 30 degrees from the ``x``-axis on average,
# with a ``\cos^2`` directional distribution. It starts in the corner of the basin with a significant
# wave height of about 2.5 m.

x₀, y₀ = 500kilometers, 500kilometers
source_width = 150kilometers
peak_frequency, frequency_width = 0.1, 0.01
mean_direction = deg2rad(30)
g = 9.81

function swell(x, y, kx, ky)
    f = sqrt(g * hypot(kx, ky)) / 2π
    φ = atan(ky, kx)
    envelope = exp(-((x - x₀)^2 + (y - y₀)^2) / 2source_width^2)
    spectrum = exp(-(f - peak_frequency)^2 / 2frequency_width^2) * max(cos(φ - mean_direction), 0)^2
    return 5e4 * envelope * spectrum
end

# ## Two simulations
#
# The only difference between the two is `propagation_smoothing`.

function simulate_swell(name; propagation_smoothing=nothing)
    model = SpectralWaveModel(grid, spectral_grid; propagation_smoothing, timestepper=:RK3)
    set!(model, N=swell)

    simulation = Simulation(model, Δt=20minutes, stop_time=5days)

    Hs = significant_wave_height(model.action)
    simulation.output_writers[:waves] = JLD2Writer(model, (; Hs),
                                                   filename = name,
                                                   schedule = TimeInterval(2hours),
                                                   overwrite_files = true)
    run!(simulation)

    return nothing
end

simulate_swell("garden_sprinkler.jld2")
simulate_swell("garden_sprinkler_averaged.jld2", propagation_smoothing=SpatialAveraging(αs=1.5, αn=1.5))

# ## Results
#
# Without averaging, the swell field breaks up into beams, one for each direction and frequency.
# With averaging, the swell field is smooth.

sprinkler = FieldTimeSeries("garden_sprinkler.jld2", "Hs")
averaged = FieldTimeSeries("garden_sprinkler_averaged.jld2", "Hs")
times = sprinkler.times
x, y, _ = nodes(sprinkler)
x = x ./ 1kilometer
y = y ./ 1kilometer

n = Observable(length(times))
title = @lift "Significant wave height (m) after " * prettytime(times[$n])
colorrange = @lift (0, max(maximum(sprinkler[$n]), 1e-6))

fig = Figure(size=(1000, 460))
Label(fig[0, 1:3], title, fontsize=18)
ax_s = Axis(fig[1, 1], xlabel="x (km)", ylabel="y (km)", aspect=DataAspect(), title="No smoothing")
ax_a = Axis(fig[1, 2], xlabel="x (km)", aspect=DataAspect(), title="With SpatialAveraging")
hm = heatmap!(ax_s, x, y, @lift(interior(sprinkler[$n], :, :, 1)); colormap=:dense, colorrange)
heatmap!(ax_a, x, y, @lift(interior(averaged[$n], :, :, 1)); colormap=:dense, colorrange)
Colorbar(fig[1, 3], hm)
hideydecorations!(ax_a, grid=false)

save("garden_sprinkler.png", fig)
nothing #hide

# ![](garden_sprinkler.png)

record(fig, "garden_sprinkler.mp4", 1:length(times), framerate=12) do nn
    n[] = nn
end
nothing #hide

# ![](garden_sprinkler.mp4)
