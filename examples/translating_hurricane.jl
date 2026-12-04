# # Waves under a translating hurricane
#
# A hurricane that moves across the ocean leaves a characteristic pattern of waves:
#
#   * the highest waves are found to the right of the track (in the northern hemisphere),
#     where the wind blows in the direction that the storm moves, so that waves stay
#     under the strong winds for longer [Young2003](@cite);
#   * and swell radiates away from the storm, ahead of it and to both sides.
#
# This example forces the wave model with the axisymmetric hurricane winds of [Holland1980](@citet),
# which translate along a straight track.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## Grids
#
# The basin is 3000 km long and 2000 km wide, with 25-km grid cells, and bounded,
# so that swell leaves through its sides.

Lx, Ly = 3000kilometers, 2000kilometers
grid = RectilinearGrid(size=(120, 80), x=(0, Lx), y=(-Ly/2, Ly/2), topology=(Bounded, Bounded, Flat))

frequency = [0.035 * 1.1^(m - 1) for m in 1:28]
Nφ = 24
spectral_grid = FrequencyDirectionGrid(; frequency, φ=range(0, 2π, length=Nφ+1)[1:Nφ])

# ## A hurricane
#
# The hurricane moves in the ``+x`` direction at 5 m s⁻¹. Its winds blow counterclockwise at up to
# 40 m s⁻¹, at a radius of 60 km, and turn inward by 20 degrees.

stop_time = 4days
translation_speed = 5 # m s⁻¹
track = LinearStormTrack([0, stop_time], [(500kilometers, 0), (500kilometers + translation_speed * stop_time, 0)])

hurricane = HollandHurricaneWind(center = track,
                                 vmax = 40,
                                 rmax = 60kilometers,
                                 radius = 400kilometers,
                                 inflow_angle = deg2rad(20))

# ## Model
#
# Waves grow under the hurricane by the wind input of [Janssen1991](@citet), with a drag coefficient
# that saturates in strong winds, are dissipated by whitecapping as in WAM cycle 4, and exchange energy
# through quadruplet interactions [Hasselmann1985](@cite), which let the spectral peak move to low frequencies.
# [`SpatialAveraging`](@ref) alleviates the [garden sprinkler effect](@ref "The garden sprinkler effect").

wind_input = PressureCorrelationInput(wind=hurricane, drag=BulkWindDrag(:capped))
dissipation = MeanSpectrumWhitecapping()
nonlinear = DiscreteInteractionApproximation()
sources = PrecomputedSources(; wind_input, dissipation, nonlinear)

model = SpectralWaveModel(grid, spectral_grid;
                          sources,
                          propagation_smoothing = SpatialAveraging(),
                          timestepper = :SemiImplicitEuler)

set!(model, N=JONSWAPSpectrum(Hs=0.1, Tp=3, spread=1))

# ## Simulation

simulation = Simulation(model, Δt=10minutes; stop_time)

Hs = significant_wave_height(model.action)
φ̄ = mean_direction(model.action)

function progress(sim)
    compute!(Hs)
    @info @sprintf("Time: %s, max(Hs): %.2f m", prettytime(sim), maximum(Hs))
    return nothing
end

add_callback!(simulation, progress, TimeInterval(12hours))

simulation.output_writers[:waves] = JLD2Writer(model, (; Hs, φ̄),
                                               filename = "translating_hurricane.jld2",
                                               schedule = TimeInterval(1hour),
                                               overwrite_files = true)

run!(simulation)

# ## Results

Hs = FieldTimeSeries("translating_hurricane.jld2", "Hs")
φ̄ = FieldTimeSeries("translating_hurricane.jld2", "φ̄")
times = Hs.times
x, y, _ = nodes(Hs)
x = x ./ 1kilometer
y = y ./ 1kilometer

track_x = [first(track(t)) for t in times] ./ 1kilometer
track_y = [last(track(t)) for t in times] ./ 1kilometer

n = Observable(length(times))
Hsₙ = @lift interior(Hs[$n], :, :, 1)
title = @lift "Significant wave height (m) after " * prettytime(times[$n])

# Arrows show the mean direction of the waves
skip = 6
arrow_x = x[1:skip:end]
arrow_y = y[1:skip:end]
directions = @lift [Point2f(cos(φ̄[i, j, 1, $n]), sin(φ̄[i, j, 1, $n])) for i in 1:skip:length(x), j in 1:skip:length(y)]
points = [Point2f(xᵢ, yⱼ) for xᵢ in arrow_x, yⱼ in arrow_y]

fig = Figure(size=(900, 560))
ax = Axis(fig[1, 1]; xlabel="x (km)", ylabel="y (km)", aspect=DataAspect(), title)
hm = heatmap!(ax, x, y, Hsₙ, colormap=:turbo, colorrange=(0, 12))
Colorbar(fig[1, 2], hm)
arrows2d!(ax, vec(points), @lift(vec($directions)), lengthscale=60, color=(:white, 0.8))
lines!(ax, @lift(track_x[1:$n]), @lift(track_y[1:$n]), color=:black, linewidth=2)
scatter!(ax, @lift(Point2f(track_x[$n], track_y[$n])), color=:black, marker=:star5, markersize=20)

save("translating_hurricane.png", fig)
nothing #hide

# ![](translating_hurricane.png)
#
# The highest waves, nearly 12 m, are found about 60 km to the right of the track. The parametric model of
# Young (1988) predicts a maximum significant wave height of about 12 m for a hurricane with
# 40 m s⁻¹ winds at a radius of 60 km that moves at 5 m s⁻¹.
#
# The star marks the center of the hurricane, and the black line its track.
# The highest waves are to the right of the track.

record(fig, "translating_hurricane.mp4", 1:length(times), framerate=12) do nn
    n[] = nn
end
nothing #hide

# ![](translating_hurricane.mp4)
