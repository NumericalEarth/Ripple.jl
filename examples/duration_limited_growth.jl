# # Growth of waves under a steady wind
#
# When a steady wind starts to blow over a calm ocean, waves grow and lengthen with time.
# This example simulates "duration-limited" growth at a single point, far from any coast,
# with three source terms:
#
#   * wind input, following [Janssen1991](@citet);
#   * whitecapping where the wave spectrum is locally saturated, after [Ardhuin2010](@citet);
#   * and the transfer of energy between waves by resonant quadruplet interactions,
#     computed with the discrete interaction approximation of [Hasselmann1985](@citet).
#
# The nonlinear interactions move energy to lower frequencies, where wind input is weak and
# whitecapping is absent, so that the waves grow longer than the wind can directly force.

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## A single column
#
# The waves are horizontally uniform, so the physical grid has a single cell.

grid = RectilinearGrid(size=(1, 1), extent=(1, 1), topology=(Periodic, Periodic, Flat))

# The spectral grid has 32 frequencies spaced geometrically between 0.04 and 0.77 Hz,
# as required by the discrete interaction approximation, and 24 directions.

Nf, Nφ = 32, 24
frequency = [0.04 * 1.1^(m - 1) for m in 1:Nf]
spectral_grid = FrequencyDirectionGrid(; frequency, φ=range(-π, π, length=Nφ+1)[1:Nφ])

# ## Source terms
#
# The wind blows at 15 m s⁻¹ in the ``+x`` direction. `PrecomputedSources` packages the three source
# terms, and limits the stress that the wind exerts on the waves to a fraction of the total wind stress.
# The whitecapping coefficient is chosen to be ten times larger than the value of [Ardhuin2010](@citet),
# which here has to stand in for the parts of their parameterization that Ripple does not include.

wind_speed = 15 # m s⁻¹
wind_input = PressureCorrelationInput(wind=wind_speed, direction=0)
dissipation = LocalSaturationDissipation(coefficient=-2.2e-4)
nonlinear = DiscreteInteractionApproximation()
sources = PrecomputedSources(; wind_input, dissipation, nonlinear)

# ## Model
#
# There is nothing to advect in a single column, so we use `advection = nothing`. The `:SemiImplicitEuler`
# time stepper treats dissipation implicitly.

model = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources, timestepper=:SemiImplicitEuler)

# The wave model needs a seed to grow from: a spectrum of small, short waves.

set!(model, N=JONSWAPSpectrum(Hs=0.1, Tp=2.5, spread=0.5))

# ## Simulation

simulation = Simulation(model, Δt=1minute, stop_time=36hours)

Hs = significant_wave_height(model.action)
Tp = peak_period(model.action)

function progress(sim)
    compute!(Hs)
    compute!(Tp)
    @info @sprintf("Time: %s, Hs: %.2f m, Tp: %.1f s", prettytime(sim), first(Hs), first(Tp))
    return nothing
end

add_callback!(simulation, progress, TimeInterval(6hours))

# We save the significant wave height and peak period, and the wave action
# in each frequency band in the direction of the wind.

N = model.action
downwind = Nφ ÷ 2 + 1
bands = NamedTuple(Symbol(:N, m) => physical_field(N, m, downwind) for m in 1:Nf)

simulation.output_writers[:waves] = JLD2Writer(model, merge((; Hs, Tp), bands),
                                               filename = "duration_limited_growth.jld2",
                                               schedule = TimeInterval(10minutes),
                                               overwrite_files = true)

run!(simulation)

# ## Results
#
# We compare the significant wave height and peak period with those of a "fully developed" sea,
# for which [PiersonMoskowitz1964](@citet) found ``H_s ≈ 0.0246 \, U_{10}^2`` (in SI units) and
# ``T_p ≈ 7.7 \, U_{10} / g``.

Hs = FieldTimeSeries("duration_limited_growth.jld2", "Hs")
Tp = FieldTimeSeries("duration_limited_growth.jld2", "Tp")
elapsed_hours = Hs.times ./ 1hour
g = model.gravitational_acceleration

fig = Figure(size=(900, 380))
ax_h = Axis(fig[1, 1], xlabel="Time (hours)", ylabel="Significant wave height (m)")
ax_t = Axis(fig[1, 2], xlabel="Time (hours)", ylabel="Peak period (s)")
lines!(ax_h, elapsed_hours, interior(Hs, 1, 1, 1, :), linewidth=3, label="Ripple")
hlines!(ax_h, 0.0246 * wind_speed^2, color=:black, linestyle=:dash, label="Fully developed")
lines!(ax_t, elapsed_hours, interior(Tp, 1, 1, 1, :), linewidth=3)
hlines!(ax_t, 7.7 * wind_speed / g, color=:black, linestyle=:dash)
axislegend(ax_h, position=:rb)
save("duration_limited_growth.png", fig)
nothing #hide

# ![](duration_limited_growth.png)
#
# The waves approach the height and period of a fully developed sea after a day and a half.
# They would continue to grow slowly after that, because Ripple does not yet
# include the dissipation of waves that outrun the wind.
#
# The spectrum of wave action in the direction of the wind shows the peak
# moving to lower frequencies as the waves grow.

bands = [FieldTimeSeries("duration_limited_growth.jld2", "N$m") for m in 1:Nf]

fig = Figure(size=(700, 400))
ax = Axis(fig[1, 1], xlabel="Frequency (Hz)", ylabel="Downwind wave action (m⁴ s⁻¹)", xscale=log10, yscale=log10,
          limits=(nothing, (1e-3, 1e4)))

for time in (1hour, 3hours, 9hours, 27hours)
    n = searchsortedfirst(Hs.times, time)
    lines!(ax, frequency, [max(bands[m][1, 1, 1, n], 1e-12) for m in 1:Nf], linewidth=3, label=prettytime(Hs.times[n]))
end

axislegend(ax, position=:rt)
save("duration_limited_spectrum.png", fig)
nothing #hide

# ![](duration_limited_spectrum.png)
