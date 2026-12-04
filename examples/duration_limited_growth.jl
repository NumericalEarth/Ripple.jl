# # Growth of waves under a steady wind
#
# When a steady wind starts to blow over a calm ocean, waves grow and lengthen with time.
# This example simulates "duration-limited" growth at a single point, far from any coast,
# with three source terms:
#
#   * wind input, following [Janssen1991](@citet);
#   * whitecapping in terms of the mean steepness of the spectrum, as in WAM cycle 4;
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

# The spectral grid has 36 frequencies spaced geometrically between 0.03 and 0.84 Hz,
# as required by the discrete interaction approximation, and 24 directions.

Nf, Nφ = 36, 24
frequency = [0.03 * 1.1^(m - 1) for m in 1:Nf]
spectral_grid = FrequencyDirectionGrid(; frequency, φ=range(-π, π, length=Nφ+1)[1:Nφ])

# ## Source terms
#
# The wind blows at 15 m s⁻¹ in the ``+x`` direction. `PrecomputedSources` packages the three source
# terms, limits the stress that the wind exerts on the waves to a fraction of the total wind stress,
# limits the rate at which the source terms change the spectrum, and imposes an ``f^{-5}`` tail
# at high frequencies. All coefficients take the values used by WAVEWATCH III with WAM cycle 4 physics.

wind_speed = 15 # m s⁻¹
wind_input = PressureCorrelationInput(wind=wind_speed, direction=0)
dissipation = MeanSpectrumWhitecapping()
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

simulation = Simulation(model, Δt=5minutes, stop_time=48hours)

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
# We compare the significant wave height with the fetch-limited growth law of Kahma and Calkoen (1992),
# ``g² E / U⁴ = 5.2 × 10^{-7} χ^{0.9}`` with ``χ = g X / U²`` and ``E = H_s² / 16``, converted to a duration
# with the group velocity of the spectral peak, ``U ω_p / g = 13.7 χ^{-0.27}``, which gives ``g t / U ≈ 37.5 χ^{0.73}``.
# We also compare with a "fully developed" sea, for which [PiersonMoskowitz1964](@citet) found
# ``H_s ≈ 0.0246 \, U_{10}^2`` (in SI units) and ``T_p ≈ 7.7 \, U_{10} / g``.

Hs = FieldTimeSeries("duration_limited_growth.jld2", "Hs")
Tp = FieldTimeSeries("duration_limited_growth.jld2", "Tp")
elapsed_hours = Hs.times ./ 1hour
g = model.gravitational_acceleration

fig = Figure(size=(900, 380))
ax_h = Axis(fig[1, 1], xlabel="Time (hours)", ylabel="Significant wave height (m)")
ax_t = Axis(fig[1, 2], xlabel="Time (hours)", ylabel="Peak period (s)")
fetch(t) = (0.73 * g * t / wind_speed / 27.4)^(1 / 0.73)
growth_law(t) = min(4 * sqrt(5.2e-7 * fetch(t)^0.9) * wind_speed^2 / g, 0.0246 * wind_speed^2)
lines!(ax_h, elapsed_hours, interior(Hs, 1, 1, 1, :), linewidth=3, label="Ripple")
lines!(ax_h, elapsed_hours[2:end], growth_law.(Hs.times[2:end]), color=:gray, linestyle=:dot, label="Kahma & Calkoen (1992)")
hlines!(ax_h, 0.0246 * wind_speed^2, color=:black, linestyle=:dash, label="Fully developed")
lines!(ax_t, elapsed_hours, interior(Tp, 1, 1, 1, :), linewidth=3)
hlines!(ax_t, 7.7 * wind_speed / g, color=:black, linestyle=:dash)
axislegend(ax_h, position=:rb)
save("duration_limited_growth.png", fig)
nothing #hide

# ![](duration_limited_growth.png)
#
# The waves follow the empirical growth law for about a day, and reach the height of a fully developed
# sea after about 24 hours. They then continue to grow slowly, overshooting the Pierson-Moskowitz height by
# 20-30% after two days. WAM cycle 4 reduces this overshoot with a roughness length that depends on the
# wave-supported stress, which Ripple replaces with a cap on the wave-supported stress.
#
# The spectrum of wave action in the direction of the wind shows the peak
# moving to lower frequencies as the waves grow.

bands = [FieldTimeSeries("duration_limited_growth.jld2", "N$m") for m in 1:Nf]

fig = Figure(size=(700, 400))
ax = Axis(fig[1, 1], xlabel="Frequency (Hz)", ylabel="Downwind wave action (m⁴ s⁻¹)", xscale=log10, yscale=log10,
          limits=(nothing, (1e-3, 1e4)))

for time in (1hour, 3hours, 9hours, 27hours, 48hours)
    n = searchsortedfirst(Hs.times, time)
    lines!(ax, frequency, [max(bands[m][1, 1, 1, n], 1e-12) for m in 1:Nf], linewidth=3, label=prettytime(Hs.times[n]))
end

axislegend(ax, position=:rt)
save("duration_limited_spectrum.png", fig)
nothing #hide

# ![](duration_limited_spectrum.png)
