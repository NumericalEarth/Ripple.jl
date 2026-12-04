# # Inertial oscillations driven by growing waves
#
# When the wind raises waves over a rotating ocean, the waves acquire pseudomomentum, and the
# Lagrangian-mean current must respond. [Hasselmann1970](@citet) showed that the response is an
# inertial oscillation. This example reproduces that problem in the form of [VannesteYoung2026](@citet),
# coupling Ripple's wave model to an Oceananigans `HydrostaticFreeSurfaceModel` for the
# Lagrangian-mean velocity ``\boldsymbol{u}^L``. The waves feed back on the current through the
# Craik-Leibovich momentum equation, which for a horizontally uniform flow reduces to
#
# ```math
# ∂_t \boldsymbol{u}^L + f \hat{\boldsymbol{z}} × \boldsymbol{u}^L = ∂_t \boldsymbol{p} ,
# ```
#
# and the current feeds back on the waves through the Doppler shift ``\boldsymbol{k} ⋅ \boldsymbol{U}``.
# The wind is represented as the relaxation ``N^∘ = α (N_⋆ - N)`` of the wave action towards a target
# spectrum ``N_⋆``, so that ``N = (1 - e^{-α t}) N_⋆`` and ``\boldsymbol{p} = (1 - e^{-α t}) \boldsymbol{p}_⋆``.
# The Lagrangian-mean velocity at each depth is then
#
# ```math
# u^L + i v^L = \frac{α p_⋆}{α - i f} \left ( e^{-i f t} - e^{-α t} \right ) .
# ```

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## The waves
#
# The waves are horizontally uniform, so the wave grid has a single horizontal cell.
# They relax towards a JONSWAP spectrum with ``H_s = 2`` m and ``T_p = 8`` s, propagating in ``+x``.

wave_grid = RectilinearGrid(size=(1, 1), x=(0, 1), y=(0, 1), topology=(Periodic, Periodic, Flat))

Nκ, Nφ = 32, 24
κ = [0.02 * 1.08^(m - 1) for m in 1:Nκ]
spectral_grid = PolarWaveVectorGrid(; κ, φ=range(-π, π, length=Nφ+1)[1:Nφ])

target = JONSWAPSpectrum(Hs=2, Tp=8, direction=0)
f = 1e-4 # s⁻¹
α = f    # the waves grow over an inertial timescale
wind = RelaxationToSpectrum(target; timescale=1/α)

# ## The Lagrangian-mean current
#
# The current lives on a single column, 200 m deep, with vertical spacing that is fine near the surface
# where the pseudomomentum is concentrated. The momentum equation has no advection, pressure gradient,
# or friction: only Coriolis and the forcing ``∂_t \boldsymbol{p}``, which is stored in two fields.

H = 200
Nz = 48
z = [-H * (1 - k / Nz)^2 for k in 0:Nz]
ocean_grid = RectilinearGrid(; size=(1, 1, Nz), x=(0, 1), y=(0, 1), z, topology=(Periodic, Periodic, Bounded))

∂t_pu = XFaceField(ocean_grid)
∂t_pv = YFaceField(ocean_grid)

ocean = HydrostaticFreeSurfaceModel(ocean_grid; coriolis = FPlane(; f),
                                    momentum_advection = nothing, buoyancy = nothing, tracers = (),
                                    forcing = (u=∂t_pu, v=∂t_pv),
                                    timestepper = :SplitRungeKutta3)

# The wave model sees the ocean velocities as `PrescribedVelocities`; we call `update_coupling!`
# after every ocean step. The Q-transform uses the vertical grid of the ocean.

u, v, w = ocean.velocities
waves = SpectralWaveModel(wave_grid, spectral_grid; velocities = PrescribedVelocities(u, v),
                          sources = wind, horizontal_advection = nothing, timestepper = :RK3)

# ## Coupling
#
# The waves run one step ahead of the ocean: after each wave step from ``N⁻`` to ``N⁺``,
# `compute_pseudomomentum_tendency!` evaluates ``∂_t \boldsymbol{p} = (\boldsymbol{p}⁺ - \boldsymbol{p}⁻) / Δt``
# on the ocean grid, which forces the next ocean step.

Δt = 5minutes
N⁻ = deepcopy(waves.action)
coupling = waves.coupling

function step_waves!(waves, N⁻, Δt)
    copyto!(N⁻.data, waves.action.data)
    time_step!(waves, Δt)
    compute_pseudomomentum_tendency!(∂t_pu, ∂t_pv, waves.action, N⁻, Δt, coupling.depth, coupling.qtransform)
    return nothing
end

step_waves!(waves, N⁻, Δt)

# ## Energy
#
# The coupled energy of [VannesteYoung2026](@citet) is
#
# ```math
# E = ∫ \tfrac{1}{2} |\boldsymbol{u}^L|^2 \, dz + ∫∫ σ N \, d^2\boldsymbol{k} .
# ```
#
# Coriolis does no work, so the kinetic energy changes only through the work ``∫ \boldsymbol{u}^L ⋅ ∂_t \boldsymbol{p} \, dz``
# of the waves on the current, and the wave energy only through the wind, ``∫∫ σ N^∘ \, d^2\boldsymbol{k}``.
# Once the waves are fully grown, ``N^∘ → 0``, ``∂_t \boldsymbol{p} → 0``, and ``E`` is conserved.
# We track ``E`` and the accumulated work done by the waves on the current.

g = waves.gravitational_acceleration
Δz = zspacings(ocean_grid, Center())[:]
column(field) = Array(interior(field, 1, 1, :))
kinetic_energy() = sum((column(u) .^ 2 .+ column(v) .^ 2) ./ 2 .* Δz)
work_density() = sum((column(u) .* column(∂t_pu) .+ column(v) .* column(∂t_pv)) .* Δz)

# The ocean starts from rest and the waves from calm. Since the waves run one step ahead,
# the wave energy recorded at time ``t`` is the wave energy at ``t + Δt``.

diagnostics = (time=[0.0], wave_energy=[0.0], kinetic_energy=[0.0], work=[0.0])

simulation = Simulation(ocean; Δt, stop_time=4days)

# The work done during each ocean step is evaluated with the trapezoidal rule, using the
# velocity before the step (stored in `previous_work`) and after it.

previous_work = Ref(0.0)

function couple!(sim)
    iteration(sim) == 0 && return nothing # callbacks are also called when the simulation is initialized
    work = diagnostics.work[end] + sim.Δt * (previous_work[] + work_density()) / 2
    update_coupling!(waves)
    step_waves!(waves, N⁻, sim.Δt)
    previous_work[] = work_density()

    push!(diagnostics.time, time(sim))
    push!(diagnostics.wave_energy, total_deep_water_energy(waves.action; gravitational_acceleration=g))
    push!(diagnostics.kinetic_energy, kinetic_energy())
    push!(diagnostics.work, work)
    return nothing
end

add_callback!(simulation, couple!)

progress(sim) = @info @sprintf("Time: %s, surface uᴸ: (%.3f, %.3f) m s⁻¹", prettytime(sim),
                               u[1, 1, Nz], v[1, 1, Nz])
add_callback!(simulation, progress, TimeInterval(12hours))

simulation.output_writers[:velocities] = JLD2Writer(ocean, (; u, v),
                                                    filename = "wind_driven_inertial_oscillation.jld2",
                                                    schedule = TimeInterval(30minutes),
                                                    overwrite_files = true)

run!(simulation)

# ## Comparison with the analytic solution
#
# The target pseudomomentum ``\boldsymbol{p}_⋆(z)`` is the pseudomomentum of the target spectrum,
# averaged over the cells of the ocean grid.

N★ = WaveActionField(wave_grid, spectral_grid)
set!(N★, target)
p★u, p★v = pseudomomentum_fields(N★, coupling.depth, coupling.qtransform)
p★ = interior(p★u, 1, 1, :)

analytic_velocity(t) = @. α * p★ / (α - im * f) * (exp(-im * f * t) - exp(-α * t))

ut = FieldTimeSeries("wind_driven_inertial_oscillation.jld2", "u")
vt = FieldTimeSeries("wind_driven_inertial_oscillation.jld2", "v")
times = ut.times
zc = znodes(ocean_grid, Center())

surface_u = [ut[n][1, 1, Nz] for n in eachindex(times)]
surface_v = [vt[n][1, 1, Nz] for n in eachindex(times)]
analytic_surface = [analytic_velocity(t)[Nz] for t in times]

fig = Figure(size=(1000, 420))
ax_hodograph = Axis(fig[1, 1], xlabel="uᴸ (m s⁻¹)", ylabel="vᴸ (m s⁻¹)", aspect=DataAspect(),
                    title="Surface velocity")
lines!(ax_hodograph, surface_u, surface_v, linewidth=3, label="Ripple + Oceananigans")
lines!(ax_hodograph, real.(analytic_surface), imag.(analytic_surface), color=:black, linestyle=:dash, label="Analytic")
axislegend(ax_hodograph, position=:lb)

ax_time = Axis(fig[1, 2], xlabel="Time (inertial periods)", ylabel="Surface velocity (m s⁻¹)")
inertial_periods = times .* f ./ 2π
lines!(ax_time, inertial_periods, surface_u, linewidth=3, label="uᴸ")
lines!(ax_time, inertial_periods, surface_v, linewidth=3, label="vᴸ")
lines!(ax_time, inertial_periods, real.(analytic_surface), color=:black, linestyle=:dash, label="Analytic")
lines!(ax_time, inertial_periods, imag.(analytic_surface), color=:black, linestyle=:dash)
axislegend(ax_time, position=:rb)
save("wind_driven_inertial_oscillation_velocity.png", fig)
nothing #hide

# ![](wind_driven_inertial_oscillation_velocity.png)
#
# ## Conservation of energy
#
# The wave energy saturates at the energy of the target spectrum. The kinetic energy of the
# inertial oscillation is a tiny, ``O(ϵ⁴)``, fraction of the wave energy, and it is supplied by the work done
# by the waves on the current. [VannesteYoung2026](@citet) show that the kinetic energy tends to
# ``\tfrac{1}{2} α² ∫ p_⋆^2 dz / (α² + f²)``. The difference between the kinetic energy and the
# accumulated work measures the error in the coupled energy budget.

t = diagnostics.time
Ew = diagnostics.wave_energy
KE = diagnostics.kinetic_energy
W = diagnostics.work
KE∞ = α^2 * sum(@. p★^2 * Δz) / 2 / (α^2 + f^2)

fig = Figure(size=(1000, 420))
ax_w = Axis(fig[1, 1], xlabel="Time (inertial periods)", ylabel="Energy (m³ s⁻²)", title="Wave energy, ∫∫ σ N d²k")
lines!(ax_w, t .* f ./ 2π, Ew, linewidth=3)
hlines!(ax_w, total_deep_water_energy(N★; gravitational_acceleration=g), color=:black, linestyle=:dash)

ax_k = Axis(fig[1, 2], xlabel="Time (inertial periods)", ylabel="Energy (m³ s⁻²)", title="Mean-flow energy, ∫ |uᴸ|²/2 dz")
lines!(ax_k, t .* f ./ 2π, KE, linewidth=3, label="Kinetic energy")
lines!(ax_k, t .* f ./ 2π, W, linewidth=2, linestyle=:dot, color=:orange, label="Work by waves, ∫∫ uᴸ⋅∂ₜp dz dt")
lines!(ax_k, t .* f ./ 2π, KE .- W, linewidth=2, color=:gray, label="Budget residual")
hlines!(ax_k, KE∞, color=:black, linestyle=:dash, label="α² ∫ p★² dz / 2(α² + f²)")
axislegend(ax_k, position=:rc)
save("wind_driven_inertial_oscillation_energy.png", fig)

@info @sprintf("Final kinetic energy: %.3e, theory: %.3e, budget residual: %.1e", KE[end], KE∞, KE[end] - W[end])
nothing #hide

# ![](wind_driven_inertial_oscillation_energy.png)
#
# ## A movie of the velocity profile
#
# The current is confined to within a few meters of the surface, the depth ``1 / 2κ`` of the pseudomomentum.

n = Observable(1)
u_profile = @lift interior(ut[$n], 1, 1, :)
v_profile = @lift interior(vt[$n], 1, 1, :)
title = @lift @sprintf("t = %.2f inertial periods", times[$n] * f / 2π)

fig = Figure(size=(500, 600))
ax = Axis(fig[1, 1], xlabel="Velocity (m s⁻¹)", ylabel="z (m)", title=title,
          limits=((-1.1, 1.1) .* maximum(abs, p★), (-20, 0)))
lines!(ax, u_profile, zc, linewidth=3, label="uᴸ")
lines!(ax, v_profile, zc, linewidth=3, label="vᴸ")
axislegend(ax, position=:rb)

record(fig, "wind_driven_inertial_oscillation.mp4", eachindex(times), framerate=16) do nn
    n[] = nn
end
nothing #hide

# ![](wind_driven_inertial_oscillation.mp4)
