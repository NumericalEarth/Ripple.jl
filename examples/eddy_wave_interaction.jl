# # Two-way coupling of waves and an eddy
#
# In the example "Swell crossing an ocean eddy", the eddy refracts the swell but the swell does not
# affect the eddy. Here we close the loop: the eddy is the Lagrangian-mean velocity ``\boldsymbol{u}^L``
# of an Oceananigans `NonhydrostaticModel`, and it obeys the Craik-Leibovich equation of [VannesteYoung2026](@citet),
#
# ```math
# ∂_t \boldsymbol{u}^L + (\boldsymbol{u}^L ⋅ ∇) \boldsymbol{u}^L + ∇ π
# = ∂_t \boldsymbol{p} + (∇ × \boldsymbol{p}) × \boldsymbol{u}^L ,
# \qquad ∇ ⋅ \boldsymbol{u}^L = 0 ,
# ```
#
# where ``\boldsymbol{p} = ∬ Q \boldsymbol{k} N \, d^2\boldsymbol{k}`` is the pseudomomentum of the waves.
# The current refracts the waves, which changes their pseudomomentum, which forces the current.
# The coupled system conserves the energy
#
# ```math
# E = ∫ \tfrac{1}{2} |\boldsymbol{u}^L|^2 \, dV + ∬∬ σ N \, d^2\boldsymbol{k} \, d^2\boldsymbol{x} .
# ```

using Oceananigans
using Oceananigans.Units
using Ripple
using CairoMakie
using Printf

# ## Grids
#
# The ocean is 20 km wide, periodic, and 50 m deep, with vertical cells that are finest near the surface,
# where the pseudomomentum is concentrated. The waves live on the same horizontal grid.
# The wavenumber grid must contain the whole spectrum and resolve its peak: the ends of the
# wavenumber grid carry no flux, so waves that are refracted through a truncated tail of the spectrum
# would change the wave energy without exchanging it with the current.

L = 20kilometers
H = 50
Nx, Nz = 64, 16
z = [-H * (1 - k / Nz)^2 for k in 0:Nz]

ocean_grid = RectilinearGrid(; size=(Nx, Nx, Nz), halo=(3, 3, 3), x=(0, L), y=(0, L), z,
                             topology=(Periodic, Periodic, Bounded))

wave_grid = RectilinearGrid(size=(Nx, Nx), halo=(3, 3), x=(0, L), y=(0, L),
                            topology=(Periodic, Periodic, Flat))

spectral_grid = PolarWaveVectorGrid(κ=range(0.02, 0.2, length=48),
                                    φ=range(-π, π, length=37)[1:36])

# ## The Lagrangian-mean flow
#
# [`CraikLeibovichForcing`](@ref) stores the pseudomomentum and its tendency on the ocean grid,
# and [`momentum_forcing`](@ref) turns it into forcing for the three velocity components.
# The advection scheme is centered, which conserves energy.

wave_forcing = CraikLeibovichForcing(ocean_grid)
ocean = NonhydrostaticModel(ocean_grid; advection=Centered(), forcing=momentum_forcing(wave_forcing))

# The eddy is barotropic, with the Gaussian streamfunction ``ψ = ψ₀ \exp(-r² / 2R²)``
# and a maximum speed of 1 m s⁻¹. Without waves, it is a steady solution of the Euler equations.

R = L / 8
u₀ = 1
ψ = Field{Face, Face, Center}(ocean_grid)
set!(ψ, (x, y, z) -> u₀ * R * exp(1/2) * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2))
set!(ocean, u=Field(-∂y(ψ)), v=Field(∂x(ψ)))

# ## The waves
#
# The waves are narrow-banded swell with a significant wave height of 3 m and a period of 8 s, traveling in the
# ``+x`` direction: their action is Gaussian in wavenumber, with a width of a fifth of the peak wavenumber,
# and has a directional spread of about 20 degrees.
# The ocean velocities are `PrescribedVelocities` for the waves, and the Q-transform uses the ocean grid.
# We use centered advection in physical space, which is consistent with the centered differences
# of the Doppler velocity that refract the waves.

u, v, w = ocean.velocities
waves = SpectralWaveModel(wave_grid, spectral_grid; velocities=PrescribedVelocities(u, v),
                          horizontal_advection=Centered(), timestepper=:RK3)

κₚ = (2π / 8)^2 / waves.gravitational_acceleration
swell(x, y, kx, ky) = exp(-(hypot(kx, ky) - κₚ)^2 / (2 * (κₚ / 5)^2) + 8 * (cos(atan(ky, kx)) - 1))
set!(waves, N=swell)

# We scale the action so that ``H_s = 4 \sqrt{E / g} = 3`` m, where ``E`` is the energy per unit area.

Hs₀ = 3
E = total_deep_water_energy(waves.action) / L^2
set!(waves, N=interior(waves.action) .* (waves.gravitational_acceleration * Hs₀^2 / 16 / E))

# ## Coupling
#
# Each coupled step advances the waves from ``N⁻`` to ``N⁺`` with the current at the start of the step.
# Then [`compute_craik_leibovich_forcing!`](@ref) evaluates ``∂_t \boldsymbol{p} = (\boldsymbol{p}⁺ - \boldsymbol{p}⁻) / Δt``
# and the pseudomomentum ``(\boldsymbol{p}⁺ + \boldsymbol{p}⁻) / 2`` in the vortex force, the ocean takes a step
# over the same interval, and the Doppler velocity seen by the waves is updated.

Δt = 15
N⁻ = deepcopy(waves.action)
simulation = Simulation(waves; Δt, stop_time=90minutes)

function couple!(sim)
    iteration(sim) == 0 && return nothing # callbacks are also called when the simulation is initialized
    compute_craik_leibovich_forcing!(wave_forcing, waves.action, N⁻, sim.Δt, waves.coupling)
    time_step!(ocean, sim.Δt)
    update_coupling!(waves)
    copyto!(parent(N⁻.data), parent(waves.action.data))
    return nothing
end

add_callback!(simulation, couple!)

# ## Diagnostics
#
# We track the kinetic energy of the current and the energy of the waves,

g = waves.gravitational_acceleration
kinetic_energy = Field(Integral((u^2 + v^2 + w^2) / 2))
energies = (time=Float64[], kinetic=Float64[], waves=Float64[])

function record_energies!(sim)
    compute!(kinetic_energy)
    push!(energies.time, time(sim))
    push!(energies.kinetic, sum(interior(kinetic_energy)))
    push!(energies.waves, total_deep_water_energy(waves.action; gravitational_acceleration=g))
    return nothing
end

add_callback!(simulation, record_energies!)

# and save the significant wave height and the change in the surface velocity,
# which is caused by the waves.

Hs = significant_wave_height(waves.action)
u_initial = deepcopy(u)
v_initial = deepcopy(v)
δu = Field(u - u_initial)
δv = Field(v - v_initial)

simulation.output_writers[:fields] = JLD2Writer(waves, (; Hs, δu, δv),
                                                filename = "eddy_wave_interaction.jld2",
                                                schedule = TimeInterval(3minutes),
                                                overwrite_files = true)

progress(sim) = @info @sprintf("Time: %s, max|δu|: %.3f m s⁻¹", prettytime(sim), maximum(abs, interior(compute!(δu))))
add_callback!(simulation, progress, TimeInterval(15minutes))

run!(simulation)

# ## Energy
#
# The waves lose energy as they cross the eddy and the eddy gains it, or vice versa. The sum is
# conserved up to the discretization error of the coupling, which shrinks as the resolution is refined.

t = energies.time ./ 60
ΔEk = energies.kinetic .- energies.kinetic[1]
ΔEw = energies.waves .- energies.waves[1]

fig = Figure(size=(700, 400))
ax = Axis(fig[1, 1], xlabel="Time (minutes)", ylabel="Energy change (m⁵ s⁻²)")
lines!(ax, t, ΔEk, linewidth=3, label="Kinetic energy of the current")
lines!(ax, t, ΔEw, linewidth=3, label="Energy of the waves")
lines!(ax, t, ΔEk .+ ΔEw, linewidth=3, color=:black, label="Total")
axislegend(ax, position=:rb)
save("eddy_wave_interaction_energy.png", fig)

@info @sprintf("Energy exchanged: %.3e, change in total energy: %.3e",
               maximum(abs, ΔEw), maximum(abs, ΔEk .+ ΔEw))
nothing #hide

# ![](eddy_wave_interaction_energy.png)
#
# ## A movie
#
# The eddy refracts the waves into a band of high waves on one side of the eddy. The waves in turn
# accelerate the current near the surface, where their pseudomomentum is concentrated.

Hst = FieldTimeSeries("eddy_wave_interaction.jld2", "Hs")
δut = FieldTimeSeries("eddy_wave_interaction.jld2", "δu")
δvt = FieldTimeSeries("eddy_wave_interaction.jld2", "δv")
times = Hst.times
x = xnodes(wave_grid, Center()) ./ 1kilometer
y = ynodes(wave_grid, Center()) ./ 1kilometer
xu = xnodes(ocean_grid, Face()) ./ 1kilometer
zc = znodes(ocean_grid, Center())

n = Observable(length(times))
Hsₙ = @lift interior(Hst[$n], :, :, 1)
δu_surface = @lift interior(δut[$n], :, :, Nz)
δu_section = @lift interior(δut[$n], :, Nx ÷ 2, :)
δv_surface = @lift interior(δvt[$n], :, :, Nz)
title = @lift @sprintf("t = %s", prettytime(times[$n]))

δu_max = maximum(abs, interior(δut[end], :, :, Nz))
Hs_limits = extrema(interior(Hst[end]))

fig = Figure(size=(1200, 800))
Label(fig[0, 1:3], title, fontsize=20)

ax_H = Axis(fig[1, 1], xlabel="x (km)", ylabel="y (km)", aspect=DataAspect(), title="Significant wave height")
hm = heatmap!(ax_H, x, y, Hsₙ, colormap=:viridis, colorrange=Hs_limits)
Colorbar(fig[2, 1], hm, vertical=false, label="Hs (m)")

ax_u = Axis(fig[1, 2], xlabel="x (km)", ylabel="y (km)", aspect=DataAspect(), title="Surface δu = uᴸ(t) - uᴸ(0)")
hm = heatmap!(ax_u, xu, y, δu_surface, colormap=:balance, colorrange=(-δu_max, δu_max))
Colorbar(fig[2, 2], hm, vertical=false, label="δu (m s⁻¹)")

ax_v = Axis(fig[1, 3], xlabel="x (km)", ylabel="y (km)", aspect=DataAspect(), title="Surface δv = vᴸ(t) - vᴸ(0)")
hm = heatmap!(ax_v, x, xu, δv_surface, colormap=:balance, colorrange=(-δu_max, δu_max))
Colorbar(fig[2, 3], hm, vertical=false, label="δv (m s⁻¹)")

ax_z = Axis(fig[3, 1:3], xlabel="x (km)", ylabel="z (m)", title="δu through the center of the eddy",
            limits=(nothing, (-20, 0)))
hm = heatmap!(ax_z, xu, zc, δu_section, colormap=:balance, colorrange=(-δu_max, δu_max))
Colorbar(fig[3, 4], hm, label="δu (m s⁻¹)")

save("eddy_wave_interaction.png", fig)
nothing #hide

# ![](eddy_wave_interaction.png)

record(fig, "eddy_wave_interaction.mp4", eachindex(times), framerate=8) do nn
    n[] = nn
end
nothing #hide

# ![](eddy_wave_interaction.mp4)
