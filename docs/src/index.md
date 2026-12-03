# Ripple.jl

Ripple.jl is a spectral model for ocean surface waves built on [Oceananigans](https://github.com/CliMA/Oceananigans.jl).
It solves for the wave action density ``N(x, y, \boldsymbol{k}, t)`` on the product of a horizontal grid
and a spectral grid, and couples waves to currents following the consistent wave-current model
of [VannesteYoung2026](@citet).

Ripple uses Oceananigans' grids, fields, architectures, advection schemes, `Simulation`s, and output writers.
Scripts start with

```julia
using Oceananigans
using Ripple
```

## Quick start

The following propagates a packet of swell across a periodic domain,
and saves the significant wave height:

```julia
using Oceananigans
using Oceananigans.Units
using Ripple

grid = RectilinearGrid(size=(128, 128), extent=(500kilometers, 500kilometers), topology=(Periodic, Periodic, Flat))
spectral_grid = PolarWaveVectorGrid(κ=range(0.02, 0.1, length=16), φ=range(0, 2π, length=25)[1:24])
model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)

packet = GaussianWavePacket(x0=100kilometers, y0=250kilometers, kx0=0.05, ky0=0,
                            spatial_width=30kilometers, spectral_width=0.01)
set!(model, N=packet)

simulation = Simulation(model, Δt=2minutes, stop_time=6hours)
simulation.output_writers[:waves] = JLD2Writer(model, (; Hs = significant_wave_height(model.action)),
                                               filename = "swell.jld2",
                                               schedule = TimeInterval(30minutes))
run!(simulation)
```

The [Examples](@ref) cover propagation, refraction by currents, growth under wind, and hurricanes.

## Overview

```@contents
Pages = ["notation.md", "theory.md", "model.md", "examples.md", "api_reference.md"]
Depth = 1
```
