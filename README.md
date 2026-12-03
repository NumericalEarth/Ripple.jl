# Ripple.jl

[![CI](https://github.com/NumericalEarth/Ripple.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/NumericalEarth/Ripple.jl/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://NumericalEarth.github.io/RippleDocumentation/dev/)

Ripple.jl is a spectral model for ocean surface waves built on [Oceananigans](https://github.com/CliMA/Oceananigans.jl).
It runs on CPUs and GPUs, and is based on the consistent model for the coupling of waves and currents
derived by [Vanneste and Young (2026)](https://arxiv.org/abs/2602.21976).

Ripple solves for the wave action density $N(x, y, \boldsymbol{k}, t)$, which obeys

$$ \partial_t N + \nabla_{\boldsymbol{x}} \cdot \left ( N \nabla_{\boldsymbol{k}} \Omega \right ) - \nabla_{\boldsymbol{k}} \cdot \left ( N \nabla_{\boldsymbol{x}} \Omega \right ) = S $$

where $S$ represents the generation of waves by wind, dissipation, and nonlinear interactions.
Waves are coupled to the Lagrangian-mean current $\boldsymbol{u}^L$ through the dispersion relation

$$ \Omega = \sigma + \boldsymbol{k} \cdot \boldsymbol{U} $$

where $\sigma = \sqrt{g \kappa \tanh (\kappa d)}$ is the intrinsic frequency of waves with wavenumber magnitude
$\kappa = |\boldsymbol{k}|$ in water of depth $d$. The "Doppler velocity" $\boldsymbol{U}$ is a vertical average of the current,

$$ \boldsymbol{U}(x, y, \kappa) = \int_{-d}^0 \boldsymbol{u}^L \, Q(z, \kappa) \, \mathrm{d} z
\qquad \text{with} \qquad
Q(z, \kappa) = \frac{2 \kappa \cosh(2 \kappa (z + d))}{\sinh(2 \kappa d)} . $$

The same kernel $Q$ distributes the pseudomomentum of the waves, which forces the current, over depth.
When the pseudomomentum is included in the equations for $\boldsymbol{u}^L$, the coupled system conserves energy.

## Installation

Ripple is not registered yet:

```julia
using Pkg
Pkg.add(url="https://github.com/NumericalEarth/Ripple.jl")
```

## Quick start

Ripple uses Oceananigans' grids, fields, `Simulation`s, and output writers.
The following script sends 10-second swell across an ocean eddy, which refracts it:

```julia
using Oceananigans
using Oceananigans.Units
using Ripple

L = 200kilometers
grid = RectilinearGrid(size=(96, 96, 8), x=(0, L), y=(0, L), z=(-200, 0),
                       topology=(Periodic, Periodic, Bounded))

spectral_grid = PolarWaveVectorGrid(κ=range(2π / 300, 2π / 100, length=12),
                                    φ=range(-π, π, length=37)[1:36])

# An eddy with a radius of 25 km and currents of 1 m s⁻¹
R = 25kilometers
ψ = Field{Face, Face, Center}(grid)
set!(ψ, (x, y, z) -> R * exp(1/2) * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2) * exp(z / 100))
u = Field(-∂y(ψ))
v = Field(∂x(ψ))

model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper=:RK3)
set!(model, N=JONSWAPSpectrum(Hs=2, Tp=10, direction=0, spread=deg2rad(10)))

simulation = Simulation(model, Δt=1minute, stop_time=10hours)

Hs = significant_wave_height(model.action)
simulation.output_writers[:waves] = JLD2Writer(model, (; Hs),
                                               filename = "swell.jld2",
                                               schedule = TimeInterval(10minutes))

run!(simulation)
```

To run on a GPU, build both grids with `GPU()` as their first argument.

## Documentation and examples

The [documentation](https://NumericalEarth.github.io/RippleDocumentation/dev/) describes the theory and
numerical methods behind Ripple, and includes examples with figures and movies. The examples are scripts in `examples/`:

- `wave_packet_dispersion.jl`: the dispersion of a packet of swell
- `refraction_by_shear.jl`: refraction by a sheared current, compared with ray theory
- `vortex_refraction.jl`: swell crossing an ocean eddy
- `duration_limited_growth.jl`: the growth of waves under a steady wind
- `garden_sprinkler.jl`: the garden sprinkler effect and its alleviation
- `translating_hurricane.jl`: waves under a translating hurricane

## Status

Ripple is under development, and its source terms have not been calibrated against observations.
See [`CONTRIBUTING.md`](CONTRIBUTING.md) to get involved.
