# Building models

```@meta
DocTestSetup = quote
    using Oceananigans
    using Ripple
end
```

A [`SpectralWaveModel`](@ref) needs a horizontal grid and a spectral grid:

```jldoctest model
using Oceananigans
using Ripple

grid = RectilinearGrid(size=(32, 32), extent=(100e3, 100e3), topology=(Periodic, Periodic, Flat))
spectral_grid = FrequencyDirectionGrid(frequency=[0.05 * 1.1^(m - 1) for m in 1:24], φ=range(0, 2π, length=25)[1:24])
model = SpectralWaveModel(grid, spectral_grid)

# output
SpectralWaveModel{CPU, Float64}(time = 0 seconds, iteration = 0)
├── grid: 32×32×1 RectilinearGrid{Float64, Periodic, Periodic, Flat} on CPU with 3×3×0 halo
├── spectral_grid: 24×24 FrequencyDirectionGrid{Float64, Bounded, Periodic} on CPU
├── timestepper: ForwardEulerTimeStepper
├── depth: InfiniteDepth
├── horizontal_advection: WENO(order=5)
├── spectral_advection: WENO(order=5)
├── sources: Nothing
├── coupling: Nothing
└── propagation_smoothing: Nothing
```

## Grids

The horizontal grid is any Oceananigans grid with uniform spacing in `x` and `y`. Wave action lives on its horizontal
cells, so a grid that is `Flat` in the vertical is enough unless the vertical grid is used to describe currents.

Three spectral grids are available:

- [`PolarWaveVectorGrid`](@ref), with wavenumber magnitudes `κ` and directions `φ`;
- [`FrequencyDirectionGrid`](@ref), a polar grid that is labeled with frequencies;
- [`CartesianWaveVectorGrid`](@ref), with wavevector components `kx` and `ky`.

## Wave action

`model.action` is a [`ProductField`](@ref). `set!` accepts a number, an array, or a function of `(x, y, kx, ky)`,
such as [`JONSWAPSpectrum`](@ref) and [`GaussianWavePacket`](@ref):

```jldoctest model
set!(model, N=JONSWAPSpectrum(Hs=2, Tp=8))
Hs = significant_wave_height(model.action)
round(maximum(Hs))

# output
2.0
```

Diagnostics such as [`significant_wave_height`](@ref), [`m0`](@ref), [`mean_direction`](@ref) and
[`peak_frequency`](@ref) return Oceananigans `Field`s, which can be recomputed with `compute!`, plotted,
and passed to output writers. [`physical_field`](@ref) returns the `Field` of a single spectral cell.
The wave action itself can also be passed to output writers, which save it as an array of
size `(Nx + 2Hx, Ny + 2Hy, 1, Nκ, Nφ)` that includes halo cells.

## Transport

`horizontal_advection` is an Oceananigans advection scheme, or `nothing` for models without propagation.
`depth` sets the dispersion relation, the group velocity, refraction and shoaling over variable bathymetry,
and the Q-transform: a number, function, `Field`, or a grid with a bottom such as an `ImmersedBoundaryGrid`.
By default it is the depth of the model grid, or of the grid of the `velocities`, and [`InfiniteDepth`](@ref)
if neither resolves the vertical.
[`SpatialAveraging`](@ref) alleviates the "garden sprinkler effect".

## Currents

`velocities` couples waves to the Lagrangian-mean current:

- `velocities = (; u, v)` or [`PrescribedVelocities`](@ref) prescribes the current;
- [`PseudomomentumVelocities`](@ref) uses the pseudomomentum of the waves themselves.

Currents Doppler-shift the waves and, with `spectral_advection = WENO()`, refract them.
Coupling requires a [`PolarWaveVectorGrid`](@ref). The pseudomomentum that forces the currents in the model
of [VannesteYoung2026](@citet) is computed by [`pseudomomentum_fields`](@ref) and [`compute_pseudomomentum_tendency!`](@ref).

## Sources

`sources` is a source term, a [`SourceTermSet`](@ref), or [`PrecomputedSources`](@ref):

```jldoctest model
wind_input = PressureCorrelationInput(wind=15)
dissipation = MeanSpectrumWhitecapping()
nonlinear = DiscreteInteractionApproximation()
sources = PrecomputedSources(; wind_input, dissipation, nonlinear)
model = SpectralWaveModel(grid, spectral_grid; sources, timestepper=:SemiImplicitEuler)
model.sources

# output
PrecomputedSources
```

| Source term | Description |
|:------------|:------------|
| [`PressureCorrelationInput`](@ref) | Wind input of [Janssen1991](@citet) |
| [`MeanSpectrumWhitecapping`](@ref) | Whitecapping in terms of the mean steepness, as in WAM cycle 4 |
| [`DiscreteInteractionApproximation`](@ref) | Quadruplet interactions |
| [`SourceLimiter`](@ref), [`HighFrequencyTail`](@ref) | Limiter and diagnostic tail used by `PrecomputedSources` with a `PressureCorrelationInput` |
| [`LinearWindInput`](@ref), [`ExponentialWindInput`](@ref), [`PowerLawWindInput`](@ref), [`WaveAgeWindInput`](@ref) | Idealized growth at a prescribed rate |
| [`WhitecappingDissipation`](@ref), [`DepthLimitedBreaking`](@ref), [`FrequencyDissipation`](@ref), [`WavenumberDissipation`](@ref), [`BottomFriction`](@ref), [`IceDamping`](@ref), [`SwellDissipation`](@ref) | Idealized damping at a prescribed rate |
| [`RelaxationToSpectrum`](@ref) | Relaxation to a target spectrum |

New source terms subtype `Ripple.AbstractSourceTerm` and implement `Ripple.source_split`.

## Running on GPUs

Build both grids on the `GPU()`:

```julia
using CUDA

grid = RectilinearGrid(GPU(), size=(512, 512), extent=(1e6, 1e6), topology=(Periodic, Periodic, Flat))
spectral_grid = PolarWaveVectorGrid(GPU(), κ=range(0.02, 0.2, length=32), φ=range(0, 2π, length=37)[1:36])
```
