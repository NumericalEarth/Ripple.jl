# Ripple.jl — Agent Rules

## Project Overview

Ripple.jl is a spectral model for ocean surface waves built on Oceananigans.jl.
It solves for the wave action density `N(x, y, k, t)` on the product of the horizontal cells of an
Oceananigans grid and a two-dimensional spectral grid, and couples waves to currents following
Vanneste and Young (2026). Ripple uses Oceananigans' grids, fields, architectures, advection schemes,
`Simulation`, and output writers, and follows the conventions of Oceananigans.

## Language & Environment

- **Julia 1.10+** | CPU and GPU via `Oceananigans.Architectures`
- **Key packages**: Oceananigans.jl, KernelAbstractions.jl, Adapt.jl, OffsetArrays.jl, Atomix.jl
- CairoMakie is used by the examples and the documentation only; it is not a dependency of Ripple
- **Style**: explicit imports in `src/` (checked by tests); `using Oceananigans, Ripple` in examples and tests

## Critical Rules

### Kernel Functions (GPU compatibility)

- Use `@kernel` / `@index` (KernelAbstractions.jl), launched with Oceananigans' `launch!`
- Kernels must be **type-stable** and **allocation-free**
- Use `ifelse` — never short-circuiting `if`/`else` in kernels
- No error messages, no models inside kernels. Validate in constructors
- Mark functions called inside kernels with `@inline`
- **Never loop over grid points outside kernels**
- Kernels index the `data` of a `ProductField`, an `OffsetArray` with layout `data[i, j, 1, m, n]`
  that includes horizontal halos
- Source terms receive `fields = wave_fields(model)`, a `NamedTuple` of the `action`, `grid`, `spectral_grid`,
  and `clock`, and whatever state they precompute with `compute_source_state!`

### Type Stability & Memory

- All structs must be concretely typed; no `Any` fields and no lazily-allocated caches.
  Allocate storage when the model is built
- Type annotations are for **dispatch**, not documentation
- `time_step!` must not allocate arrays
- **Never hardcode Float64**: no literal `0.0` or `1.0` in kernels or constructors.
  Source terms and winds are converted to the float type of the grid by `with_float_type`

### Physics conventions

- Wave action is the action per unit area and unit density: `N = g Ψ / σ`, where `Ψ` is the wavenumber
  spectrum of surface elevation variance. Then `Hs = 4 √(∫ σ N d²k / g)`, and the pseudomomentum
  `∫ k N Q d²k` is the Stokes drift. Every diagnostic and source term must use this convention
- `ProductField`s store cell averages; spectral integrals are sums of cell averages times
  `spectral_cell_measures`, which are exact
- Transport and refraction are in flux form, and conserve action. Keep it that way
- Every change to numerics or physics needs a test against an analytical solution or a conservation law

### Imports

- Source code: explicit imports, all in `src/Ripple.jl`
- Examples/docs/tests: rely on `using Oceananigans, Ripple`; never explicitly import exported names.
  Ripple does not re-export Oceananigans names

### Docstrings

- **ALWAYS `jldoctest` blocks, NEVER plain `julia` blocks** in docstrings
- Include `# output`; prefer `show` methods over boolean comparisons
- Use unicode for math in code (`κ`, `φ`, `Δt`), and LaTeX in ```` ```math ```` blocks
- All exported names need docstrings (`checkdocs = :exports` in the docs build)

### Model Constructors

- `SpectralWaveModel(grid, spectral_grid; kw...)` — both grids are positional
- `velocities` is `nothing`, a `NamedTuple` `(; u, v)`, `PrescribedVelocities`, or `PseudomomentumVelocities`
- `advection` sets the default for both `horizontal_advection` and `spectral_advection`;
  `nothing` switches a process off
- Spectral grids take the architecture and float type as optional positional arguments,
  like Oceananigans grids: `PolarWaveVectorGrid(GPU(), Float32; κ, φ)`

## Naming Conventions

- **Files**: snake_case matching the type they define
- **Types/Constructors**: PascalCase only for true constructors
- **Functions**: snake_case; mutating functions end with `!`
- **Kernels**: prefix with underscore — `_compute_tendency!`. A leading underscore is reserved for kernels
- **Variables**: English long names or unicode math notation, never a mix (`air_density` or `ρₐ`, not `ρ_air`)
- Spectral coordinates are `κ` (wavenumber magnitude) and `φ` (direction)
- Keyword arguments match Oceananigans where they can: `gravitational_acceleration`, `timestepper`

## Module Structure

```
src/
├── Ripple.jl                # Module, imports, exports
├── utils.jl                 # Halo filling and small utilities
├── SpectralGrids/           # Polar, frequency-direction, and Cartesian spectral grids
├── product_field.jl         # ProductField (physical × spectral)
├── Diagnostics/             # Spectral moments, peaks, bulk statistics
├── initial_conditions/      # JONSWAP spectrum, Gaussian wave packet
├── winds.jl                 # Analytical winds and hurricanes
├── Coupling/                # Q-transform, Doppler velocity, pseudomomentum, coupling
├── Sources/                 # Source terms: wind input, dissipation, nonlinear interactions
└── Models/                  # SpectralWaveModel, tendencies, time stepping
```

## Common Pitfalls

1. **Missing halos**: the default `WENO()` needs three halo cells, which is the Oceananigans default
2. **Scalar indexing**: spectral grids hold device arrays. On the host, use
   `on_architecture(CPU(), spectral_grid)` or `spectral_table`
3. **Prescribed velocities**: call `update_coupling!(model)` after changing them
4. **Negative action**: every time-stepper stage clips `N ≥ 0`, which does not conserve action.
   Conservation tests must use initial conditions that are not clipped
5. **Stiff sources**: `DiscreteInteractionApproximation` is explicit and has no limiter; it needs small time steps
6. **Scope creep in PRs**: keep changes focused
7. **Modifying `Project.toml` dependencies**: only when the task requires it

## Testing and documentation

- `julia --project -e 'using Pkg; Pkg.test()'`; set `TEST_ARCHITECTURE=GPU` to test on a GPU.
  Tests build grids on `arch` from `test/setup.jl` and compare `Array`s on the host
- `julia --project=docs docs/make.jl` builds the documentation and runs the examples
- Examples use `Simulation`, callbacks, and output writers, plot from saved output with `FieldTimeSeries`,
  and `save` every figure. Never commit figures, movies, or output

## Git Workflow

Follow [ColPrac](https://github.com/SciML/ColPrac). Feature branches, descriptive commits,
update tests and docs with code changes, check CI before merging. Never push to `main`.
