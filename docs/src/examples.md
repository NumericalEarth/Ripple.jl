# Examples

The examples are scripts in the [`examples/`](https://github.com/NumericalEarth/Ripple.jl/tree/main/examples)
directory of the repository. Each one runs when this documentation is built, so that the
figures and movies on these pages are the output of the code that is shown.

1. [Dispersion of a wave packet](@ref): the propagation of swell across a one-dimensional basin,
   and the basics of running a `Simulation` and loading output.
2. [Refraction by a sheared current](@ref): a comparison with ray theory.
3. [Swell crossing an ocean eddy](@ref): Doppler shifting and refraction by a three-dimensional current.
4. [Swell refracting over a submerged shoal](@ref): refraction and shoaling by bathymetry.
5. [Growth of waves under a steady wind](@ref): wind input, whitecapping, and nonlinear interactions in a single column.
6. [The garden sprinkler effect](@ref): a numerical artifact of spectral models, and its alleviation.
7. [Waves under a translating hurricane](@ref): wind input from an analytical hurricane.
8. [Inertial oscillations driven by growing waves](@ref): two-way coupling of waves and a
   Lagrangian-mean current through the pseudomomentum, and conservation of the coupled energy.
8. [Two-way coupling of waves and an eddy](@ref): refraction of swell by an eddy, and the
   Craik-Leibovich forcing of the eddy by the refracted swell.

To run an example, instantiate the documentation environment and include the script:

```julia
using Pkg
Pkg.activate("docs")
Pkg.instantiate()
include("examples/wave_packet_dispersion.jl")
```
