using Test
using Oceananigans
using Oceananigans.Units
using Ripple

# Tests run on the architecture named by the environment variable `TEST_ARCHITECTURE`: "CPU" (default) or "GPU".
# GPU tests require CUDA in the test environment.
if get(ENV, "TEST_ARCHITECTURE", "CPU") == "GPU"
    @eval using CUDA
    const arch = GPU()
else
    const arch = CPU()
end

# Copies of device data on the CPU, for comparisons without scalar indexing
host(a::AbstractArray) = Array(a)
host(f::Oceananigans.Fields.AbstractField) = Array(interior(f))
host(f::ProductField) = Array(interior(f))

polar_grid(FT=Float64; Nκ=4, Nφ=8, κ=range(0.05, 0.2, length=Nκ)) =
    PolarWaveVectorGrid(arch, FT; κ, φ=range(0, 2π, length=Nφ+1)[1:Nφ])

frequency_grid(FT=Float64; Nf=8, Nφ=12, minimum_frequency=0.05, ratio=1.1) =
    FrequencyDirectionGrid(arch, FT; frequency=[minimum_frequency * ratio^(m - 1) for m in 1:Nf],
                           φ=range(0, 2π, length=Nφ+1)[1:Nφ])

column_grid(FT=Float64) = RectilinearGrid(arch, FT; size=(1, 1), extent=(1, 1), topology=(Periodic, Periodic, Flat))

# The centroid of a periodic distribution `a` on the coordinate `x` with period `L`
function periodic_centroid(x, a, L)
    angle = atan(sum(a .* sin.(2π .* x ./ L)), sum(a .* cos.(2π .* x ./ L)))
    return mod(angle * L / 2π, L)
end
