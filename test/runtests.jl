include("setup.jl")

@testset "Ripple.jl" begin
    include("test_spectral_grids.jl")
    include("test_product_field.jl")
    include("test_diagnostics.jl")
    include("test_winds_and_initial_conditions.jl")
    include("test_q_transform.jl")
    include("test_sources.jl")
    include("test_time_stepping.jl")
    include("test_positivity.jl")
    include("test_transport.jl")
    include("test_bathymetry.jl")
    include("test_spectral_weno.jl")
    include("test_wave_current_coupling.jl")
    include("test_craik_leibovich_forcing.jl")
    include("test_simulation.jl")
    include("test_quality.jl")
end
