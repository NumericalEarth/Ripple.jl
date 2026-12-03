@testset "Simulations and output" begin
    L = 10kilometers
    grid = RectilinearGrid(arch; size=(16, 16), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
    spectral_grid = polar_grid(Nκ=3, Nφ=8)
    model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)
    set!(model, N=GaussianWavePacket(x0=L / 2, y0=L / 2, kx0=0.1, ky0=0, spatial_width=L / 8, spectral_width=0.05))

    @test occursin("SpectralWaveModel{$(nameof(typeof(arch))), Float64}", summary(model))
    @test occursin("spectral_grid: 3×8 PolarWaveVectorGrid", sprint(show, model))
    @test fields(model).N === model.action
    @test Oceananigans.prognostic_fields(model).N === model.action

    simulation = Simulation(model; Δt=10, stop_iteration=6, verbose=false)
    directory = mktempdir()
    N = model.action
    outputs = (; m₀ = m0(N), Hs = significant_wave_height(N), direction = mean_direction(N), bin = physical_field(N, 2, 1))

    simulation.output_writers[:diagnostics] = JLD2Writer(model, outputs;
                                                         dir = directory,
                                                         filename = "diagnostics",
                                                         schedule = IterationInterval(3),
                                                         overwrite_files = true,
                                                         verbose = false)

    simulation.output_writers[:action] = JLD2Writer(model, (; N);
                                                    dir = directory,
                                                    filename = "action",
                                                    schedule = IterationInterval(6),
                                                    overwrite_files = true,
                                                    verbose = false)

    run!(simulation)
    @test iteration(simulation) == 6
    @test time(simulation) ≈ 60

    # Diagnostics and spectral bins are fields that can be read back as time series
    filepath = joinpath(directory, "diagnostics.jld2")
    m₀_series = FieldTimeSeries(filepath, "m₀")
    bin_series = FieldTimeSeries(filepath, "bin")
    @test m₀_series.times ≈ [0, 30, 60]
    @test Array(interior(m₀_series[3])) ≈ host(m0(N)) rtol=1e-6
    @test Array(interior(bin_series[3]))[:, :, 1] ≈ host(N)[:, :, 2, 1] rtol=1e-6
    @test maximum(Array(interior(FieldTimeSeries(filepath, "Hs")[1]))) > 0

    # The wave action itself is saved as an array with halos
    saved_action = Oceananigans.OutputReaders.JLD2.jldopen(file -> file["timeseries/N/6"], joinpath(directory, "action.jld2"))
    @test size(saved_action) == size(parent(N))
    @test saved_action ≈ Array(parent(N)) rtol=1e-6

    rm(directory; recursive=true)

    @testset "Float32" begin
        grid = RectilinearGrid(arch, Float32; size=(8, 8, 4), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-100, 0))
        spectral_grid = frequency_grid(Float32; Nf=6, Nφ=8)
        polar = polar_grid(Float32)
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> sin(2π * y / L))
        sources = PrecomputedSources(wind_input = PressureCorrelationInput(wind=15),
                                     dissipation = LocalSaturationDissipation(),
                                     nonlinear = DiscreteInteractionApproximation())

        for model in (SpectralWaveModel(grid, spectral_grid; sources, timestepper=:SemiImplicitEuler),
                      SpectralWaveModel(RectilinearGrid(arch, Float32; size=(8, 8, 4), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-100, 0),
                                                        topology=(Periodic, Periodic, Bounded)),
                                        polar; timestepper=:RK3, propagation_smoothing=SpatialAveraging()))
            set!(model, N=1f-3)
            time_step!(model, 10)
            @test eltype(model.action) === Float32
            @test eltype(model.group_velocity.x) === Float32
            @test all(isfinite, host(model.action))
        end

        @test sources.wind_input.growth_parameter isa Float64
        model = SpectralWaveModel(grid, spectral_grid; sources)
        @test model.sources.wind_input.growth_parameter isa Float32
        @test model.sources.dissipation.coefficient isa Float32
        @test model.sources.nonlinear.method.coefficient isa Float32
    end
end
