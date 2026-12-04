@testset "Time stepping" begin
    grid = column_grid()
    spectral_grid = CartesianWaveVectorGrid(arch; kx=[0.5], ky=[0.0])

    # Exponential growth, dN/dt = r N
    function growth_error(timestepper, Δt; rate=0.2, stop_time=1)
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources=LinearWindInput(; rate), timestepper)
        set!(model, N=1)
        for _ in 1:round(Int, stop_time / Δt)
            time_step!(model, Δt)
        end
        @test model.clock.time ≈ stop_time
        return abs(host(model.action)[1] - exp(rate * stop_time))
    end

    @testset "Order of accuracy of $timestepper" for (timestepper, order) in ((:ForwardEuler, 1), (:AB2, 2), (:RK3, 3))
        errors = [growth_error(timestepper, Δt) for Δt in (1 / 10, 1 / 20, 1 / 40)]
        observed_order = log2.(errors[1:end-1] ./ errors[2:end])
        @test all(abs.(observed_order .- order) .< 0.25)
    end

    # Time-dependent growth, dN/dt = cos(t) N, with the exact solution N = exp(sin t).
    # The tendency must be evaluated at the correct stage times to achieve the formal order of accuracy.
    function time_dependent_growth_error(timestepper, Δt; stop_time=2)
        source = LinearWindInput(rate = t -> cos(t))
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources=source, timestepper)
        set!(model, N=1)
        for _ in 1:round(Int, stop_time / Δt)
            time_step!(model, Δt)
        end
        @test model.clock.time ≈ stop_time
        @test model.clock.stage == 1
        return abs(host(model.action)[1] - exp(sin(stop_time)))
    end

    @testset "Order of accuracy of $timestepper with time-dependent sources" for (timestepper, order) in ((:ForwardEuler, 1), (:AB2, 2), (:RK3, 3))
        errors = [time_dependent_growth_error(timestepper, Δt) for Δt in (1 / 10, 1 / 20, 1 / 40, 1 / 80)]
        observed_order = log2.(errors[1:end-1] ./ errors[2:end])
        @info "Observed order of $timestepper with a time-dependent source: $observed_order"
        @test all(abs.(observed_order[2:end] .- order) .< 0.2)
    end

    arch isa CPU && @testset "Stage times of RK3" begin
        stage_times = Float64[]
        source = LinearWindInput(rate = t -> (push!(stage_times, t); 0))
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources=source, timestepper=:RK3)
        empty!(stage_times)
        time_step!(model, 0.5)
        @test unique(stage_times) == [0, 0.5, 0.25]
        @test model.clock.time == 0.5
        @test model.clock.iteration == 1
        @test model.clock.last_Δt == 0.5
    end

    @testset "Semi-implicit damping" begin
        source = WavenumberDissipation(rate=10)
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources=source, timestepper=:SemiImplicitEuler)
        set!(model, N=1)

        # Implicit damping is stable and positive for any time step
        time_step!(model, 5)
        damping = 10 * spectral_radial_power_average(Oceananigans.Architectures.on_architecture(CPU(), spectral_grid), 1, 1, 1)
        @test host(model.action)[1] ≈ 1 / (1 + 5 * damping)

        # Production is treated explicitly
        growth = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources=LinearWindInput(rate=0.2),
                                   timestepper=:SemiImplicitEuler)
        set!(growth, N=1)
        time_step!(growth, 0.5)
        @test host(growth.action)[1] ≈ 1.1
    end

    @testset "Interface" begin
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing)
        @test model.timestepper isa Ripple.ForwardEulerTimeStepper
        @test_throws ArgumentError time_step!(model, 0)
        @test_throws ArgumentError SpectralWaveModel(grid, spectral_grid; timestepper=:RK4)
        @test iteration(model) == 0

        # Setting the action restarts Adams-Bashforth with an Euler step
        ab2 = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources=LinearWindInput(rate=0.2), timestepper=:AB2)
        set!(ab2, N=1)
        time_step!(ab2, 0.5)
        @test ab2.timestepper.previous_tendencies_ready
        @test host(ab2.action)[1] ≈ 1.1
        time_step!(ab2, 0.5)
        @test host(ab2.action)[1] ≈ 1.1 + 0.5 * (1.5 * 0.2 * 1.1 - 0.5 * 0.2)
        set!(ab2, N=1)
        @test !ab2.timestepper.previous_tendencies_ready
    end
end
