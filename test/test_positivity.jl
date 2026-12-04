@testset "Conservation and positivity" begin
    L = 20kilometers
    grid = RectilinearGrid(arch; size=(16, 16, 2), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-400, 0),
                           topology=(Periodic, Periodic, Bounded))

    spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.02, 0.1, length=8), φ=range(0, 2π, length=13)[1:12])

    # A vortex refracts the waves, so that wave action moves in x, y, κ, and φ
    R = L / 6
    U = 1
    u = CenterField(grid)
    v = CenterField(grid)
    set!(u, (x, y, z) -> -U * (y - L/2) / R * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2))
    set!(v, (x, y, z) -> +U * (x - L/2) / R * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2))

    # A discontinuous initial condition that makes high-order reconstructions overshoot
    box(x, y, kx, ky) = (abs(x - L/2) < L/5) * (abs(y - L/3) < L/8) * (hypot(kx, ky) < 0.06) * (kx > 0)

    function nonnegative_and_conservative(timestepper; sources=nothing, Δt=60, steps=20)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper, sources)
        set!(model, N=box)
        initial_action = total_action(model.action)
        minimum_action = 0.0
        for _ in 1:steps
            time_step!(model, Δt)
            minimum_action = min(minimum_action, minimum(host(model.action)))
        end
        return minimum_action, total_action(model.action) / initial_action
    end

    @testset "Without a limiter, the tendency drives the action negative" begin
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v))
        set!(model, N=box)
        compute_tendencies!(model)
        @test minimum(host(model.action) .+ 60 .* host(model.tendencies)) < 0
    end

    @testset "$timestepper is conservative and positivity-preserving" for timestepper in (:ForwardEuler, :RK3, :SemiImplicitEuler)
        minimum_action, relative_total = nonnegative_and_conservative(timestepper)
        @test minimum_action >= 0
        @test relative_total ≈ 1 rtol=1e-12
    end

    @testset "AB2 is conservative" begin
        _, relative_total = nonnegative_and_conservative(:AB2)
        @test relative_total ≈ 1 rtol=1e-12
    end

    @testset "Sinks are limited by $timestepper" for timestepper in (:ForwardEuler, :RK3)
        # Explicit damping with Δt λ ≫ 1 would make the action negative
        minimum_action, relative_total = nonnegative_and_conservative(timestepper; sources=WavenumberDissipation(rate=1), steps=3)
        @test minimum_action >= 0
        @test relative_total < 1
    end

    @testset "The limiter does not affect smooth, positive solutions" begin
        smooth(x, y, kx, ky) = 1 + exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper=:RK3)
        set!(model, N=smooth)
        Ripple.compute_tendencies!(model)
        unlimited = host(model.tendencies)
        Ripple.compute_tendencies!(model; Δt=60, limiter=model.timestepper.limiter)
        @test host(model.tendencies) == unlimited
        @test all(host(model.timestepper.limiter) .== 1)
    end
end
