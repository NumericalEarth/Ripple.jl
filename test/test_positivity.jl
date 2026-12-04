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

@testset "Open boundaries, land, bathymetry, currents, and sources together" begin
    # A channel that is open to the east, with land along its western end and a bottom that slopes up toward it.
    # A uniform westward current carries waves toward the coast.
    L = 24kilometers
    Ly = 8kilometers
    Nx, Ny = 24, 8
    coast = 3kilometers
    bottom(x, y) = x < coast ? 1.0 : -(10 + 30 * (x - coast) / (L - coast))

    vertical_grid = RectilinearGrid(arch; size=(Nx, Ny, 8), halo=(3, 3, 3), x=(0, L), y=(0, Ly), z=(-40, 0),
                                    topology=(Bounded, Periodic, Bounded))
    immersed_grid = ImmersedBoundaryGrid(vertical_grid, GridFittedBottom(bottom))
    grid = RectilinearGrid(arch; size=(Nx, Ny), halo=(3, 3), x=(0, L), y=(0, Ly), topology=(Bounded, Periodic, Flat))
    spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.03, 0.12, length=8), φ=range(0, 2π, length=13)[1:12])

    U = -0.3
    u = CenterField(immersed_grid)
    v = CenterField(immersed_grid)
    set!(u, U)

    growth_rate, friction_rate = 1e-4, 3e-4
    sources = SourceTermSet(LinearWindInput(rate=growth_rate), BottomFriction(rate=friction_rate))
    boundary_action = 0.7

    build(timestepper) = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), sources, boundary_action, timestepper)

    x = Array(xnodes(grid, Center()))
    land = x .< coast
    measures = Array(spectral_cell_measures(Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)))
    Nκ, Nφ = size(measures)

    @testset "Every process is present" begin
        model = build(:ForwardEuler)
        @test model.bathymetry isa Ripple.BathymetricRefraction
        @test model.coupling isa WaveCurrentCoupling
        @test !isnothing(model.wet_mask)
        @test all(Array(interior(model.depth))[land, :, 1] .== 0)
        @test all(Array(interior(model.depth))[.!land, :, 1] .> 0)
    end

    @testset "The action budget closes with the boundary flux and the sources" begin
        # Over a forward Euler step, the total action changes by the flux through the open eastern boundary,
        # where waves leave with their interior action and enter with `boundary_action`, plus the sources.
        # Fluxes through interior faces, and between water and land, cancel.
        model = build(:ForwardEuler)
        smooth(x, y, kx, ky) = 1 + exp(-(x - 2L / 3)^2 / 2(L / 8)^2) * (1 + kx / hypot(kx, ky))
        set!(model, N=smooth)
        N₀ = host(model.action)
        @test all(N₀[land, :, :, :] .== 0)
        initial_action = total_action(model.action)

        # The velocity through the eastern boundary face averages the cell Nx and its mirrored halo
        cᵍ = Array(parent(model.group_velocity.x))
        Ux = Array(parent(model.coupling.Ux))
        Hx, Hy = 3, 3
        boundary_rate = 0.0
        for j in 1:Ny, m in 1:Nκ, n in 1:Nφ
            uₑ = (cᵍ[Nx + Hx, j + Hy, m, n] + cᵍ[Nx + Hx + 1, j + Hy, m, n]) / 2 +
                 (Ux[Nx + Hx, j + Hy, m] + Ux[Nx + Hx + 1, j + Hy, m]) / 2
            upwind_action = uₑ > 0 ? N₀[Nx, j, m, n] : boundary_action
            boundary_rate -= uₑ * upwind_action * measures[m, n] * (Ly / Ny)
        end

        Δt = 10
        time_step!(model, Δt)
        @test all(host(model.timestepper.limiter) .== 1)
        expected = initial_action + Δt * (boundary_rate + (growth_rate - friction_rate) * initial_action)
        @test total_action(model.action) ≈ expected rtol=1e-10
        @test all(host(model.action)[land, :, :, :] .== 0)
    end

    @testset "$timestepper keeps the action nonnegative" for timestepper in (:ForwardEuler, :RK3, :SemiImplicitEuler)
        # A discontinuous spectrum next to the coast, and a boundary spectrum that is discontinuous in direction
        box(x, y, kx, ky) = (coast < x < L / 2) * (abs(y - Ly / 2) < Ly / 4) * (kx < 0)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), sources, timestepper,
                                  boundary_action = (kx, ky) -> 2 * (kx < 0))
        set!(model, N=box)
        minimum_action = 0.0
        for _ in 1:30
            time_step!(model, 30)
            minimum_action = min(minimum_action, minimum(host(model.action)))
        end
        N = host(model.action)
        @test minimum_action >= 0
        @test all(isfinite, N)
        @test all(N[land, :, :, :] .== 0)
        @test maximum(N[.!land, :, :, :]) > 0
    end

    @testset "The source limiter and the DIA with land and an open boundary [$timestepper]" for timestepper in (:SemiImplicitEuler, :RK3)
        frequency_grid = FrequencyDirectionGrid(arch; frequency=[0.05 * 1.1^(m - 1) for m in 1:20],
                                                φ=range(0, 2π, length=19)[1:18])
        depth(x, y) = x < coast ? 0 : 10 + 30 * (x - coast) / (L - coast)
        swell = JONSWAPSpectrum(Hs=1, Tp=6, direction=π)
        sources = PrecomputedSources(wind_input = PressureCorrelationInput(wind=20, direction=π),
                                     dissipation = MeanSpectrumWhitecapping(),
                                     nonlinear = DiscreteInteractionApproximation())
        # Refraction by bathymetry requires a PolarWaveVectorGrid, so the depth sets only the group velocity
        model = SpectralWaveModel(grid, frequency_grid; depth, sources, timestepper, spectral_advection=nothing,
                                  boundary_action = (kx, ky) -> swell(0, 0, kx, ky))
        set!(model, N=(x, y, kx, ky) -> 0.1 * swell(x, y, kx, ky))
        for _ in 1:20
            time_step!(model, 60)
        end
        N = host(model.action)
        @test all(isfinite, N)
        @test minimum(N) >= 0
        @test all(N[land, :, :, :] .== 0)
        @test maximum(host(significant_wave_height(model.action; depth=model.depth))) > 0.5
    end
end
