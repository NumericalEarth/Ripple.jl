@testset "Transport" begin
    g = 9.81

    @testset "Group velocity" begin
        spectral_grid = Oceananigans.Architectures.on_architecture(CPU(), polar_grid(Nκ=3, Nφ=8))
        κ = spectral_grid.κ[2]
        deep = sqrt(g / κ) / 2

        # Finite-depth group velocity tends to the deep-water and shallow-water limits
        cx, cy = Ripple.finite_depth_group_velocity(spectral_grid, 2, 1, 1e4, g)
        @test cx ≈ deep
        @test abs(cy) < 1e-12
        cx, cy = Ripple.finite_depth_group_velocity(spectral_grid, 2, 3, 1e-3, g)
        @test cy ≈ sqrt(g * 1e-3) rtol=1e-6

        # cᵍ = ∂σ/∂κ for σ² = gκ tanh(κd)
        σ(κ, d) = sqrt(g * κ * tanh(κ * d))
        cx, cy = Ripple.finite_depth_group_velocity(spectral_grid, 2, 1, 7.0, g)
        @test cx ≈ (σ(κ + 1e-6, 7.0) - σ(κ - 1e-6, 7.0)) / 2e-6 rtol=1e-6

        # The cell-averaged deep-water group velocity is close to its value at the cell center
        cx, cy = Ripple.deep_water_group_velocity(spectral_grid, 2, 1, g)
        @test cx ≈ deep rtol=0.1
        @test abs(cy) < 1e-12
    end

    @testset "Periodic direction indices" begin
        # The direction stencils wrap periodic indices without integer division
        @test all(Ripple.nearby_periodic_index(i, N) == mod1(i, N) for N in 1:8 for i in (1 - 3N):4N)
    end

    @testset "Tendency of a sine wave with $(nameof(typeof(advection)))" for (advection, order) in ((WENO(), 5), (Centered(order=4), 4), (UpwindBiased(order=3), 3))
        # ∂t N = -cᵍ ∂x N for each spectral bin
        function tendency_error(Nx)
            grid = RectilinearGrid(arch; size=(Nx, 4), halo=(3, 3), x=(0, 2π), y=(0, 1), topology=(Periodic, Periodic, Flat))
            spectral_grid = polar_grid(Nκ=2, Nφ=4)
            model = SpectralWaveModel(grid, spectral_grid; horizontal_advection=advection)
            set!(model, N=(x, y, kx, ky) -> 2 + sin(x))
            compute_tendencies!(model)
            x = Array(xnodes(grid, Center()))
            cx = Array(model.group_velocity.x)
            G = host(model.tendencies)
            return maximum(maximum(abs, G[:, 1, m, n] .+ cx[m, n] .* cos.(x)) for m in 1:2, n in 1:4) / maximum(abs, cx)
        end

        coarse, fine = tendency_error(16), tendency_error(32)
        @test fine < 1e-2
        @test log2(coarse / fine) > order - 0.5
    end

    @testset "Propagation of a wave packet [$timestepper]" for timestepper in (:RK3, :AB2)
        L = 20kilometers
        grid = RectilinearGrid(arch; size=(64, 8), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
        spectral_grid = polar_grid(Nκ=2, Nφ=4)
        model = SpectralWaveModel(grid, spectral_grid; timestepper)
        set!(model, N=(x, y, kx, ky) -> 1 + exp(-(x - L / 4)^2 / (2 * (L / 16)^2)))

        initial_action = total_action(model.action)
        x = Array(xnodes(grid, Center()))
        initial_centroid = periodic_centroid(x, host(model.action)[:, 1, 1, 1] .- 1, L)
        Δt = 10
        @test 0 < cfl(model, Δt) < 0.5
        for _ in 1:60
            time_step!(model, Δt)
        end

        # Action is conserved, and each spectral bin moves at its group velocity
        @test total_action(model.action) ≈ initial_action rtol=1e-12
        cx = Array(model.group_velocity.x)
        N = host(model.action) .- 1
        for m in 1:2, n in (1, 3)
            centroid = periodic_centroid(x, N[:, 1, m, n], L)
            @test centroid ≈ mod(initial_centroid + cx[m, n] * 600, L) rtol=2e-3
        end

        # Bins that propagate along y do not move in x
        @test periodic_centroid(x, N[:, 1, 1, 2], L) ≈ initial_centroid rtol=1e-10
    end

    @testset "Bounded domains" begin
        L = 20kilometers
        grid = RectilinearGrid(arch; size=32, halo=3, x=(0, L), topology=(Bounded, Flat, Flat))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.05], φ=[0.0], φ_faces=[-0.1, 0.1])
        model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)
        set!(model, N=(x, y, kx, ky) -> exp(-(x - L / 2)^2 / (2 * (L / 16)^2)))
        initial_action = total_action(model.action)
        cx = Array(model.group_velocity.x)[1]

        # Waves leave through the downstream boundary
        Δt = 0.2 * L / 32 / cx
        for _ in 1:round(Int, 1.5 * L / cx / Δt)
            time_step!(model, Δt)
        end
        @test all(isfinite, host(model.action))
        @test total_action(model.action) < 1e-3 * initial_action
    end

    @testset "Variable depth" begin
        L = 2kilometers
        grid = RectilinearGrid(arch; size=(32, 4), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
        spectral_grid = polar_grid(Nκ=2, Nφ=4)
        depth(x, y) = 10 + 5 * sin(2π * x / L)
        model = SpectralWaveModel(grid, spectral_grid; depth, timestepper=:RK3)
        @test size(model.group_velocity.x) == (32 + 6, 4 + 6, 2, 4)

        cpu_spectral_grid = Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)
        x = Array(xnodes(grid, Center()))
        expected, _ = Ripple.finite_depth_group_velocity(cpu_spectral_grid, 1, 1, depth(x[5], 0), g)
        @test Array(interior(model.depth))[5, 1, 1] ≈ depth(x[5], 0)
        @test Array(parent(model.group_velocity.x))[5 + 3, 1 + 3, 1, 1] ≈ expected

        # The flux-form transport conserves action over variable depth
        set!(model, N=(x, y, kx, ky) -> 1 + exp(-(x - L / 2)^2 / (2 * (L / 8)^2)))
        initial_action = total_action(model.action)
        for _ in 1:20
            time_step!(model, 2)
        end
        @test total_action(model.action) ≈ initial_action rtol=1e-12

        uniform = SpectralWaveModel(grid, spectral_grid; depth=10)
        expected, _ = Ripple.finite_depth_group_velocity(cpu_spectral_grid, 1, 1, 10.0, g)
        @test Array(uniform.group_velocity.x)[1, 1] ≈ expected
        @test_throws ArgumentError SpectralWaveModel(grid, spectral_grid; depth=-1)
    end

    @testset "Spatial averaging" begin
        L = 2000kilometers
        grid = RectilinearGrid(arch; size=(32, 32), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
        spectral_grid = frequency_grid(Nf=4, Nφ=8)
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, propagation_smoothing=SpatialAveraging(αs=1, αn=1))

        # A uniform field is unchanged
        set!(model, N=1)
        time_step!(model, 1hour)
        @test all(host(model.action) .≈ 1)

        # Averaging conserves action on periodic domains, and smooths
        set!(model, N=(x, y, kx, ky) -> exp(-((x - L / 2)^2 + (y - L / 2)^2) / (2 * (L / 16)^2)))
        initial_action = total_action(model.action)
        initial_maximum = maximum(host(model.action))
        for _ in 1:5
            time_step!(model, 6hours)
        end
        @test total_action(model.action) ≈ initial_action rtol=1e-12
        @test maximum(host(model.action)) < initial_maximum

        @test_throws ArgumentError SpectralWaveModel(grid, CartesianWaveVectorGrid(arch; kx=[0.1], ky=[0.1]);
                                                     propagation_smoothing=SpatialAveraging())
    end

    @testset "Halo validation" begin
        grid = RectilinearGrid(arch; size=(8, 8), halo=(1, 1), extent=(1, 1), topology=(Periodic, Periodic, Flat))
        @test_throws ArgumentError SpectralWaveModel(grid, polar_grid())
        @test SpectralWaveModel(grid, polar_grid(); advection=nothing) isa SpectralWaveModel
    end
end
