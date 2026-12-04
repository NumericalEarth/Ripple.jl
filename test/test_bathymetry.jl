@testset "Refraction and shoaling by bathymetry" begin
    g = 9.81
    ω = 2π / 10

    # The wavenumber of waves with frequency ω in water of depth d, from σ² = g κ tanh(κ d)
    function dispersion_wavenumber(d)
        wavenumber = ω^2 / g
        for _ in 1:200
            wavenumber = ω^2 / (g * tanh(wavenumber * d))
        end
        return wavenumber
    end

    group_speed(κ, d) = (1 + 2κ * d / sinh(2κ * d)) / 2 * sqrt(g * tanh(κ * d) / κ)
    intrinsic_frequency(κ, d) = sqrt(g * κ * tanh(κ * d))

    # A beach that slopes from 50 m to 5 m depth between x = 5 km and x = 17 km
    L = 20kilometers
    beach_depth(x) = x < 5kilometers ? 50.0 : max(5.0, 50 - 45 * (x - 5kilometers) / 12kilometers)
    beach_grid(Nx) = RectilinearGrid(arch; size=Nx, halo=3, x=(0, L), topology=(Bounded, Flat, Flat))
    κ = range(0.03, 0.16, length=53)
    κ₀ = dispersion_wavenumber(50.0)
    incoming(φ₀, spread) = (x, y, kx, ky) -> x < 4kilometers ?
        exp(-(hypot(kx, ky) - κ₀)^2 / (2 * 0.004^2) - (atan(ky, kx) - φ₀)^2 / (2 * spread^2)) : 0.0

    # The incoming swell fills the beach in about 3000 s at the shallow-water speed √(g d)
    function steady_state(grid, spectral_grid, φ₀, spread, Δt)
        model = SpectralWaveModel(grid, spectral_grid; depth=beach_depth, timestepper=:RK3)
        set!(model, N=incoming(φ₀, spread))
        for _ in 1:round(Int, 5000 / Δt)
            time_step!(model, Δt)
        end
        return model
    end

    @testset "Shoaling of swell over a slope" begin
        spectral_grid = PolarWaveVectorGrid(arch; κ, φ=[0], φ_faces=[-π/36, π/36])
        grid = beach_grid(128)
        x = Array(xnodes(grid, Center()))
        model = steady_state(grid, spectral_grid, 0, 1, 2)
        N = host(model.action)[:, 1, :, 1]
        measures = Array(spectral_cell_measures(Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)))[:, 1]

        energy = [sum(intrinsic_frequency(κ[m], beach_depth(x[i])) * N[i, m] * measures[m] for m in eachindex(κ))
                  for i in eachindex(x)]
        height_ratio = sqrt.(energy ./ energy[8])

        # Conservation of action flux: Hs ∝ √(c_g₀ / c_g)
        cg₀ = group_speed(κ₀, 50.0)
        expected = [sqrt(cg₀ / group_speed(dispersion_wavenumber(beach_depth(xi)), beach_depth(xi))) for xi in x]
        @test maximum(abs, height_ratio[8:end] .- expected[8:end]) < 0.02
        @test height_ratio[end] ≈ expected[end] rtol=0.005
        @test height_ratio[end] > 1.15

        # The finite-depth significant wave height uses the same dispersion relation
        Hs = host(significant_wave_height(model.action; depth=model.depth))[:, 1, 1]
        @test Hs ./ Hs[8] ≈ height_ratio
        @test Hs[8] ≈ 4 * sqrt(energy[8] / g)

        # The swell keeps its frequency, so its wavenumber follows the dispersion relation
        mean_κ = [sum(κ .* N[i, :]) / sum(N[i, :]) for i in eachindex(x)]
        @test mean_κ[end] ≈ dispersion_wavenumber(5.0) rtol=0.01
    end

    @testset "Snell's law over parallel depth contours" begin
        φ_faces = collect(range(0, π / 3, length=21))
        φ = (φ_faces[1:end-1] .+ φ_faces[2:end]) ./ 2
        spectral_grid = PolarWaveVectorGrid(arch; κ, φ, φ_faces)
        φ₀ = π / 6
        grid = beach_grid(64)
        x = Array(xnodes(grid, Center()))
        model = steady_state(grid, spectral_grid, φ₀, 0.05, 4)
        N = host(model.action)[:, 1, :, :]
        measures = Array(spectral_cell_measures(Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)))

        for i in (16, 32, 48, 64)
            weights = N[i, :, :] .* measures
            mean_φ = sum(weights .* φ') / sum(weights)
            # κ sin φ is conserved along rays
            snell = asin(κ₀ * sin(φ₀) / dispersion_wavenumber(beach_depth(x[i])))
            @test mean_φ ≈ snell atol=0.01
        end
    end

    @testset "Conservation of action over a shoal" begin
        L = 10kilometers
        grid = RectilinearGrid(arch; size=(24, 24), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
        spectral_grid = polar_grid(Nκ=8, Nφ=12, κ=range(0.03, 0.12, length=8))
        shoal(x, y) = 40 - 30 * exp(-((x - L / 2)^2 + (y - L / 2)^2) / (2 * (L / 8)^2))
        model = SpectralWaveModel(grid, spectral_grid; depth=shoal, timestepper=:RK3)
        @test model.bathymetry isa Ripple.BathymetricRefraction

        set!(model, N=(x, y, kx, ky) -> 1 + exp(-(hypot(kx, ky) - 0.06)^2 / (2 * 0.01^2)) * (1 + cos(atan(ky, kx))))
        initial_action = total_action(model.action)
        initial_N = host(model.action)
        for _ in 1:100
            time_step!(model, 5)
        end

        @test total_action(model.action) ≈ initial_action rtol=1e-12
        @test all(isfinite, host(model.action))
        @test maximum(abs, host(model.action) .- initial_N) > 1e-3

        # Without spectral advection there is no refraction
        unrefracted = SpectralWaveModel(grid, spectral_grid; depth=shoal, spectral_advection=nothing)
        @test isnothing(unrefracted.bathymetry)
        @test_throws ArgumentError SpectralWaveModel(grid, frequency_grid(); depth=shoal)
    end

    @testset "Depth from grids" begin
        flat = RectilinearGrid(arch; size=(4, 3), halo=(3, 3), x=(0, 4), y=(0, 3), topology=(Periodic, Periodic, Flat))
        vertical_grid = RectilinearGrid(arch; size=(4, 3, 4), halo=(3, 3, 3), x=(0, 4), y=(0, 3), z=(-2, 0),
                                        topology=(Periodic, Periodic, Bounded))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.5, 1.0], φ=[0, π / 2, π, 3π / 2])

        @test SpectralWaveModel(flat, spectral_grid).depth isa InfiniteDepth
        @test SpectralWaveModel(vertical_grid, spectral_grid).depth ≈ 2

        # The bottom of an ImmersedBoundaryGrid sets the depth for the dispersion relation,
        # refraction, and the Q-transform
        bottom = [-(1 + 0.1i + 0.05j) for i in 1:4, j in 1:3]
        immersed_grid = ImmersedBoundaryGrid(vertical_grid, GridFittedBottom(bottom))
        model = SpectralWaveModel(flat, spectral_grid; depth=immersed_grid)
        depth = Array(interior(model.depth))[:, :, 1]
        @test all(1 .<= depth .<= 2)
        @test model.bathymetry isa Ripple.BathymetricRefraction

        u = CenterField(immersed_grid)
        v = CenterField(immersed_grid)
        coupled = SpectralWaveModel(flat, spectral_grid; velocities=(; u, v))
        @test Array(interior(coupled.depth))[:, :, 1] ≈ depth
        @test Array(coupled.coupling.depth) ≈ depth
    end

    @testset "Infinite depth with velocities" begin
        flat = RectilinearGrid(arch; size=(4, 3), halo=(3, 3), x=(0, 4), y=(0, 3), topology=(Periodic, Periodic, Flat))
        vertical_grid = RectilinearGrid(arch; size=(4, 3, 4), halo=(3, 3, 3), x=(0, 4), y=(0, 3), z=(-2, 0),
                                        topology=(Periodic, Periodic, Bounded))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.5, 1.0], φ=[0, π / 2, π, 3π / 2])
        u = CenterField(vertical_grid)
        v = CenterField(vertical_grid)

        # The dispersion relation and the Q-transform must use the same depth
        @test_throws ArgumentError SpectralWaveModel(flat, spectral_grid; depth=InfiniteDepth(), velocities=(; u, v))
        @test_throws ArgumentError SpectralWaveModel(flat, spectral_grid; depth=InfiniteDepth(),
                                                     velocities=PseudomomentumVelocities(q_grid=vertical_grid))
    end

    @testset "Land" begin
        L = 10kilometers
        Nx = Ny = 24
        vertical_grid = RectilinearGrid(arch; size=(Nx, Ny, 4), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-40, 0),
                                        topology=(Periodic, Periodic, Bounded))
        flat = RectilinearGrid(arch; size=(Nx, Ny), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
        spectral_grid = polar_grid(Nκ=6, Nφ=12, κ=range(0.03, 0.12, length=6))

        # An island of radius 1.5 km, surrounded by a sloping shelf; the bottom rises above the surface on the island
        island(x, y) = -40 + 50 * exp(-((x - L / 2)^2 + (y - L / 2)^2) / (2 * (1.5kilometers)^2))
        immersed_grid = ImmersedBoundaryGrid(vertical_grid, GridFittedBottom(island))
        u = CenterField(immersed_grid)
        v = CenterField(immersed_grid)
        set!(u, 0.2)

        model = SpectralWaveModel(flat, spectral_grid; velocities=(; u, v), timestepper=:RK3)
        depth = Array(interior(model.depth))[:, :, 1]
        land = depth .== 0
        @test any(land)
        @test all(depth[.!land] .> 0)
        @test all(isfinite, Array(Ripple.horizontal_interior(model.coupling.Ux, flat)))

        set!(model, N=(x, y, kx, ky) -> 1 + exp(-(hypot(kx, ky) - 0.06)^2 / (2 * 0.02^2)))
        @test all(host(model.action)[land, :, :] .== 0)

        # Transport and refraction conserve action exactly: no action flows through the coast
        compute_tendencies!(model)
        G = host(model.tendencies)
        measures = Array(spectral_cell_measures(Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)))
        weighted_tendency = [G[i, j, m, n] * measures[m, n] for i in 1:Nx, j in 1:Ny, m in 1:6, n in 1:12]
        @test abs(sum(weighted_tendency)) < 1e-12 * sum(abs, weighted_tendency)
        @test all(G[land, :, :] .== 0)

        # Over time, action changes only where clipping removes undershoots next to the steep coast
        initial_action = total_action(model.action)
        for _ in 1:50
            time_step!(model, 5)
        end

        N = host(model.action)
        @test all(isfinite, N)
        @test all(N[land, :, :] .== 0)
        @test total_action(model.action) ≈ initial_action rtol=1e-4

        # Swell running up a beach that ends in a dry shore
        beach(x) = max(0, 20 * (1 - x / 8kilometers))
        beach_grid = RectilinearGrid(arch; size=40, halo=3, x=(0, 10kilometers), topology=(Bounded, Flat, Flat))
        beach_spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.03, 0.3, length=24), φ=[0], φ_faces=[-π/36, π/36])
        beach_model = SpectralWaveModel(beach_grid, beach_spectral_grid; depth=beach, timestepper=:RK3)
        dry = Array(interior(beach_model.depth))[:, 1, 1] .== 0
        @test any(dry)

        # The swell starts away from the open boundary, so that no action enters the domain
        set!(beach_model, N=(x, y, kx, ky) -> exp(-(x - 3kilometers)^2 / (2 * (500meters)^2) - (hypot(kx, ky) - 0.05)^2 / (2 * 0.01^2)))
        initial_action = total_action(beach_model.action)
        for _ in 1:600
            time_step!(beach_model, 2)
        end

        N = host(beach_model.action)
        @test all(isfinite, N)
        @test all(N[dry, :, :, :] .== 0)
        @test total_action(beach_model.action) ≈ initial_action rtol=1e-3
    end
end
