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

    @testset "Open boundaries" begin
        L = 20kilometers
        grid = RectilinearGrid(arch; size=32, halo=3, x=(0, L), topology=(Bounded, Flat, Flat))
        # Two bins that propagate in opposite directions
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.05], φ=[0, π], φ_faces=[-π / 2, π / 2, 3π / 2])
        cx = maximum(abs, Array(SpectralWaveModel(grid, spectral_grid).group_velocity.x))
        Δt = 0.2 * L / 32 / cx
        crossing_steps = round(Int, 1.5 * L / cx / Δt)

        # Uniform swell drains out of a domain with no incoming waves...
        model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)
        set!(model, N=1)
        for _ in 1:crossing_steps
            time_step!(model, Δt)
        end
        @test maximum(host(model.action)) < 1e-3

        # ...and is maintained by incoming waves with the same spectrum
        model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3, boundary_action=1)
        set!(model, N=1)
        for _ in 1:100
            time_step!(model, Δt)
        end
        @test all(host(model.action) .≈ 1)

        # Incoming waves fill an empty domain with the boundary spectrum, which may depend on the wavevector
        model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3, boundary_action=(kx, ky) -> 1 + (kx > 0))
        for _ in 1:3crossing_steps
            time_step!(model, Δt)
        end
        @test host(model.action)[:, 1, 1, 1] ≈ fill(2, 32) rtol=1e-3
        @test host(model.action)[:, 1, 1, 2] ≈ fill(1, 32) rtol=1e-3
        @test_throws ArgumentError SpectralWaveModel(grid, spectral_grid; boundary_action=-1)

        # Along y, too
        grid = RectilinearGrid(arch; size=32, halo=3, y=(0, L), topology=(Flat, Bounded, Flat))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.05], φ=[π / 2, 3π / 2], φ_faces=[0, π, 2π])
        model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3)
        set!(model, N=1)
        for _ in 1:crossing_steps
            time_step!(model, Δt)
        end
        @test maximum(host(model.action)) < 1e-3
    end

    @testset "Fetch-limited growth" begin
        # Waves that relax to N = 1 over the time T while they propagate away from a boundary with no
        # incoming waves reach the steady state N = 1 - exp(-x / (cᵍ T)).
        L = 20kilometers
        grid = RectilinearGrid(arch; size=32, halo=3, x=(0, L), topology=(Bounded, Flat, Flat))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.05], φ=[0.0], φ_faces=[-0.1, 0.1])
        cx = sqrt(g / 0.05) / 2
        T = L / 4 / cx
        sources = RelaxationToSpectrum((x, y, kx, ky) -> 1.0; timescale=T)
        model = SpectralWaveModel(grid, spectral_grid; timestepper=:RK3, sources)

        cx = Array(model.group_velocity.x)[1]
        Δt = 0.2 * L / 32 / cx
        for _ in 1:round(Int, 4 * L / cx / Δt)
            time_step!(model, Δt)
        end

        x = Array(xnodes(grid, Center()))
        exact = @. 1 - exp(-x / (cx * T))
        @test maximum(abs, host(model.action)[:, 1, 1, 1] .- exact) < 0.02
    end

    @testset "Action does not grow at open boundaries with currents" begin
        L = 10kilometers
        grid = RectilinearGrid(arch; size=(16, 16, 4), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-100, 0),
                               topology=(Bounded, Bounded, Bounded))
        spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.05, 0.15, length=8), φ=range(0, 2π, length=17)[1:16])
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> 0.3 * sin(2π * x / L))
        set!(v, 0.1)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper=:RK3)
        set!(model, N=(x, y, kx, ky) -> exp(-(hypot(kx, ky) - 0.1)^2 / (2 * 0.02^2)))
        action = [total_action(model.action)]
        for _ in 1:20
            time_step!(model, 5)
            push!(action, total_action(model.action))
        end
        @test all(diff(action) .<= 0)
    end

    @testset "Group velocity against the dispersion relation" begin
        κ = [0.05, 0.08, 0.12]
        κ_faces = [0.04, 0.065, 0.1, 0.14]
        φ_faces = range(0, 2π, length=9)
        φ = (φ_faces[1:8] .+ φ_faces[2:9]) ./ 2
        spectral_grid = PolarWaveVectorGrid(arch; κ, κ_faces, φ, φ_faces)
        grid = column_grid()

        # The deep-water group velocity √(g / κ) / 2 k̂ averaged over each spectral cell, with area element κ dκ dφ
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing)
        area = [(κ_faces[m+1]^2 - κ_faces[m]^2) / 2 * (φ_faces[n+1] - φ_faces[n]) for m in 1:3, n in 1:8]
        radial = [sqrt(g) / 2 * (κ_faces[m+1]^(3/2) - κ_faces[m]^(3/2)) / (3/2) for m in 1:3]
        cx = [radial[m] * (sin(φ_faces[n+1]) - sin(φ_faces[n])) / area[m, n] for m in 1:3, n in 1:8]
        cy = [radial[m] * (cos(φ_faces[n]) - cos(φ_faces[n+1])) / area[m, n] for m in 1:3, n in 1:8]
        @test Array(model.group_velocity.x) ≈ cx rtol=1e-10
        @test Array(model.group_velocity.y) ≈ cy rtol=1e-10

        # In finite depth d, cᵍ = (1 + 2κd / sinh(2κd)) √(g tanh(κd) / κ) / 2 at the cell center
        d = 7
        model = SpectralWaveModel(grid, spectral_grid; depth=d, advection=nothing)
        cᵍ = @. (1 + 2κ * d / sinh(2κ * d)) * sqrt(g * tanh(κ * d) / κ) / 2
        @test Array(model.group_velocity.x) ≈ [cᵍ[m] * cos(φ[n]) for m in 1:3, n in 1:8] rtol=1e-10
        @test Array(model.group_velocity.y) ≈ [cᵍ[m] * sin(φ[n]) for m in 1:3, n in 1:8] rtol=1e-10
    end

    @testset "Transport by a variable current" begin
        # For uniform N, ∂t N = -∂x Ux when the current U = u₀ sin(2π x / L) is uniform in depth
        L = 20kilometers
        grid = RectilinearGrid(arch; size=(64, 4, 2), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-10, 0),
                               topology=(Periodic, Periodic, Bounded))
        spectral_grid = polar_grid(Nκ=1, Nφ=4, κ=[0.1])
        u₀ = 0.5
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> u₀ * sin(2π * x / L))
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), spectral_advection=nothing)
        set!(model, N=1)
        compute_tendencies!(model)

        x = Array(xnodes(grid, Center()))
        @test Array(Ripple.horizontal_interior(model.coupling.Ux, grid))[:, 1, 1] ≈ @. u₀ * sin(2π * x / L)
        expected = @. -u₀ * 2π / L * cos(2π * x / L)
        G = host(model.tendencies)
        for n in 1:4
            @test maximum(abs, G[:, 1, 1, n] .- expected) < 1e-2 * maximum(abs, expected)
        end
    end

    @testset "Spatial averaging of a Gaussian" begin
        # Each spectral cell is averaged over the corners x ± Ls ŝ ± Ln n̂ of a rectangle aligned with
        # the propagation direction ŝ = (cos φ, sin φ), where n̂ = (-sin φ, cos φ).
        L = 1000kilometers
        Nx = 128
        grid = RectilinearGrid(arch; size=(Nx, Nx), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
        κ = [0.01, 0.02, 0.04]
        Nφ = 8
        spectral_grid = PolarWaveVectorGrid(arch; κ, φ=range(0, 2π, length=Nφ+1)[1:Nφ])
        αs, αn = 1.0, 0.7
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing,
                                  propagation_smoothing=SpatialAveraging(; αs, αn))

        # An anisotropic Gaussian
        σx, σy = L / 12, L / 20
        gaussian(x, y) = exp(-(x - L / 2)^2 / (2σx^2) - (y - L / 2)^2 / (2σy^2))
        set!(model, N=(x, y, kx, ky) -> gaussian(x, y))
        Δt = 3hours
        time_step!(model, Δt)

        m = 2
        cᵍ = @. sqrt(g / κ) / 2
        Ls = αs * abs(cᵍ[m-1] - cᵍ[m+1]) / 2 * Δt
        Ln = αn * cᵍ[m] * 2π / Nφ * Δt
        @test Ls > 2 * L / Nx
        @test Ln > 2 * L / Nx

        x = Array(xnodes(grid, Center()))
        y = Array(ynodes(grid, Center()))
        N = host(model.action)
        for n in (2, 3)
            φ = 2π * (n - 1) / Nφ
            ŝ = (cos(φ), sin(φ))
            n̂ = (-sin(φ), cos(φ))
            smoothed(x, y) = sum(gaussian(x + s₁ * Ls * ŝ[1] + s₂ * Ln * n̂[1], y + s₁ * Ls * ŝ[2] + s₂ * Ln * n̂[2])
                                 for s₁ in (-1, 1), s₂ in (-1, 1)) / 4
            expected = [smoothed(x[i], y[j]) for i in 1:Nx, j in 1:Nx]
            @test maximum(abs, expected .- gaussian.(x, y')) > 0.1
            @test maximum(abs, N[:, :, m, n] .- expected) < 0.01
        end
    end

    @testset "Spatial averaging preserves uniform fields on every topology" begin
        L = 10kilometers
        spectral_grid = polar_grid(Nκ=3, Nφ=8)
        grids = (RectilinearGrid(arch; size=32, halo=3, y=(0, L), topology=(Flat, Periodic, Flat)),
                 RectilinearGrid(arch; size=32, halo=3, x=(0, L), topology=(Periodic, Flat, Flat)),
                 RectilinearGrid(arch; size=32, halo=3, y=(0, L), topology=(Flat, Bounded, Flat)),
                 RectilinearGrid(arch; size=(16, 16), halo=(3, 3), x=(0, L), y=(0, L), topology=(Bounded, Bounded, Flat)),
                 RectilinearGrid(arch; size=(16, 16), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Bounded, Flat)))

        for grid in grids
            # Large time steps make the averaging rectangle span many cells
            model = SpectralWaveModel(grid, spectral_grid; advection=nothing, propagation_smoothing=SpatialAveraging(αs=1, αn=1))
            set!(model, N=1)
            for _ in 1:3
                time_step!(model, 1hour)
            end
            @test all(host(model.action) .≈ 1)
        end

        # Averaging in a Flat direction does nothing, so a profile along y in a bin that propagates along x is unchanged
        grid = first(grids)
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.05, 0.1, 0.2], φ=[0.0], φ_faces=[-0.01, 0.01])
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, propagation_smoothing=SpatialAveraging(αs=1, αn=0))
        set!(model, N=(x, y, kx, ky) -> 1 + exp(-(y - L / 2)^2 / (L / 8)^2))
        initial = host(model.action)
        time_step!(model, 1hour)
        @test host(model.action) ≈ initial
    end

    @testset "Courant number" begin
        L = 10kilometers
        spectral_grid = polar_grid(Nκ=2, Nφ=8)
        column = SpectralWaveModel(column_grid(), spectral_grid; advection=nothing)
        cx = Array(column.group_velocity.x)
        cy = Array(column.group_velocity.y)
        Δt = 10

        # Flat directions do not contribute
        grid = RectilinearGrid(arch; size=32, halo=3, x=(0, L), topology=(Bounded, Flat, Flat))
        @test cfl(SpectralWaveModel(grid, spectral_grid), Δt) ≈ Δt * maximum(abs, cx) / (L / 32)
        @test cfl(SpectralWaveModel(grid, spectral_grid; advection=nothing), Δt) == 0

        # Currents add their Doppler velocity...
        grid = RectilinearGrid(arch; size=(32, 32, 2), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-10, 0),
                               topology=(Periodic, Periodic, Bounded))
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, 2)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v))

        # ...in water as deep as the grid
        finite_depth = SpectralWaveModel(column_grid(), spectral_grid; advection=nothing, depth=10)
        cx = Array(finite_depth.group_velocity.x)
        cy = Array(finite_depth.group_velocity.y)
        @test cfl(model, Δt) ≈ Δt * maximum(abs.(cx .+ 2) .+ abs.(cy)) / (L / 32) rtol=1e-6

        # ...and refraction
        set!(u, (x, y, z) -> 2 * sin(2π * x / L))
        set!(v, (x, y, z) -> 2 * sin(2π * x / L))
        refracting = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), horizontal_advection=nothing)
        # With ∂x Ux = ∂x Uy = a, κ̇ = -κ a (cos²φ + cosφ sinφ) and φ̇ = a (cosφ sinφ + sin²φ)
        a = 2 * 2π / L
        κ = Array(spectral_grid.κ)
        κ_faces = Array(spectral_grid.κ_faces)
        φ = Array(spectral_grid.φ)
        rate(m, n) = a * (κ[m] / (κ_faces[m+1] - κ_faces[m]) * abs(cos(φ[n])^2 + cos(φ[n]) * sin(φ[n])) +
                          abs(cos(φ[n]) * sin(φ[n]) + sin(φ[n])^2) / (2π / 8))
        @test cfl(refracting, Δt) ≈ Δt * maximum(rate(m, n) for m in 1:2, n in 1:8) rtol=0.02
        without_refraction = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), spectral_advection=nothing)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v))
        @test cfl(model, Δt) > cfl(without_refraction, Δt)
    end
end
