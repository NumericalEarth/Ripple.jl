@testset "Wave-current coupling" begin
    g = 9.81
    L = 20kilometers
    H = 400

    periodic_grid(Nx, Ny, Nz) = RectilinearGrid(arch; size=(Nx, Ny, Nz), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-H, 0),
                                                topology=(Periodic, Periodic, Bounded))

    function packet_speed(model, bin; steps=60, Δt=10)
        m, n = bin
        set!(model, N=(x, y, kx, ky) -> exp(-(x - L / 4)^2 / (2 * (L / 16)^2)))
        for _ in 1:steps
            time_step!(model, Δt)
        end
        x = Array(xnodes(model.grid, Center()))
        centroid = periodic_centroid(x, host(model.action)[:, 1, m, n], L)
        return (centroid - L / 4) / (steps * Δt)
    end

    @testset "Doppler shift by a uniform current" begin
        grid = periodic_grid(64, 4, 4)
        spectral_grid = polar_grid(Nκ=2, Nφ=4)
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, 1.5)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper=:RK3)

        @test model.coupling isa WaveCurrentCoupling
        @test all(Ripple.horizontal_interior(model.coupling.Ux, grid) |> Array .≈ 1.5)
        @test maximum(abs, Array(parent(model.coupling.∂κUx))) < 1e-12

        cx = Array(model.group_velocity.x)
        @test packet_speed(model, (1, 1)) ≈ cx[1, 1] + 1.5 rtol=2e-3
        @test packet_speed(model, (2, 3)) ≈ cx[2, 3] + 1.5 rtol=2e-3
    end

    @testset "Doppler shift by a sheared current" begin
        # For the current u = u₀ exp(z / δ) in deep water, U(κ) = ∫ u Q dz = u₀ 2κ / (2κ + 1/δ), and
        # wave packets move at ∂Ω/∂k = cᵍ + U + κ ∂U/∂κ.
        u₀, δ = 1.0, 10.0
        z_faces = -H .* (1 .- (0:64) ./ 64) .^ 3
        grid = RectilinearGrid(arch; size=(64, 4, 64), halo=(3, 3, 3), x=(0, L), y=(0, L), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        spectral_grid = polar_grid(Nκ=2, Nφ=4, κ=[0.05, 0.1])
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> u₀ * exp(z / δ))
        model = SpectralWaveModel(grid, spectral_grid; velocities=PrescribedVelocities(u, v), timestepper=:RK3)

        cx = Array(model.group_velocity.x)
        Ux = Array(Ripple.horizontal_interior(model.coupling.Ux, grid))
        ∂κUx = Array(Ripple.horizontal_interior(model.coupling.∂κUx, grid))

        for (m, κ) in enumerate((0.05, 0.1))
            U = u₀ * 2κ / (2κ + 1 / δ)
            ∂κU = u₀ * (2 / δ) / (2κ + 1 / δ)^2
            @test Ux[1, 1, m] ≈ U rtol=5e-3
            @test ∂κUx[1, 1, m] ≈ ∂κU rtol=5e-3
            @test packet_speed(model, (m, 1)) ≈ cx[m, 1] + U + κ * ∂κU rtol=5e-3
        end
    end

    @testset "Refraction by a sheared current" begin
        # For waves that travel along x on a current U(y), the wave direction turns at the rate dφ/dt = -cos²φ ∂U/∂y.
        Nφ = 96
        grid = periodic_grid(4, 32, 2)
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.1], φ=range(-π, π, length=Nφ+1)[1:Nφ] .+ π / Nφ)
        u₀ = 0.5
        u = XFaceField(grid)
        v = YFaceField(grid)
        set!(u, (x, y, z) -> u₀ * sin(2π * y / L))
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), horizontal_advection=nothing, timestepper=:RK3)

        width = 0.15
        set!(model, N=(x, y, kx, ky) -> 1e-3 + exp(-atan(ky, kx)^2 / (2 * width^2)))
        initial_action = total_action(model.action)

        stop_time = 1200
        Δt = 20
        for _ in 1:round(Int, stop_time / Δt)
            time_step!(model, Δt)
        end

        y = Array(ynodes(grid, Center()))
        shear = @. u₀ * 2π / L * cos(2π * y / L)
        turning = host(mean_direction(model.action))[1, :, 1]
        @test maximum(abs, shear) * stop_time > 0.15
        @test maximum(abs.(turning .+ stop_time .* shear)) < 0.1 * maximum(abs, shear) * stop_time

        # Refraction and advection by a non-divergent current conserve action
        @test total_action(model.action) ≈ initial_action rtol=1e-12
    end

    @testset "Change of wavenumber by a straining current" begin
        # For waves that travel along x on a current U(x), the wavenumber changes at the rate dκ/dt = -κ ∂U/∂x,
        # and action is conserved as it moves between wavenumbers.
        grid = periodic_grid(32, 4, 2)
        Nκ = 24
        spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.05, 0.15, length=Nκ), φ=[0.0], φ_faces=[-0.1, 0.1])
        u₀ = 0.2
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> u₀ * sin(2π * x / L))
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), horizontal_advection=nothing, timestepper=:RK3)

        κ₀, width = 0.1, 0.01
        set!(model, N=(x, y, kx, ky) -> 1e-3 + exp(-(hypot(kx, ky) - κ₀)^2 / (2 * width^2)))
        initial_action = total_action(model.action)

        stop_time = 1000
        for _ in 1:100
            time_step!(model, stop_time / 100)
        end

        x = Array(xnodes(grid, Center()))
        strain = @. u₀ * 2π / L * cos(2π * x / L)
        mx, my = first_moment(model.action)
        mean_wavenumber = host(mx)[:, 1, 1] ./ host(m0(model.action))[:, 1, 1]
        initial_mean_wavenumber = mean_wavenumber[9] # where the strain vanishes
        change = mean_wavenumber ./ initial_mean_wavenumber .- 1
        @test maximum(abs.(change .+ stop_time .* strain)) < 0.1 * maximum(abs, strain) * stop_time
        @test total_action(model.action) ≈ initial_action rtol=1e-12
    end

    @testset "Waves that refract themselves" begin
        grid = RectilinearGrid(arch; size=(4, 3), halo=(3, 3), x=(0, 4), y=(0, 3), topology=(Periodic, Periodic, Flat))
        vertical_grid = RectilinearGrid(arch; size=(4, 3, 8), halo=(3, 3, 3), x=(0, 4), y=(0, 3), z=(-2, 0),
                                        topology=(Periodic, Periodic, Bounded))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.5, 1.0], φ=[0, π / 2, π, 3π / 2])
        model = SpectralWaveModel(grid, spectral_grid; velocities=PseudomomentumVelocities(q_grid=vertical_grid))
        set!(model, N=(x, y, kx, ky) -> 1 + 0.1kx + 0.02ky)

        # The Doppler velocity is the Q-transform of the pseudomomentum
        coupling = model.coupling
        px, py = pseudomomentum_fields(model.action, coupling.depth, coupling.qtransform)
        Ux = similar(Array(Ripple.horizontal_interior(coupling.Ux, grid)))
        Uy = similar(Ux)
        on_arch(a) = Oceananigans.Architectures.on_architecture(arch, a)
        Ux, Uy = on_arch(Ux), on_arch(Uy)
        compute_doppler_velocity!(Ux, Uy, px, py, coupling.depth, spectral_grid.κ, coupling.qtransform)
        @test Array(Ripple.horizontal_interior(coupling.Ux, grid)) ≈ Array(Ux)
        @test Array(Ripple.horizontal_interior(coupling.Uy, grid)) ≈ Array(Uy)

        # ...and it follows the wave action
        set!(model, N=2 .* host(model.action))
        @test Array(Ripple.horizontal_interior(coupling.Ux, grid)) ≈ 2 .* Array(Ux)
        time_step!(model, 0.01)
        @test all(isfinite, host(model.action))

        # Without a vertical grid, one is built from the depth
        automatic = SpectralWaveModel(grid, spectral_grid; velocities=PseudomomentumVelocities(Nz=7), depth=2)
        @test size(automatic.coupling.qtransform.grid) == (4, 3, 7)
        @test Array(automatic.coupling.qtransform.z_faces)[1] ≈ -2
        @test_throws ArgumentError SpectralWaveModel(grid, spectral_grid; velocities=PseudomomentumVelocities())
        @test_throws ArgumentError SpectralWaveModel(grid, frequency_grid(); velocities=PseudomomentumVelocities(Nz=7), depth=2)
    end

    @testset "Prescribed velocities on other grids" begin
        grid = RectilinearGrid(arch; size=(4, 3), halo=(3, 3), x=(0, 4), y=(0, 3), topology=(Periodic, Periodic, Flat))
        vertical_grid = RectilinearGrid(arch; size=(4, 3, 4), halo=(3, 3, 3), x=(0, 4), y=(0, 3), z=(-2, 0),
                                        topology=(Periodic, Periodic, Bounded))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.5, 1.0], φ=[0, π / 2, π, 3π / 2])
        u = CenterField(vertical_grid)
        v = CenterField(vertical_grid)
        set!(u, 1)
        set!(v, 2)

        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v))
        @test model.coupling.qtransform.grid === vertical_grid
        @test model.coupling.depth ≈ 2
        @test all(Array(Ripple.horizontal_interior(model.coupling.Uy, grid)) .≈ 2)

        # The Doppler velocity follows the velocities after `update_coupling!`
        set!(u, 3)
        update_coupling!(model)
        @test all(Array(Ripple.horizontal_interior(model.coupling.Ux, grid)) .≈ 3)

        on_arch(a) = Oceananigans.Architectures.on_architecture(arch, a)
        arrays = SpectralWaveModel(grid, spectral_grid;
                                   velocities=PrescribedVelocities(on_arch(ones(4, 3, 4)), on_arch(zeros(4, 3, 4)); q_grid=vertical_grid))
        @test all(Array(Ripple.horizontal_interior(arrays.coupling.Ux, grid)) .≈ 1)

        # Over variable bathymetry, the Q-transform uses the local depth
        bottom = [-(1 + 0.1i + 0.05j) for i in 1:4, j in 1:3]
        immersed_grid = ImmersedBoundaryGrid(vertical_grid, GridFittedBottom(bottom))
        immersed_u = CenterField(immersed_grid)
        immersed_v = CenterField(immersed_grid)
        immersed = SpectralWaveModel(grid, spectral_grid; velocities=(; u=immersed_u, v=immersed_v))
        @test size(immersed.coupling.depth) == (4, 3)
        @test all(0 .< Array(immersed.coupling.depth) .<= 2)
    end

    @testset "Velocities on staggered grids" begin
        # Face-located velocities that vary along their staggered direction are interpolated to cell centers
        Nx = 8
        grid = RectilinearGrid(arch; size=(Nx, Nx, 2), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-100, 0),
                               topology=(Periodic, Periodic, Bounded))
        spectral_grid = polar_grid(Nκ=2, Nφ=8)
        u = XFaceField(grid)
        v = YFaceField(grid)
        set!(u, (x, y, z) -> 1 + sin(2π * x / L))
        set!(v, (x, y, z) -> 2 + cos(2π * y / L))
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v))

        # The average of the two faces of each cell
        x = Array(xnodes(grid, Center()))
        y = Array(ynodes(grid, Center()))
        Ux = Array(Ripple.horizontal_interior(model.coupling.Ux, grid))
        Uy = Array(Ripple.horizontal_interior(model.coupling.Uy, grid))
        @test Ux[:, 1, 1] ≈ @. 1 + sin(2π * x / L) * cos(π / Nx)
        @test Uy[1, :, 2] ≈ @. 2 + cos(2π * y / L) * cos(π / Nx)
    end

    @testset "Current gradients at boundaries" begin
        # Linear currents have uniform gradients, including next to Bounded boundaries
        α, β = 1e-4, -3e-5
        grid = RectilinearGrid(arch; size=(8, 6, 2), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-100, 0),
                               topology=(Bounded, Bounded, Bounded))
        spectral_grid = polar_grid(Nκ=2, Nφ=8)
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> α * x + β * y)
        set!(v, (x, y, z) -> β * x - α * y)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v))
        coupling = model.coupling
        @test all(Array(coupling.∂xUx) .≈ α)
        @test all(Array(coupling.∂yUx) .≈ β)
        @test all(Array(coupling.∂xUy) .≈ β)
        @test all(Array(coupling.∂yUy) .≈ -α)
    end

    @testset "Refraction by a uniform current gradient" begin
        # Rays obey k̇ = -(∇U)ᵀ k, so that κ̇ = k̂ ⋅ k̇ and φ̇ = (k × k̇) ⋅ ẑ / κ², and the wave action obeys
        #     ∂t N = -(1/κ) ∂κ (κ κ̇ N) - ∂φ (φ̇ N).
        # We prescribe a velocity gradient that varies with κ, as the gradient of the Doppler velocity does.
        grid = RectilinearGrid(arch; size=(1, 1, 2), halo=(1, 1, 1), x=(0, 1), y=(0, 1), z=(-1, 0),
                               topology=(Periodic, Periodic, Bounded))
        Nκ, Nφ = 48, 64
        κ₀ = 0.1
        spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.05, 0.15, length=Nκ), φ=range(0, 2π, length=Nφ+1)[1:Nφ])
        u = CenterField(grid)
        v = CenterField(grid)
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), horizontal_advection=nothing)

        action(κ, φ) = exp(-(κ - κ₀)^2 / (2 * 0.015^2)) * (1 + 0.5 * cos(φ - 1))
        set!(model, N=(x, y, kx, ky) -> action(hypot(kx, ky), atan(ky, kx)))

        ∇U(κ) = [1.0 0.7; -0.4 -0.6] .* (κ / κ₀)^2 # ∇U[a, b] = ∂ₐ U_b
        κ = Array(spectral_grid.κ)
        on_arch(a) = Oceananigans.Architectures.on_architecture(arch, a)
        coupling = model.coupling
        for (gradient, a, b) in ((coupling.∂xUx, 1, 1), (coupling.∂yUx, 2, 1), (coupling.∂xUy, 1, 2), (coupling.∂yUy, 2, 2))
            copyto!(gradient, on_arch(reshape([∇U(κ[m])[a, b] for m in 1:Nκ], 1, 1, Nκ)))
        end

        function ray_velocities(κ, φ)
            k = κ .* [cos(φ), sin(φ)]
            k̇ = -∇U(κ) * k
            κ̇ = (k[1] * k̇[1] + k[2] * k̇[2]) / κ
            φ̇ = (k[1] * k̇[2] - k[2] * k̇[1]) / κ^2
            return κ̇, φ̇
        end

        κ_flux(κ, φ) = κ * ray_velocities(κ, φ)[1] * action(κ, φ)
        φ_flux(κ, φ) = ray_velocities(κ, φ)[2] * action(κ, φ)
        h = 1e-6
        tendency(κ, φ) = -(κ_flux(κ + h, φ) - κ_flux(κ - h, φ)) / (2h * κ) - (φ_flux(κ, φ + h) - φ_flux(κ, φ - h)) / 2h

        compute_tendencies!(model)
        G = host(model.tendencies)[1, 1, :, :]
        φ = Array(spectral_grid.φ)
        expected = [tendency(κ[m], φ[n]) for m in 1:Nκ, n in 1:Nφ]
        # Wavenumbers away from the ends of the grid, through which there is no flux
        interior_κ = 4:Nκ-3
        @test maximum(abs, G[interior_κ, :] .- expected[interior_κ, :]) < 0.005 * maximum(abs, expected)

        # Refraction conserves action
        @test abs(total_action(model.tendencies)) < 1e-10 * maximum(abs, expected)
    end

    @testset "Packets on a sheared current at oblique angles" begin
        # Wave packets move at cᵍ k̂ + U + (k ⋅ ∂κU) k̂ along both x and y
        u₀, v₀, δ = 0.6, -0.8, 10.0
        Nx = 48
        z_faces = -H .* (1 .- (0:16) ./ 16) .^ 3
        grid = RectilinearGrid(arch; size=(Nx, Nx, 16), halo=(3, 3, 3), x=(0, L), y=(0, L), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        spectral_grid = polar_grid(Nκ=2, Nφ=8, κ=[0.05, 0.1])
        u = CenterField(grid)
        v = CenterField(grid)
        set!(u, (x, y, z) -> u₀ * exp(z / δ))
        set!(v, (x, y, z) -> v₀ * exp(z / δ))
        model = SpectralWaveModel(grid, spectral_grid; velocities=(; u, v), timestepper=:RK3)

        x₀ = y₀ = L / 4
        set!(model, N=(x, y, kx, ky) -> exp(-((x - x₀)^2 + (y - y₀)^2) / (2 * (L / 16)^2)))
        steps, Δt = 60, 10
        for _ in 1:steps
            time_step!(model, Δt)
        end

        x = Array(xnodes(grid, Center()))
        y = Array(ynodes(grid, Center()))
        N = host(model.action)
        cx = Array(model.group_velocity.x)
        cy = Array(model.group_velocity.y)
        coupling_field(a) = Array(Ripple.horizontal_interior(a, grid))[1, 1, :]
        Ux, Uy = coupling_field(model.coupling.Ux), coupling_field(model.coupling.Uy)
        ∂κUx, ∂κUy = coupling_field(model.coupling.∂κUx), coupling_field(model.coupling.∂κUy)
        κ = Array(spectral_grid.κ)
        φ = Array(spectral_grid.φ)

        for m in 1:2, n in (2, 3, 6)
            k̂ = (cos(φ[n]), sin(φ[n]))
            radial = κ[m] * (k̂[1] * ∂κUx[m] + k̂[2] * ∂κUy[m])
            @test abs(radial) > 0.02
            speed_x = cx[m, n] + Ux[m] + radial * k̂[1]
            speed_y = cy[m, n] + Uy[m] + radial * k̂[2]
            Nx_profile = dropdims(sum(N[:, :, m, n], dims=2), dims=2)
            Ny_profile = dropdims(sum(N[:, :, m, n], dims=1), dims=1)
            Δx = mod(periodic_centroid(x, Nx_profile, L) - x₀ + L / 2, L) - L / 2
            Δy = mod(periodic_centroid(y, Ny_profile, L) - y₀ + L / 2, L) - L / 2
            @test Δx / (steps * Δt) ≈ speed_x atol=0.01
            @test Δy / (steps * Δt) ≈ speed_y atol=0.01
        end
    end

    @testset "Wavenumber derivative of the pseudomomentum Doppler velocity" begin
        grid = RectilinearGrid(arch; size=(2, 2), halo=(1, 1), x=(0, 2), y=(0, 2), topology=(Periodic, Periodic, Flat))
        vertical_grid = RectilinearGrid(arch; size=(2, 2, 16), halo=(1, 1, 1), x=(0, 2), y=(0, 2), z=(-4, 0),
                                        topology=(Periodic, Periodic, Bounded))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.3, 0.6, 1.2], φ=range(0, 2π, length=9)[1:8])
        model = SpectralWaveModel(grid, spectral_grid; velocities=PseudomomentumVelocities(q_grid=vertical_grid),
                                   advection=nothing)
        set!(model, N=(x, y, kx, ky) -> 1 + kx + 0.3ky)
        coupling = model.coupling

        # ∂κU is the finite difference of U(κ) = Σ overlap(κ, κ′) N(k′) k′ dk′ with respect to κ
        qtransform = coupling.qtransform
        z_faces = Array(qtransform.z_faces)
        κ = Array(spectral_grid.κ)
        d = coupling.depth
        h = 1e-6
        overlap(κ_target, m′) = Ripple.q_overlap(qtransform, z_faces, [κ; κ_target], 4, m′, d)[1]
        ∂κ_overlap = [(overlap(κ[m] + h, m′) - overlap(κ[m] - h, m′)) / 2h for m in 1:3, m′ in 1:3]

        N = host(model.action)[1, 1, :, :]
        kx_measure = Array(coupling.tables.kx_measure)
        ky_measure = Array(coupling.tables.ky_measure)
        ∂κUx = [sum(∂κ_overlap[m, m′] * N[m′, n] * kx_measure[m′, n] for m′ in 1:3, n in 1:8) for m in 1:3]
        ∂κUy = [sum(∂κ_overlap[m, m′] * N[m′, n] * ky_measure[m′, n] for m′ in 1:3, n in 1:8) for m in 1:3]
        @test maximum(abs, ∂κUx) > 0
        @test Array(Ripple.horizontal_interior(coupling.∂κUx, grid))[1, 1, :] ≈ ∂κUx rtol=1e-5
        @test Array(Ripple.horizontal_interior(coupling.∂κUy, grid))[1, 1, :] ≈ ∂κUy rtol=1e-5
    end

    @testset "Horizontally one-dimensional models" begin
        spectral_grid = polar_grid(Nκ=2, Nφ=8)
        for (topology, coordinates) in (((Periodic, Flat, Flat), (; x=(0, L))), ((Flat, Bounded, Flat), (; y=(0, L))))
            grid = RectilinearGrid(arch; size=8, halo=3, topology, coordinates...)
            model = SpectralWaveModel(grid, spectral_grid; depth=50, velocities=PseudomomentumVelocities())
            q_grid = model.coupling.qtransform.grid
            @test size(q_grid)[1:2] == size(grid)[1:2]
            @test Oceananigans.Grids.topology(q_grid)[1:2] == topology[1:2]
            set!(model, N=1)
            time_step!(model, 1)
            @test all(isfinite, host(model.action))
        end
    end

    @testset "Curvilinear grids are not supported" begin
        grid = LatitudeLongitudeGrid(arch; size=(16, 8), longitude=(0, 60), latitude=(-30, 30), topology=(Periodic, Bounded, Flat))
        @test_throws ArgumentError SpectralWaveModel(grid, polar_grid())
    end

    @testset "Two-way coupling: wind-driven inertial oscillation" begin
        # Waves relax towards N★ at rate α and force the Lagrangian-mean current through ∂ₜp,
        # ∂ₜuᴸ + f ẑ × uᴸ = ∂ₜp, so that uᴸ + i vᴸ = α p★ / (α - i f) (e^{-i f t} - e^{-α t})
        # (Vanneste and Young 2026). Coriolis does no work, so the kinetic energy equals the work ∫∫ uᴸ⋅∂ₜp dz dt,
        # and once the waves are fully grown the coupled energy ∫ |uᴸ|²/2 dz + ∫∫ σ N d²k is conserved.
        f = 1e-4
        α = 2f
        wave_grid = RectilinearGrid(arch; size=(1, 1), x=(0, 1), y=(0, 1), topology=(Periodic, Periodic, Flat))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.02 * 1.15^(m - 1) for m in 1:16], φ=range(-π, π, length=9)[1:8])
        target = JONSWAPSpectrum(Hs=2, Tp=8, direction=0)

        Nz = 32
        z = [-100 * (1 - k / Nz)^2 for k in 0:Nz]
        ocean_grid = RectilinearGrid(arch; size=(1, 1, Nz), x=(0, 1), y=(0, 1), z, topology=(Periodic, Periodic, Bounded))
        ∂t_pu = XFaceField(ocean_grid)
        ∂t_pv = YFaceField(ocean_grid)
        ocean = HydrostaticFreeSurfaceModel(ocean_grid; coriolis=FPlane(; f), momentum_advection=nothing,
                                            buoyancy=nothing, tracers=(), forcing=(u=∂t_pu, v=∂t_pv),
                                            timestepper=:SplitRungeKutta3)
        u, v, _ = ocean.velocities
        waves = SpectralWaveModel(wave_grid, spectral_grid; velocities=PrescribedVelocities(u, v),
                                  sources=RelaxationToSpectrum(target; timescale=1/α),
                                  horizontal_advection=nothing, timestepper=:RK3)
        coupling = waves.coupling
        N⁻ = deepcopy(waves.action)

        Δz = zspacings(Oceananigans.Architectures.on_architecture(CPU(), ocean_grid), Center())[:]
        column(field) = Array(interior(field, 1, 1, :))
        kinetic_energy() = sum((column(u) .^ 2 .+ column(v) .^ 2) ./ 2 .* Δz)
        work_density() = sum((column(u) .* column(∂t_pu) .+ column(v) .* column(∂t_pv)) .* Δz)
        wave_energy() = total_deep_water_energy(waves.action)

        # Waves and current are advanced over the same interval: the waves step from N⁻ to N⁺ with the
        # current at the start of the step, then the current steps with ∂ₜp = (p⁺ - p⁻) / Δt.
        # ∂ₜp is constant over the ocean step, so the trapezoidal rule integrates the work accurately.
        Δt = 10minutes
        work = 0.0
        energies = Float64[]
        for _ in 1:round(Int, 2days / Δt)
            copyto!(parent(N⁻.data), parent(waves.action.data))
            time_step!(waves, Δt)
            compute_pseudomomentum_tendency!(∂t_pu, ∂t_pv, waves.action, N⁻, Δt, coupling.depth, coupling.qtransform)
            work_before = work_density()
            time_step!(ocean, Δt)
            work += Δt * (work_before + work_density()) / 2
            update_coupling!(waves)
            push!(energies, wave_energy() + kinetic_energy())
        end
        @test waves.clock.time ≈ ocean.clock.time

        N★ = WaveActionField(wave_grid, spectral_grid)
        set!(N★, target)
        p★u, _ = pseudomomentum_fields(N★, coupling.depth, coupling.qtransform)
        p★ = column(p★u)
        t = ocean.clock.time
        analytic = @. α * p★ / (α - im * f) * (exp(-im * f * t) - exp(-α * t))

        @test column(u) ≈ real.(analytic) atol=1e-3 * maximum(abs, p★)
        @test column(v) ≈ imag.(analytic) atol=1e-3 * maximum(abs, p★)
        @test kinetic_energy() ≈ α^2 * sum(p★ .^ 2 .* Δz) / 2 / (α^2 + f^2) rtol=1e-3
        @test abs(kinetic_energy() - work) < 2e-4 * kinetic_energy()

        # Over the last half day, the waves are fully grown and the coupled energy is conserved
        # to a small fraction of the kinetic energy (time stepping of Coriolis is slightly dissipative)
        last_half_day = energies[end - round(Int, 12hours / Δt):end]
        @test maximum(last_half_day) - minimum(last_half_day) < 2e-4 * kinetic_energy()
    end
end
