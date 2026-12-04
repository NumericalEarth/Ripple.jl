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

        Δz = Array(zspacings(ocean_grid, Center())[:])
        column(field) = Array(interior(field, 1, 1, :))
        kinetic_energy() = sum((column(u) .^ 2 .+ column(v) .^ 2) ./ 2 .* Δz)
        work_density() = sum((column(u) .* column(∂t_pu) .+ column(v) .* column(∂t_pv)) .* Δz)
        wave_energy() = total_deep_water_energy(waves.action)

        function step_waves!(Δt)
            copyto!(N⁻.data, waves.action.data)
            time_step!(waves, Δt)
            compute_pseudomomentum_tendency!(∂t_pu, ∂t_pv, waves.action, N⁻, Δt, coupling.depth, coupling.qtransform)
            return nothing
        end

        Δt = 10minutes
        step_waves!(Δt)
        work = Ref(0.0)
        previous_work_density = Ref(0.0)
        energies = Float64[]

        function couple!(sim)
            iteration(sim) == 0 && return nothing
            # ∂ₜp is constant over each ocean step, so the trapezoidal rule integrates the work accurately
            work[] += sim.Δt * (previous_work_density[] + work_density()) / 2
            update_coupling!(waves)
            step_waves!(sim.Δt)
            previous_work_density[] = work_density()
            push!(energies, wave_energy() + kinetic_energy())
            return nothing
        end

        simulation = Simulation(ocean; Δt, stop_time=2days, verbose=false)
        add_callback!(simulation, couple!)
        run!(simulation)

        N★ = WaveActionField(wave_grid, spectral_grid)
        set!(N★, target)
        p★u, _ = pseudomomentum_fields(N★, coupling.depth, coupling.qtransform)
        p★ = column(p★u)
        t = time(simulation)
        analytic = @. α * p★ / (α - im * f) * (exp(-im * f * t) - exp(-α * t))

        @test column(u) ≈ real.(analytic) rtol=1e-2 atol=1e-2 * maximum(abs, p★)
        @test column(v) ≈ imag.(analytic) rtol=1e-2 atol=1e-2 * maximum(abs, p★)
        @test kinetic_energy() ≈ α^2 * sum(p★ .^ 2 .* Δz) / 2 / (α^2 + f^2) rtol=1e-2
        @test abs(kinetic_energy() - work[]) < 1e-3 * kinetic_energy()

        # Over the last half day, the waves are fully grown and the coupled energy is conserved
        # to a small fraction of the kinetic energy (time stepping of Coriolis is slightly dissipative)
        last_half_day = energies[end - round(Int, 12hours / Δt):end]
        @test maximum(last_half_day) - minimum(last_half_day) < 1e-3 * kinetic_energy()
    end
end
