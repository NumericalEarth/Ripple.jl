using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Random

@testset "Craik-Leibovich forcing" begin
    # A manufactured pseudomomentum and velocity, and the analytic forcing ∂t p + (∇ × p) × u
    px(x, y, z) = sin(x) * cos(y) * exp(z)
    py(x, y, z) = cos(x) * sin(y) * exp(2z)
    ∂t_px(x, y, z) = cos(x + y) * z
    ∂t_py(x, y, z) = sin(x) * z^2
    u(x, y, z) = cos(x) * sin(2y) * cos(z)
    v(x, y, z) = sin(x - y) * (1 + z)
    w(x, y, z) = sin(π * z) * sin(x) * cos(2y) # vanishes at the top and bottom

    curl(x, y, z) = sin(x) * sin(y) * (exp(z) - exp(2z)) # ∂x py - ∂y px
    ∂z_px(x, y, z) = sin(x) * cos(y) * exp(z)
    ∂z_py(x, y, z) = 2 * cos(x) * sin(y) * exp(2z)

    Fx(x, y, z) = ∂t_px(x, y, z) + w(x, y, z) * ∂z_px(x, y, z) - v(x, y, z) * curl(x, y, z)
    Fy(x, y, z) = ∂t_py(x, y, z) + u(x, y, z) * curl(x, y, z) + w(x, y, z) * ∂z_py(x, y, z)
    Fz(x, y, z) = - u(x, y, z) * ∂z_px(x, y, z) - v(x, y, z) * ∂z_py(x, y, z)

    locations = (u = (Face, Center, Center), v = (Center, Face, Center), w = (Center, Center, Face))

    function manufactured_forcing(N, FT=Float64)
        # A vertically-stretched grid tests the volume weighting
        z = [-(1 - k / N)^1.5 for k in 0:N]
        grid = RectilinearGrid(arch, FT; size=(N, N, N), x=(0, 2π), y=(0, 2π), z,
                               topology=(Periodic, Periodic, Bounded))
        forcing = CraikLeibovichForcing(grid)
        set!(forcing.px, px)
        set!(forcing.py, py)
        set!(forcing.∂t_px, ∂t_px)
        set!(forcing.∂t_py, ∂t_py)

        velocities = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
        set!(velocities.u, u)
        set!(velocities.v, v)
        set!(velocities.w, w)
        fill_halo_regions!((forcing.px, forcing.py, forcing.∂t_px, forcing.∂t_py))
        fill_halo_regions!(velocities)

        forcings = momentum_forcing(forcing)
        clock = Clock(grid)
        operations = map(name -> KernelFunctionOperation{locations[name]...}(forcings[name], grid, clock, velocities),
                         (u=:u, v=:v, w=:w))

        return operations, forcing, velocities, grid
    end

    function forcing_errors(N, FT=Float64)
        operations, = manufactured_forcing(N, FT)
        errors = map((:u, :v, :w), (Fx, Fy, Fz)) do name, F
            computed = compute!(Field(operations[name]))
            exact = Field{locations[name]...}(computed.grid)
            set!(exact, F)
            # Exclude the boundary faces of w, which are not prognostic
            vertical_range = name == :w ? (2:N) : (1:N)
            maximum(abs, host(computed)[:, :, vertical_range] .- host(exact)[:, :, vertical_range])
        end
        return errors
    end

    @testset "Manufactured solution" begin
        coarse = forcing_errors(16)
        fine = forcing_errors(32)
        @info "Craik-Leibovich forcing errors for N = 16 and 32" coarse fine
        for (e₁, e₂) in zip(coarse, fine)
            @test log2(e₁ / e₂) > 1.7 # second order
        end
        @test all(fine .< 5e-2)
    end

    @testset "The vortex force does no work" begin
        # Random pseudomomentum and velocities, with w = 0 at the top and bottom
        operations, forcing, velocities, grid = manufactured_forcing(12)
        Random.seed!(1234)
        set!(forcing.px, rand(size(forcing.px)...))
        set!(forcing.py, rand(size(forcing.py)...))
        set!(forcing.∂t_px, 0)
        set!(forcing.∂t_py, 0)
        set!(velocities.u, rand(size(velocities.u)...))
        set!(velocities.v, rand(size(velocities.v)...))
        random_w = rand(size(velocities.w)...)
        random_w[:, :, [1, end]] .= 0
        set!(velocities.w, random_w)
        fill_halo_regions!((forcing.px, forcing.py, forcing.∂t_px, forcing.∂t_py))
        fill_halo_regions!(velocities)

        work = map((:u, :v, :w)) do name
            host(compute!(Field(Integral(operations[name] * velocities[name]))))[1]
        end
        @info "Work done by each component of the vortex force" work
        @test maximum(abs, work) > 1e-2
        @test abs(sum(work)) < 1e-12 * maximum(abs, work)
    end

    @testset "Float32" begin
        operations, forcing = manufactured_forcing(8, Float32)
        Fu = compute!(Field(operations.u))
        @test eltype(Fu) == Float32
        @test all(isfinite, host(Fu))
    end

    @testset "Energy conservation by waves coupled to an eddy" begin
        # Swell crosses a barotropic Gaussian eddy, with Doppler refraction and Craik-Leibovich feedback.
        # E = ∫ |uᴸ|²/2 dV + ∬∬ σ N d²k d²x is conserved up to the discretization error of the coupling.
        function coupled_eddy(Nx, Δt; stop_time=20minutes, feedback=true)
            L, H, Nz = 20kilometers, 50, 8
            z = [-H * (1 - k / Nz)^2 for k in 0:Nz]
            ocean_grid = RectilinearGrid(arch; size=(Nx, Nx, Nz), halo=(3, 3, 3), x=(0, L), y=(0, L), z,
                                         topology=(Periodic, Periodic, Bounded))
            wave_grid = RectilinearGrid(arch; size=(Nx, Nx), halo=(3, 3), x=(0, L), y=(0, L),
                                        topology=(Periodic, Periodic, Flat))
            spectral_grid = PolarWaveVectorGrid(arch; κ=range(0.03, 0.15, length=12), φ=range(-π, π, length=25)[1:24])

            forcing = CraikLeibovichForcing(ocean_grid)
            ocean = NonhydrostaticModel(ocean_grid; advection=Centered(), forcing=momentum_forcing(forcing))
            R = L / 8
            ψ = Field{Face, Face, Center}(ocean_grid)
            set!(ψ, (x, y, z) -> R * exp(1/2) * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2))
            set!(ocean, u=Field(-∂y(ψ)), v=Field(∂x(ψ)))

            u, v, w = ocean.velocities
            waves = SpectralWaveModel(wave_grid, spectral_grid; velocities=PrescribedVelocities(u, v),
                                      horizontal_advection=Centered(), timestepper=:RK3)
            set!(waves, N=JONSWAPSpectrum(Hs=2, Tp=8, direction=0, spread=deg2rad(20)))

            N⁻ = deepcopy(waves.action)
            KE = Field(Integral((u^2 + v^2 + w^2) / 2))
            energies() = (sum(interior(compute!(KE))), total_deep_water_energy(waves.action))
            Ek₀, Ew₀ = energies()
            for _ in 1:round(Int, stop_time / Δt)
                copyto!(parent(N⁻.data), parent(waves.action.data))
                time_step!(waves, Δt)
                feedback && compute_craik_leibovich_forcing!(forcing, waves.action, N⁻, Δt, waves.coupling)
                time_step!(ocean, Δt)
                update_coupling!(waves)
            end
            Ek, Ew = energies()
            return (; ΔEk = Ek - Ek₀, ΔEw = Ew - Ew₀, ocean)
        end

        uncoupled = coupled_eddy(32, 30; feedback=false)
        coarse = coupled_eddy(32, 30)
        fine = coupled_eddy(64, 15)
        drift(r) = abs(r.ΔEk + r.ΔEw) / abs(r.ΔEw)
        @info "Relative energy drift of the coupled eddy" uncoupled=drift(uncoupled) coarse=drift(coarse) fine=drift(fine)

        # Without feedback, the current does not respond to the change in wave energy
        @test drift(uncoupled) > 0.99
        # With feedback, the current loses the energy that the waves gain
        # The drift does not yet converge to zero with resolution: see "Limitations" in the theory
        @test drift(coarse) < 0.05
        @test drift(fine) < 0.05
        @test all(isfinite, host(fine.ocean.velocities.w))
    end
end
