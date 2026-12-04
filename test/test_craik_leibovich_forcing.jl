using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Random
using Oceananigans.Architectures: on_architecture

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

    @testset "Exchange of energy between waves and current in one tendency" begin
        # With Ω = σ + k ⋅ U, transport and refraction conserve ∬∬ Ω N: the change in wave energy
        # ∬∬ σ ∂t N balances the work ∬∬ k ⋅ U ∂t N done on the current, which equals ∫ uᴸ ⋅ ∂t p dV.
        # Discretely, the balance holds to the order of the spectral reconstruction.
        g, L, u₀, δ = 9.81, 10_000.0, 1.0, 10.0
        a(κ) = u₀ * 2κ / (2κ + 1 / δ)
        ∂κa(κ) = u₀ * (2 / δ) / (2κ + 1 / δ)^2
        Uxf(x, y, κ) = a(κ) * sin(2π * x / L) * cos(2π * y / L)
        Uyf(x, y, κ) = a(κ) * cos(2π * x / L) * (0.3 - sin(2π * y / L))
        Nf(x, y, κ, φ) = exp(-(κ - 0.08)^2 / (2 * 0.015^2)) * (1 + cos(φ - 0.4) / 2)^2 *
                         (1 + 0.3 * sin(2π * x / L + 0.3) * cos(2π * y / L))

        function energy_rates(Nκ; Nx=8, Nφ=16, horizontal_advection=Centered(), spectral_advection=WENO())
            grid = RectilinearGrid(arch; size=(Nx, Nx), halo=(3, 3), x=(0, L), y=(0, L), topology=(Periodic, Periodic, Flat))
            κ_faces = range(0.01, 0.25, length=Nκ + 1)
            κ = (κ_faces[1:end-1] .+ κ_faces[2:end]) ./ 2
            spectral_grid = PolarWaveVectorGrid(arch; κ, φ=range(-π, π, length=Nφ + 1)[1:Nφ])
            q_grid = RectilinearGrid(arch; size=(Nx, Nx, 4), halo=(3, 3, 3), x=(0, L), y=(0, L), z=(-400, 0),
                                     topology=(Periodic, Periodic, Bounded))
            model = SpectralWaveModel(grid, spectral_grid; horizontal_advection, spectral_advection,
                                      velocities=PrescribedVelocities(CenterField(q_grid), CenterField(q_grid)))

            # Prescribe the Doppler velocity and its κ-derivative directly
            x = Array(xnodes(grid, Center()))
            y = Array(ynodes(grid, Center()))
            φ = Array(spectral_grid.φ)
            coupling = model.coupling
            indices = [(i, j, m) for i in 1:Nx, j in 1:Nx, m in 1:Nκ]
            for (U, values) in ((coupling.Ux, [Uxf(x[i], y[j], κ[m]) for (i, j, m) in indices]),
                                (coupling.Uy, [Uyf(x[i], y[j], κ[m]) for (i, j, m) in indices]),
                                (coupling.∂κUx, [Uxf(x[i], y[j], κ[m]) * ∂κa(κ[m]) / a(κ[m]) for (i, j, m) in indices]),
                                (coupling.∂κUy, [Uyf(x[i], y[j], κ[m]) * ∂κa(κ[m]) / a(κ[m]) for (i, j, m) in indices]))
                copyto!(Ripple.horizontal_interior(U, grid), on_architecture(arch, values))
            end
            Ripple.finalize_doppler_velocity!(coupling, grid)

            set!(model.action, [Nf(x[i], y[j], κ[m], φ[n]) for i in 1:Nx, j in 1:Nx, m in 1:Nκ, n in 1:Nφ])
            compute_tendencies!(model)
            G = reshape(host(model.tendencies), Nx, Nx, Nκ, Nφ)
            μ = host(spectral_cell_measures(spectral_grid))
            A = (L / Nx)^2

            σ_rate = sum(μ[m, n] * A * G[i, j, m, n] * sqrt(g * κ[m]) for i in 1:Nx, j in 1:Nx, m in 1:Nκ, n in 1:Nφ)
            work = sum(μ[m, n] * A * G[i, j, m, n] * κ[m] * (cos(φ[n]) * Uxf(x[i], y[j], κ[m]) + sin(φ[n]) * Uyf(x[i], y[j], κ[m]))
                       for i in 1:Nx, j in 1:Nx, m in 1:Nκ, n in 1:Nφ)
            return σ_rate, work
        end

        # Physical transport alone changes only the Doppler part of Ω ⋅ N, because σ is uniform in space
        σ_rate, work = energy_rates(48; spectral_advection=nothing)
        @test abs(σ_rate) < 1e-12 * abs(work)

        residuals = map((24, 48, 96)) do Nκ
            σ_rate, work = energy_rates(Nκ)
            abs(σ_rate + work) / abs(work)
        end
        @info "Relative residual of the energy exchange for Nκ = 24, 48, 96" residuals
        @test residuals[2] < residuals[1] / 10 # fourth order or better in Δκ
        @test residuals[3] < residuals[2] / 10
        @test residuals[3] < 0.02
    end

    @testset "Energy conservation by waves coupled to an eddy" begin
        # Swell crosses a barotropic Gaussian eddy, with Doppler refraction and Craik-Leibovich feedback.
        # E = ∫ |uᴸ|²/2 dV + ∬∬ σ N d²k d²x is conserved up to the discretization error of the coupling.
        # The spectrum is smooth and lies inside the wavenumber grid: refraction through the ends of a
        # truncated spectrum, which carry no flux, breaks the energy balance at a rate that does not converge.
        κₚ = (2π / 8)^2 / 9.81
        smooth_spectrum(x, y, kx, ky) = exp(-(hypot(kx, ky) - κₚ)^2 / (2 * (κₚ / 5)^2) + 8 * (cos(atan(ky, kx)) - 1))

        function coupled_eddy(Nx, Δt, Nκ; stop_time=20minutes, feedback=true, Nφ=24,
                              κ=range(0.02, 0.2, length=Nκ), spectrum=smooth_spectrum)
            L, H, Nz = 20kilometers, 50, 8
            z = [-H * (1 - k / Nz)^2 for k in 0:Nz]
            ocean_grid = RectilinearGrid(arch; size=(Nx, Nx, Nz), halo=(3, 3, 3), x=(0, L), y=(0, L), z,
                                         topology=(Periodic, Periodic, Bounded))
            wave_grid = RectilinearGrid(arch; size=(Nx, Nx), halo=(3, 3), x=(0, L), y=(0, L),
                                        topology=(Periodic, Periodic, Flat))
            spectral_grid = PolarWaveVectorGrid(arch; κ, φ=range(-π, π, length=Nφ+1)[1:Nφ])

            forcing = CraikLeibovichForcing(ocean_grid)
            ocean = NonhydrostaticModel(ocean_grid; advection=Centered(), forcing=momentum_forcing(forcing))
            R = L / 8
            ψ = Field{Face, Face, Center}(ocean_grid)
            set!(ψ, (x, y, z) -> R * exp(1/2) * exp(-((x - L/2)^2 + (y - L/2)^2) / 2R^2))
            set!(ocean, u=Field(-∂y(ψ)), v=Field(∂x(ψ)))

            u, v, w = ocean.velocities
            waves = SpectralWaveModel(wave_grid, spectral_grid; velocities=PrescribedVelocities(u, v),
                                      horizontal_advection=Centered(), timestepper=:RK3)
            set!(waves, N=spectrum)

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

        uncoupled = coupled_eddy(32, 30, 24; feedback=false)
        coarse = coupled_eddy(32, 30, 24)
        fine = coupled_eddy(32, 30, 48)
        drift(r) = abs(r.ΔEk + r.ΔEw) / abs(r.ΔEw)
        @info "Relative energy drift of the coupled eddy" uncoupled=drift(uncoupled) coarse=drift(coarse) fine=drift(fine)

        # Without feedback, the current does not respond to the change in wave energy
        @test drift(uncoupled) > 0.99
        # With feedback, the current loses the energy that the waves gain, and the drift
        # converges with the resolution of the spectrum
        @test drift(fine) < drift(coarse) / 3
        @test drift(fine) < 0.03
        @test all(isfinite, host(fine.ocean.velocities.w))

        # A JONSWAP spectrum has an f⁻⁵ tail: the wavenumber grid must extend far beyond the peak,
        # and resolve the peak, for the drift to converge
        jonswap = JONSWAPSpectrum(Hs=2, Tp=8, direction=0, spread=deg2rad(20))
        geometric_κ(Nκ) = [0.02 * 40^((m - 1) / (Nκ - 1)) for m in 1:Nκ] # from 0.02 to 0.8
        coarse = coupled_eddy(32, 30, 48; Nφ=48, κ=geometric_κ(48), spectrum=jonswap)
        fine = coupled_eddy(32, 30, 96; Nφ=48, κ=geometric_κ(96), spectrum=jonswap)
        @info "Relative energy drift of the coupled eddy with JONSWAP swell" coarse=drift(coarse) fine=drift(fine)
        @test drift(fine) < drift(coarse) / 4
        @test drift(fine) < 0.01
    end
end
