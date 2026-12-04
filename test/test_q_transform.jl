@testset "Q-transform" begin
    grid = RectilinearGrid(arch; size=(1, 1, 4), x=(0, 1), y=(0, 1), z=[-1, -0.73, -0.31, -0.08, 0],
                           topology=(Periodic, Periodic, Bounded))
    kernel = QKernel()
    qtransform = QTransform(kernel, grid)
    z = [-1, -0.73, -0.31, -0.08, 0]

    @testset "Q kernel" begin
        # Q integrates to one over the water column for any wavenumber, so its κ-derivative integrates to zero
        for κ in (1e-8, 0.5, 5.0)
            @test sum(q_cell_integral(kernel, κ, z[k], z[k+1], 1.0) for k in 1:4) ≈ 1
            @test abs(sum(q_cell_integral_κ_derivative(kernel, κ, z[k], z[k+1], 1.0) for k in 1:4)) < 1e-12
        end

        # Q = 2κ cosh(2κ(z + d)) / sinh(2κd), which tends to 1/d for long waves and 2κ exp(2κz) for short waves
        κ, d, zᵢ = 0.7, 2.0, -0.3
        @test q_value(kernel, κ, zᵢ, d) ≈ 2κ * cosh(2κ * (zᵢ + d)) / sinh(2κ * d)
        @test q_value(kernel, 1e-10, zᵢ, d) ≈ 1 / d
        @test q_value(kernel, 5.0, zᵢ, 100.0) ≈ 2 * 5 * exp(2 * 5 * zᵢ)

        # Cell integrals are clipped to the water column, and their κ-derivative matches a finite difference
        @test q_cell_integral(kernel, κ, -10, 10, 1.0) ≈ 1
        @test q_cell_integral(kernel, κ, 10, -10, 1.0) ≈ 1
        @test q_cell_integral(kernel, κ, -2, -1, 1.0) ≈ 0 atol=1e-14
        δ = 1e-6
        finite_difference = (q_cell_integral(kernel, κ + δ, -0.5, -0.1, d) - q_cell_integral(kernel, κ - δ, -0.5, -0.1, d)) / 2δ
        @test q_cell_integral_κ_derivative(kernel, κ, -0.5, -0.1, d) ≈ finite_difference rtol=1e-7

        @test_throws ArgumentError QTransform(kernel, column_grid())
    end

    @testset "Doppler velocity" begin
        on_arch(a) = Oceananigans.Architectures.on_architecture(arch, a)
        u = reshape([0.1, -0.4, 0.8, 1.6], 1, 1, 4)
        v = reshape([1.2, 0.7, -0.5, 0.3], 1, 1, 4)
        κ = [0.2, 1.0]
        Ux, Uy, ∂κUx, ∂κUy = (on_arch(zeros(1, 1, 2)) for _ in 1:4)
        compute_doppler_velocity!(Ux, Uy, on_arch(u), on_arch(v), 1.0, on_arch(κ), qtransform)
        compute_doppler_velocity_derivative!(∂κUx, ∂κUy, on_arch(u), on_arch(v), 1.0, on_arch(κ), qtransform)

        @test Array(Ux)[1, 1, 1] ≈ sum(u[k] * q_cell_integral(kernel, 0.2, z[k], z[k+1], 1.0) for k in 1:4)
        @test Array(Uy)[1, 1, 2] ≈ sum(v[k] * q_cell_integral(kernel, 1.0, z[k], z[k+1], 1.0) for k in 1:4)
        @test Array(∂κUx)[1, 1, 1] ≈ sum(u[k] * q_cell_integral_κ_derivative(kernel, 0.2, z[k], z[k+1], 1.0) for k in 1:4)

        # A depth-uniform current is its own Doppler velocity
        fill!(Ux, 0)
        compute_doppler_velocity!(Ux, Uy, on_arch(ones(1, 1, 4)), on_arch(v), 1.0, on_arch(κ), qtransform)
        @test all(Array(Ux) .≈ 1)
    end

    @testset "Pseudomomentum" begin
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.5, 1.0], φ=range(0, 2π, length=9)[1:8])
        N = WaveActionField(grid, spectral_grid)
        set!(N, (x, y, kx, ky) -> 1 + kx)

        px, py = pseudomomentum_fields(N, 1.0, qtransform)
        @test px isa Field

        # The vertical integral of the pseudomomentum is the first moment of the action
        mx, my = first_moment(N)
        Δz = diff(z)
        @test sum(host(px)[1, 1, :] .* Δz) ≈ host(mx)[1]
        @test sum(host(py)[1, 1, :] .* Δz) ≈ host(my)[1] atol=1e-12

        # Cell integrals are cell averages times the cell thickness
        ix = CenterField(grid)
        iy = CenterField(grid)
        compute_pseudomomentum_cell_integrals!(ix, iy, N, 1.0, qtransform)
        @test host(ix)[1, 1, :] ≈ host(px)[1, 1, :] .* Δz

        # The pseudomomentum of a single spectral cell is its first moment times the profile Q
        set!(N, (x, y, kx, ky) -> hypot(kx, ky) ≈ 1 && kx ≈ 1 ? 1 : 0)
        compute_pseudomomentum_cell_averages!(px, py, N, 1.0, qtransform)
        mx, my = first_moment(N)
        expected = [host(mx)[1] * q_cell_integral(kernel, 1.0, z[k], z[k+1], 1.0) / Δz[k] for k in 1:4]
        @test host(px)[1, 1, :] ≈ expected

        # The pseudomomentum tendency is the pseudomomentum of the action difference
        M = copy(N)
        set!(M, 3 .* host(N))
        ∂t_px = CenterField(grid)
        ∂t_py = CenterField(grid)
        compute_pseudomomentum_tendency!(∂t_px, ∂t_py, M, N, 0.5, 1.0, qtransform; coefficient=-1)
        @test host(∂t_px)[1, 1, :] ≈ -2 .* expected ./ 0.5
    end
end
