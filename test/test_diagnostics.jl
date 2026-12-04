@testset "Diagnostics" begin
    @testset "Moments of an isotropic spectrum" begin
        grid = RectilinearGrid(arch; size=(2, 2, 1), extent=(1, 1, 1))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[1.0], φ=range(0, 2π, length=9)[1:8])
        κ₁, κ₂ = Array(spectral_grid.κ_faces)
        N = WaveActionField(grid, spectral_grid)
        set!(N, 1)

        mx, my = first_moment(N)
        mxx, mxy, myy = second_moment(N)
        @test maximum(abs, host(mx)) < 1e-12
        @test maximum(abs, host(my)) < 1e-12
        @test maximum(abs, host(mxy)) < 1e-12
        @test all(host(mxx) .+ host(myy) .≈ π / 2 * (κ₂^4 - κ₁^4))
        @test all(host(m0(N)) .≈ π * (κ₂^2 - κ₁^2))
        @test all(host(mean_square_wavenumber(N)) .≈ (κ₂^2 + κ₁^2) / 2)
        @test all(host(root_mean_square_wavenumber(N)) .≈ sqrt((κ₂^2 + κ₁^2) / 2))
        @test total_action(N) ≈ π * (κ₂^2 - κ₁^2)

        # ∫∫ √(gκ) d²k and ∫∫ √(g/κ)/2 d²k over the annulus
        g = 9.0
        @test all(host(deep_water_energy_density(N; gravitational_acceleration=g)) .≈ 2π * sqrt(g) * (κ₂^2.5 - κ₁^2.5) / 2.5)
        @test all(host(mean_deep_water_group_speed(N; gravitational_acceleration=g)) .≈
                  π * sqrt(g) * (κ₂^1.5 - κ₁^1.5) / 1.5 / (π * (κ₂^2 - κ₁^2)))
        @test total_deep_water_energy(N; gravitational_acceleration=g) ≈ 2π * sqrt(g) * (κ₂^2.5 - κ₁^2.5) / 2.5

        # Hs = 4 √(∫∫ σ N d²k / g)
        variance = 2π * sqrt(g) * (κ₂^2.5 - κ₁^2.5) / 2.5 / g
        @test all(host(surface_elevation_variance(N; gravitational_acceleration=g)) .≈ variance)
        @test all(host(significant_wave_height(N; gravitational_acceleration=g)) .≈ 4 * sqrt(variance))
    end

    @testset "Peaks and directions" begin
        grid = RectilinearGrid(arch; size=(2, 2, 1), extent=(1, 1, 1))
        spectral_grid = PolarWaveVectorGrid(arch; κ=[1.0, 2.0, 3.0], φ=range(0, 2π, length=9)[1:8])
        N = WaveActionField(grid, spectral_grid)

        # A spectrum that peaks at κ = 2 and φ = π/2. The spectrum is symmetric about the peak
        # on a uniform grid, so the parabolic refinement of the peak wavenumber is exact.
        set!(N, (x, y, kx, ky) -> abs(kx) < 1e-12 && ky ≈ 2 ? 10 : 0)
        @test all(host(peak_direction(N)) .≈ π / 2)
        @test all(host(peak_wavenumber(N)) .≈ 2)
        @test all(host(deep_water_peak_phase_speed(N; gravitational_acceleration=8)) .≈ 2)
        @test all(host(wave_age(N, 4; gravitational_acceleration=8)) .≈ 0.5)
        @test all(host(wave_age(N, fill(4.0, 2, 2); gravitational_acceleration=8)) .≈ 0.5)
        @test all(host(wave_age(N, (x, y, t) -> 4 + t; time=4, gravitational_acceleration=8)) .≈ 0.25)
        @test all(isapprox.(host(mean_direction(N)), π / 2; atol=1e-2))

        ex, ey = mean_direction_vector(N)
        @test all(isapprox.(host(ex), 0; atol=1e-2))
        @test all(isapprox.(host(ey), 1; atol=1e-2))

        cartesian = CartesianWaveVectorGrid(arch; kx=[-1.0, 1.0], ky=[-1.0, 1.0])
        C = WaveActionField(grid, cartesian)
        set!(C, (x, y, kx, ky) -> kx > 0 && ky > 0 ? 3 : 1)
        @test all(host(peak_direction(C)) .≈ π / 4)
        @test all(host(peak_wavenumber(C)) .≈ sqrt(2))
    end

    @testset "Peaks on logarithmic grids" begin
        # The direction-integrated density D(κ) = ∫ N κ dφ = 2π exp(-(κ - κₚ)² / 2s²) peaks at κₚ,
        # which lies between the cells of a grid with 20% spacing
        grid = column_grid()
        κ = [0.02 * 1.2^(m - 1) for m in 1:24]
        spectral_grid = PolarWaveVectorGrid(arch; κ, φ=range(0, 2π, length=9)[1:8])
        N = WaveActionField(grid, spectral_grid)
        κₚ, s = 0.237, 0.06
        set!(N, (x, y, kx, ky) -> exp(-(hypot(kx, ky) - κₚ)^2 / (2s^2)) / hypot(kx, ky))

        Δκ = 0.2κₚ
        @test abs(host(peak_wavenumber(N))[1] - κₚ) < 0.05Δκ
        g = 9.81
        @test host(deep_water_peak_phase_speed(N; gravitational_acceleration=g))[1] ≈ sqrt(g / κₚ) rtol=0.01

        # On frequency grids, the action density in frequency is ∫ N κ (dκ/df) dφ ∝ f³ N in deep water,
        # so it peaks at fₚ for N ∝ exp(-(f - fₚ)² / 2s²) / f³
        frequency = [0.04 * 1.15^(m - 1) for m in 1:24]
        frequency_grid = FrequencyDirectionGrid(arch; frequency, φ=range(0, 2π, length=9)[1:8], gravitational_acceleration=g)
        F = WaveActionField(grid, frequency_grid)
        fₚ, s = 0.113, 0.02
        f(kx, ky) = sqrt(g * hypot(kx, ky)) / 2π
        set!(F, (x, y, kx, ky) -> exp(-(f(kx, ky) - fₚ)^2 / (2s^2)) / f(kx, ky)^3)
        @test abs(host(peak_frequency(F))[1] - fₚ) < 0.05 * 0.15fₚ
        @test host(peak_period(F))[1] ≈ 1 / fₚ rtol=0.01
    end

    @testset "Frequency diagnostics" begin
        grid = column_grid()
        spectral_grid = frequency_grid(Nf=4, Nφ=8)
        cpu_spectral_grid = Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)
        N = WaveActionField(grid, spectral_grid)
        set!(N, 1)

        expected = sum(spectral_frequency_power_measure(cpu_spectral_grid, m, n, 1) for m in 1:4, n in 1:8) /
                   sum(host(spectral_cell_measures(spectral_grid)))
        @test host(mean_frequency(N))[1] ≈ expected
        @test host(mean_period(N))[1] ≈ 1 / expected

        f₃ = cpu_spectral_grid.frequency[3]
        κ₃ = cpu_spectral_grid.κ[3]
        set!(N, (x, y, kx, ky) -> hypot(kx, ky) ≈ κ₃ ? 10 : 1)
        # The parabolic refinement of a single-cell spike stays within the neighboring cells
        f₂, f₄ = cpu_spectral_grid.frequency[2], cpu_spectral_grid.frequency[4]
        @test f₂ < host(peak_frequency(N))[1] < f₄
        @test host(peak_period(N))[1] ≈ 1 / host(peak_frequency(N))[1]
        @test host(peak_wavenumber(N))[1] ≈ κ₃ rtol=0.1

        P = WaveActionField(grid, polar_grid())
        @test_throws ArgumentError mean_frequency(P)
        @test_throws ArgumentError peak_period(P)
    end
end
