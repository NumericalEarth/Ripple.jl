@testset "Spectral grids" begin
    @testset "PolarWaveVectorGrid [$FT]" for FT in (Float32, Float64)
        grid = PolarWaveVectorGrid(arch, FT; κ=[0.1, 0.2, 0.4], φ=range(0, 2π, length=9)[1:8])
        cpu_grid = Oceananigans.Architectures.on_architecture(CPU(), grid)
        κᶠ = cpu_grid.κ_faces

        @test eltype(grid) === FT
        @test coordinate_size(grid) == (3, 8)
        @test κᶠ ≈ FT[0.05, 0.15, 0.3, 0.5]
        @test sum(host(spectral_cell_measures(grid))) ≈ π * (κᶠ[end]^2 - κᶠ[1]^2)
        @test host(coordinate_spacings(grid, 2)) ≈ fill(FT(π / 4), 8)

        # First and second moments of an annulus
        first_moments = [spectral_first_moment_measures(cpu_grid, m, n) for m in 1:3, n in 1:8]
        second_moments = [spectral_second_moment_measures(cpu_grid, m, n) for m in 1:3, n in 1:8]
        @test abs(sum(first.(first_moments))) < 10 * eps(FT)
        @test sum(getindex.(second_moments, 1)) ≈ π / 4 * (κᶠ[end]^4 - κᶠ[1]^4)
        @test sum(getindex.(second_moments, 3)) ≈ π / 4 * (κᶠ[end]^4 - κᶠ[1]^4)
        @test abs(sum(getindex.(second_moments, 2))) < 10 * eps(FT)

        kx, ky = k_components(cpu_grid, 2, 3)
        @test kx ≈ 0 atol=10 * eps(FT)
        @test ky ≈ FT(0.2)
        @test radial_wavenumber(cpu_grid, 3, 1) == FT(0.4)

        # Exact annular integrals of κᵖ
        @test spectral_radial_power_measure(cpu_grid, 2, 1, 1) ≈ π / 4 * (κᶠ[3]^3 - κᶠ[2]^3) / 3
        @test spectral_radial_power_average(cpu_grid, 2, 1, 0) ≈ 1
    end

    @testset "CartesianWaveVectorGrid" begin
        grid = CartesianWaveVectorGrid(arch; kx=[-0.1, 0.1], ky=[0.2, 0.4, 0.6])
        cpu_grid = Oceananigans.Architectures.on_architecture(CPU(), grid)
        @test coordinate_size(grid) == (2, 3)
        @test sum(host(spectral_cell_measures(grid))) ≈ 0.4 * 0.6
        @test k_components(cpu_grid, 2, 3) == (0.1, 0.6)
        @test radial_wavenumber(cpu_grid, 2, 3) ≈ hypot(0.1, 0.6)

        # ∫∫ κ d²k over [0, 1]² is (√2 + asinh(1)) / 3
        unit_cell = CartesianWaveVectorGrid(kx=[0.5], ky=[0.5], kx_faces=[0, 1], ky_faces=[0, 1])
        @test spectral_radial_power_measure(unit_cell, 1, 1, 1) ≈ (sqrt(2) + asinh(1)) / 3
        @test spectral_radial_power_measure(unit_cell, 1, 1, 2) ≈ 2 / 3
    end

    @testset "FrequencyDirectionGrid" begin
        g = 9.81
        grid = FrequencyDirectionGrid(arch; frequency=[0.1, 0.2], φ=[0, π])
        cpu_grid = Oceananigans.Architectures.on_architecture(CPU(), grid)
        @test cpu_grid.κ ≈ (2π .* [0.1, 0.2]) .^ 2 ./ g
        @test radial_wavenumber(cpu_grid, 2, 1) ≈ (2π * 0.2)^2 / g

        # The cell average of f over an annulus in wavenumber space
        f₁, f₂ = cpu_grid.frequency_faces[1:2]
        @test spectral_frequency_power_average(cpu_grid, 1, 1, 1) ≈ 4 / 5 * (f₂^5 - f₁^5) / (f₂^4 - f₁^4)

        moon_grid = FrequencyDirectionGrid(frequency=[0.1], φ=[0, π], gravitational_acceleration=1.62)
        @test moon_grid.κ[1] ≈ (2π * 0.1)^2 / 1.62
    end

    @testset "Validation and show" begin
        @test_throws ArgumentError PolarWaveVectorGrid(κ=[0.2, 0.1], φ=[0, π])
        @test_throws ArgumentError PolarWaveVectorGrid(κ=[-0.1, 0.1], φ=[0, π])
        @test_throws ArgumentError CartesianWaveVectorGrid(kx=[0.1], ky=[0.1], kx_faces=[0.2, 0.3])

        grid = PolarWaveVectorGrid(κ=0.1:0.1:0.4, φ=range(0, 2π, length=9)[1:8])
        @test summary(grid) == "4×8 PolarWaveVectorGrid{Float64, Bounded, Periodic} on CPU"
        @test occursin("Periodic φ", sprint(show, grid))
        @test integrate_spectrum(ones(4, 8), grid) ≈ π * (0.45^2 - 0.05^2)
    end
end
