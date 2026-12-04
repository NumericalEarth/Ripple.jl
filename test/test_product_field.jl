@testset "ProductField" begin
    grid = RectilinearGrid(arch; size=(6, 4, 2), halo=(3, 3, 3), x=(0, 6), y=(0, 4), z=(-1, 0),
                           topology=(Periodic, Bounded, Bounded))
    spectral_grid = polar_grid(Nκ=3, Nφ=4)
    N = WaveActionField(grid, spectral_grid)

    @test N isa ProductField
    @test size(N) == (6, 4, 3, 4)
    @test eltype(N) === Float64
    @test size(parent(N)) == (12, 10, 1, 3, 4)
    @test Oceananigans.Architectures.architecture(N) === arch
    @test startswith(summary(N), "6×4×3×4 ProductField{Float64}")

    set!(N, 2)
    @test all(host(N) .== 2)

    values = rand(6, 4, 3, 4)
    set!(N, values)
    @test host(N) == values

    # `interior` is a view
    interior(N) .= 1
    @test all(host(N) .== 1)

    set!(N, (x, y, kx, ky) -> x + 10y + 100kx + 1000ky)
    cpu_spectral_grid = Oceananigans.Architectures.on_architecture(CPU(), spectral_grid)
    kx, ky = k_components(cpu_spectral_grid, 2, 3)
    x = Array(xnodes(grid, Center()))
    y = Array(ynodes(grid, Center()))
    @test host(N)[5, 2, 2, 3] ≈ x[5] + 10y[2] + 100kx + 1000ky

    # Spectral bins are Oceananigans fields that share memory
    bin = physical_field(N, 2, 3)
    @test bin isa Field
    @test host(bin)[:, :, 1] == host(N)[:, :, 2, 3]
    set!(bin, 7)
    @test all(host(N)[:, :, 2, 3] .== 7)
    @test host(N)[1, 1, 1, 1] != 7

    # Halos are periodic in x, and have no gradient across boundaries in y
    set!(N, (x, y, kx, ky) -> x + 10y)
    Oceananigans.BoundaryConditions.fill_halo_regions!(N)
    data = Array(parent(N))
    @test data[1:3, 4:7, 1, 1, 1] == data[7:9, 4:7, 1, 1, 1]
    @test data[10:12, 4:7, 1, 1, 1] == data[4:6, 4:7, 1, 1, 1]
    @test data[:, 3, 1, 1, 1] == data[:, 4, 1, 1, 1]
    @test data[:, 1, 1, 1, 1] == data[:, 6, 1, 1, 1]
    @test data[:, 8, 1, 1, 1] == data[:, 7, 1, 1, 1]

    M = copy(N)
    @test host(M) == host(N)
    set!(M, 0)
    @test any(host(N) .!= 0)
    @test size(similar(N, Float32)) == size(N)
    @test eltype(similar(N, Float32)) === Float32

    @test_throws ArgumentError set!(N, zeros(2, 2, 2, 2))

    # Horizontally one-dimensional grids with a resolved vertical dimension
    spectral_grid = polar_grid(Nκ=2, Nφ=4)
    for (topology, coordinates) in (((Flat, Periodic, Bounded), (; y=(0, 1), z=(-1, 0))),
                                    ((Periodic, Flat, Bounded), (; x=(0, 1), z=(-1, 0))))
        grid = RectilinearGrid(arch; size=(8, 2), halo=(3, 3), topology, coordinates...)
        model = SpectralWaveModel(grid, spectral_grid)
        set!(model, N=(x, y, kx, ky) -> 1 + x + 2y + kx)
        ξ = topology[1] === Flat ? Array(ynodes(grid, Center())) .* 2 : Array(xnodes(grid, Center()))
        kx, _ = Ripple.k_components(Oceananigans.Architectures.on_architecture(CPU(), spectral_grid), 2, 1)
        @test vec(host(model.action)[:, :, 2, 1]) ≈ @. 1 + ξ + kx
    end
end
