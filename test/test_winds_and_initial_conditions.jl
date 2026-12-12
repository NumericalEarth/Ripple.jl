@testset "Winds" begin
    track = LinearStormTrack([0, 10, 30], [(0, 0), (10, 0), (10, 40)])
    @test track(-1) == (0.0, 0.0)
    @test track(5) == (5.0, 0.0)
    @test track(20) == (10.0, 20.0)
    @test track(100) == (10.0, 40.0)
    @test_throws ArgumentError LinearStormTrack([0, 0], [(0, 0), (1, 1)])

    # The Holland profile peaks at the radius of maximum wind
    holland = HollandHurricaneWind(vmax=50, rmax=40e3, radius=500e3)
    @test wind_speed(holland, 40e3, 0) ≈ 50
    @test wind_speed(holland, 30e3, 0) < 50
    @test wind_speed(holland, 60e3, 0) < 50
    @test wind_speed(holland, 0, 0) == 0

    # Counterclockwise winds blow toward +y to the east of the center, and clockwise winds toward -y
    @test wind_angle(holland, 40e3, 0) ≈ π / 2
    clockwise = HollandHurricaneWind(vmax=50, rmax=40e3, radius=500e3, rotation=Clockwise())
    @test wind_angle(clockwise, 40e3, 0) ≈ -π / 2

    # Inflow turns the wind toward the center, and the storm moves along its track
    inflow = HollandHurricaneWind(vmax=50, rmax=40e3, radius=500e3, inflow_angle=π / 6, center=track)
    u, v = wind_velocity(inflow, 10 + 40e3, 20, 20)
    @test u ≈ -25
    @test v ≈ 50 * cos(π / 6)

    idealized = IdealizedHurricaneWind(vmax=30, rmax=10, radius=40, background=(1, 2))
    @test wind_speed(idealized, 0, 0) ≈ hypot(1, 2)
    @test collect(wind_velocity(idealized, 10, 0)) ≈ [1, 32]
    @test collect(wind_velocity(idealized, 5, 0)) ≈ [1, 17]

    vortex = StationaryVortexWind(diameter=4, speed=2)
    @test wind_speed(vortex, 0, 0) == 0
    @test 0 < vortex(0.9, 0, 0) <= 2

    @test_throws ArgumentError HollandHurricaneWind(rmax=-1)
    @test_throws ArgumentError IdealizedHurricaneWind(rmax=2, radius=1)

    float32_holland = Ripple.with_float_type(Float32, inflow)
    @test wind_speed(float32_holland, 1f4, 2f4, 5f0) isa Float32
end

@testset "Initial conditions" begin
    packet = GaussianWavePacket(x0=1, y0=2, kx0=0.5, ky0=0, spatial_width=2, spectral_width=0.1, amplitude=3)
    @test packet(1, 2, 0.5, 0) == 3
    @test packet(3, 2, 0.5, 0) ≈ 3 * exp(-1 / 2)
    @test packet(1, 2, 0.6, 0) ≈ 3 * exp(-1 / 2)
    @test_throws ArgumentError GaussianWavePacket(spatial_width=0)

    # The JONSWAP spectrum peaks at the peak period and mean direction
    g = 9.81
    spectrum = JONSWAPSpectrum(Hs=2, Tp=8, direction=π / 3, spread=0.3)
    κₚ = (2π / 8)^2 / g
    peak = spectrum(0, 0, κₚ * cos(π / 3), κₚ * sin(π / 3))
    @test peak > spectrum(0, 0, 1.2κₚ * cos(π / 3), 1.2κₚ * sin(π / 3))
    @test peak > spectrum(0, 0, 0.9κₚ * cos(π / 3), 0.9κₚ * sin(π / 3))
    @test peak > spectrum(0, 0, κₚ * cos(π / 2), κₚ * sin(π / 2))
    @test spectrum(0, 0, 0, 0) == 0
    @test spectrum(0, 0, κₚ * cos(π / 3 + 0.3), κₚ * sin(π / 3 + 0.3)) ≈ peak * exp(-1 / 2)
    @test_throws ArgumentError JONSWAPSpectrum(Tp=0)
end
