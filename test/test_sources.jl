using Ripple: wind_directional_weight

cpu(grid) = Oceananigans.Architectures.on_architecture(CPU(), grid)

@testset "Source terms" begin
    g = 9.81

    # A model without transport, whose action is set to `N`
    function source_model(sources, spectral_grid, N; grid=column_grid(), kw...)
        model = SpectralWaveModel(grid, spectral_grid; advection=nothing, sources, kw...)
        set!(model, N=N)
        return model
    end

    @testset "The action convention" begin
        # Wave action is N = g Ψ / σ, where Ψ is the wavenumber spectrum of surface elevation variance, so that
        # a JONSWAP spectrum has the significant wave height it was built with...
        spectral_grid = FrequencyDirectionGrid(arch; frequency=[0.04 * 1.05^(m - 1) for m in 1:60],
                                               φ=range(0, 2π, length=73)[1:72])
        N = WaveActionField(column_grid(), spectral_grid)
        for (Hs, Tp, gamma) in ((2, 8, 3.3), (5, 12, 1), (1, 5, 5))
            set!(N, JONSWAPSpectrum(; Hs, Tp, gamma, direction=π / 5, spread=0.3))
            @test host(significant_wave_height(N))[1] ≈ Hs rtol=0.01
            @test host(mean_direction(N))[1] ≈ π / 5 rtol=1e-3
            @test host(peak_period(N))[1] ≈ Tp rtol=0.06
        end

        # ...and the pseudomomentum of a narrow-banded wave field is its Stokes drift, a² σ κ exp(2κz)
        grid = RectilinearGrid(arch; size=(1, 1, 256), x=(0, 1), y=(0, 1), z=(-200, 0), topology=(Periodic, Periodic, Bounded))
        narrow = PolarWaveVectorGrid(arch; κ=[0.1], φ=[0.0], κ_faces=[0.0999, 0.1001], φ_faces=[-0.001, 0.001])
        N = WaveActionField(grid, narrow)
        amplitude, κ = 1.5, 0.1
        σ = sqrt(g * κ)
        variance = amplitude^2 / 2
        set!(N, g * variance / σ / sum(host(spectral_cell_measures(narrow))))
        @test host(significant_wave_height(N))[1] ≈ 4 * sqrt(variance) rtol=1e-6

        px, py = pseudomomentum_fields(N, 200.0, QTransform(grid))
        z = Array(znodes(grid, Center()))
        @test host(px)[1, 1, :] ≈ amplitude^2 .* σ .* κ .* exp.(2κ .* z) rtol=1e-2
        @test maximum(abs, host(py)) < 1e-10
    end

    @testset "Source parameters" begin
        grid = RectilinearGrid(arch; size=(4, 2), x=(0, 4), y=(0, 2), topology=(Periodic, Periodic, Flat))
        spectral_grid = polar_grid(Nκ=2, Nφ=4)

        # Rates may be numbers, or functions of (x, y, t), (x, y), or (t)
        for (rate, expected) in ((0.5, 0.5), ((x, y, t) -> x + 10y + 100t, 2.5 + 15 + 300), ((x, y) -> x + 10y, 2.5 + 15), (t -> 2t, 6))
            model = source_model(LinearWindInput(; rate), spectral_grid, 2; grid, clock=Clock(time=3.0))
            production, damping = source_split(model.sources, model, 3, 2, 1, 1)
            @test production ≈ 2 * expected
            @test damping == 0
            @test source_tendency(model.sources, model, 3, 2, 1, 1) ≈ 2 * expected
            @test implicit_source_rate(model.sources, model, 3, 2, 1, 1) == 0
        end

        # Negative growth rates are damping
        model = source_model(LinearWindInput(rate=-0.5), spectral_grid, 2; grid)
        @test source_split(model.sources, model, 1, 1, 1, 1) == (0, 0.5)

        @test_throws ArgumentError LinearWindInput(rate=(a, b, c, d) -> 1)
    end

    @testset "Directional weights" begin
        spectral_grid = cpu(PolarWaveVectorGrid(arch; κ=[1.0], φ=range(0, 2π, length=9)[1:8]))
        Δφ = π / 4

        # The cell average of cos²(φ) over [-Δφ/2, Δφ/2], and of max(cos(φ), 0) over cells that straddle π/2
        @test wind_directional_weight(spectral_grid, 1, 1, 0.0, 2) ≈ 1 / 2 + sin(Δφ) / 2Δφ
        @test wind_directional_weight(spectral_grid, 1, 3, 0.0, 1) ≈ (1 - sin(3π / 8)) / Δφ
        @test wind_directional_weight(spectral_grid, 1, 5, 0.0, 2) ≈ 0 atol=1e-14
        @test wind_directional_weight(spectral_grid, 1, 1, 0.0, 0) == 1
        @test wind_directional_weight(spectral_grid, 1, 3, π / 2, 3) ≈ wind_directional_weight(spectral_grid, 1, 1, 0.0, 3)

        # The weights of cos² average to 1/2 over all directions
        @test sum(wind_directional_weight(spectral_grid, 1, n, 0.3, 2) for n in 1:8) / 8 ≈ 1 / 4

        cartesian = CartesianWaveVectorGrid(kx=[1.0], ky=[1.0])
        @test wind_directional_weight(cartesian, 1, 1, 0.0, 2) ≈ 1 / 2

        # Single-precision weights stay in single precision
        single = cpu(PolarWaveVectorGrid(arch, Float32; κ=[1.0], φ=range(0, 2π, length=9)[1:8]))
        for p in 0:4
            @test wind_directional_weight(single, 1, 2, 0.1f0, p) isa Float32
        end

        # Directional weights are exact cell averages only for integer powers
        @test_throws ArgumentError ExponentialWindInput(rate=1, spreading_power=1.5)
        @test_throws ArgumentError PowerLawWindInput(rate=1, spreading_power=1.5)
    end

    @testset "Array-valued source parameters" begin
        # Source terms are rebuilt field by field when they move between architectures
        rate = fill(0.5, 1, 1)
        source = Ripple.Adapt.adapt(Array{Float32}, LinearWindInput(; rate))
        @test source isa LinearWindInput
        @test source.rate isa Array{Float32}
        friction = Ripple.Adapt.adapt(Array, BottomFriction(rate=0.4, depth=fill(5.0, 1, 1)))
        @test friction.depth == fill(5.0, 1, 1)

        model = SpectralWaveModel(column_grid(), polar_grid(); advection=nothing,
                                  sources=SourceTermSet(LinearWindInput(; rate=Oceananigans.Architectures.on_architecture(arch, rate)),
                                                        IceDamping(rate=0.1, concentration=Oceananigans.Architectures.on_architecture(arch, fill(0.5, 1, 1)))))
        set!(model, N=1)
        time_step!(model, 1)
        @test all(isfinite, host(model.action))
    end

    @testset "Idealized wind input and dissipation" begin
        spectral_grid = PolarWaveVectorGrid(arch; κ=[0.5, 1.0], φ=range(0, 2π, length=9)[1:8])
        cpu_grid = cpu(spectral_grid)
        action = 0.3

        function split(source, m, n; kw...)
            model = source_model(source, spectral_grid, action; kw...)
            return source_split(model.sources, model, 1, 1, m, n)
        end

        weight = wind_directional_weight(cpu_grid, 2, 2, π / 4, 2)
        @test weight ≈ wind_directional_weight(cpu_grid, 2, 1, 0.0, 2)
        @test collect(split(ExponentialWindInput(rate=0.2, direction=π / 4, spreading_power=2), 2, 2)) ≈ [0.2 * weight * action, 0]

        production, damping = split(PowerLawWindInput(rate=0.2, speed=8, reference_speed=2, speed_power=1.5, direction=π / 4), 2, 2)
        @test production ≈ 0.2 * 4^1.5 * weight * action

        # Waves grow where the wind is faster than the waves
        c = sqrt(g / 1.0)
        production, _ = split(WaveAgeWindInput(rate=0.2, speed=2c, direction=0, inverse_wave_age_threshold=0.5, power=2), 2, 1)
        @test production ≈ 0.2 * (2 - 0.5)^2 * action
        @test split(WaveAgeWindInput(rate=0.2, speed=0.4c, inverse_wave_age_threshold=0.5), 2, 1) == (0, 0)
        @test split(WaveAgeWindInput(rate=0.2, speed=2c), 2, 5) == (0, 0)

        m₀ = action * sum(host(spectral_cell_measures(spectral_grid)))
        κ_factor = spectral_radial_power_average(cpu_grid, 2, 1, 1) / 0.5
        _, damping = split(WhitecappingDissipation(rate=0.4, saturation_threshold=m₀ / 3, saturation_power=2, reference_wavenumber=0.5), 2, 1)
        @test damping ≈ 0.4 * (3 - 1)^2 * κ_factor
        @test split(WhitecappingDissipation(rate=0.4, saturation_threshold=2m₀), 2, 1) == (0, 0)

        weights = host(spectral_cell_measures(spectral_grid))
        variance = action * sum(sqrt(g * cpu_grid.κ[m]) * weights[m, n] for m in 1:2, n in 1:8) / g
        Hs = 4 * sqrt(variance)
        _, damping = split(DepthLimitedBreaking(rate=0.4, depth=Hs / 2, breaking_ratio=0.5, power=1), 1, 1)
        @test damping ≈ 0.4 * (4 - 1)
        @test split(DepthLimitedBreaking(rate=0.4, depth=10Hs), 1, 1) == (0, 0)

        _, damping = split(WavenumberDissipation(rate=0.4, reference_wavenumber=0.5, power=2), 2, 1)
        @test damping ≈ 0.4 * spectral_radial_power_average(cpu_grid, 2, 1, 2) / 0.5^2

        _, damping = split(BottomFriction(rate=0.4, depth=5, reference_depth=10, depth_power=2), 1, 1)
        @test damping ≈ 0.4 * 2^2
        @test split(BottomFriction(rate=0.4), 1, 1) == (0, 0.4)

        _, damping = split(IceDamping(rate=0.4, concentration=(x, y) -> 0.25), 1, 1)
        @test damping ≈ 0.1
        @test split(IceDamping(rate=0.4, concentration=3), 1, 1) == (0, 0.4)

        _, damping = split(SwellDissipation(rate=0.4, direction=π / 4), 2, 2)
        @test damping ≈ 0.4 * (1 - weight)

        production, damping = split(RelaxationToSpectrum((x, y, kx, ky) -> 2 + kx; timescale=4), 2, 1)
        @test production ≈ (2 + 1) / 4
        @test damping ≈ 1 / 4

        frequency_spectral_grid = frequency_grid(Nf=3, Nφ=4)
        model = source_model(FrequencyDissipation(rate=0.4, reference_frequency=0.1, power=2), frequency_spectral_grid, action)
        @test source_split(model.sources, model, 1, 1, 2, 1)[2] ≈
              0.4 * spectral_frequency_power_average(cpu(frequency_spectral_grid), 2, 1, 2) / 0.1^2

        @test_throws ArgumentError WhitecappingDissipation(saturation_threshold=0)
        @test_throws ArgumentError RelaxationToSpectrum(identity; timescale=-1)
        @test_throws ArgumentError PowerLawWindInput(reference_speed=0)
    end

    @testset "Sets of source terms" begin
        spectral_grid = polar_grid(Nκ=2, Nφ=4)
        growth = LinearWindInput(rate=0.2)
        friction = BottomFriction(rate=0.5)
        whitecapping = WhitecappingDissipation(rate=1, saturation_threshold=1e-3)
        sources = SourceTermSet(growth, friction, whitecapping)
        model = source_model(sources, spectral_grid, 0.3; timestepper=:SemiImplicitEuler)

        @test length(sources) == 3
        @test summary(sources) == "SourceTermSet(LinearWindInput, BottomFriction, WhitecappingDissipation)"

        splits = [source_split(source, model, 1, 1, 2, 1) for source in (growth, friction, whitecapping)]
        production, damping = source_split(model.sources, model, 1, 1, 2, 1)
        @test production ≈ sum(first, splits)
        @test damping ≈ sum(last, splits)
        @test damping > 0.5

        # The model tendency is the source tendency, and the semi-implicit step treats damping implicitly
        compute_tendencies!(model)
        @test host(model.tendencies)[1, 1, 2, 1] ≈ production - damping * 0.3
        time_step!(model, 0.1)
        @test host(model.action)[1, 1, 2, 1] ≈ (0.3 + 0.1 * production) / (1 + 0.1 * damping)
    end

    @testset "Wind drag" begin
        @test drag_coefficient(BulkWindDrag(), 10.0) ≈ (0.8 + 0.065 * 10) * 1e-3
        @test friction_velocity(BulkWindDrag(:linear), 10.0) ≈ 10 * sqrt(1.45e-3)
        @test drag_coefficient(BulkWindDrag(:capped), 10.0) ≈ (8.058 + 0.967 * 10 - 0.016 * 100) * 1e-4
        @test drag_coefficient(BulkWindDrag(:capped), 80.0) == 4e-4
        @test drag_coefficient(BulkWindDrag(:capped), 10f0) isa Float32
        @test_throws ArgumentError BulkWindDrag(:quadratic)
    end

    @testset "PressureCorrelationInput" begin
        spectral_grid = frequency_grid(Nf=12, Nφ=12, minimum_frequency=0.06, ratio=1.15)
        cpu_grid = cpu(spectral_grid)
        wind_input = PressureCorrelationInput(wind=15, direction=π / 6, drag=BulkWindDrag())
        model = source_model(wind_input, spectral_grid, 1e-3)
        s = model.sources

        # The growth rate of Janssen (1991), evaluated independently
        function janssen_rate(κ, φ)
            u★ = 15 * sqrt((0.8 + 0.065 * 15) * 1e-3)
            σ = sqrt(g * κ)
            c = σ / κ
            cosθ = cos(φ - π / 6)
            cosθ > 0 || return 0.0
            x = u★ / c + 0.011
            Z = log(κ * 0.0095 * u★^2 / g) + 0.4 / (x * cosθ)
            Z < 0 || return 0.0
            return 1.225 / 1025 * 1.2 / 0.4^2 * exp(Z) * Z^4 * x^2 * cosθ^2 * σ
        end

        for (m, n) in ((6, 1), (9, 2), (12, 3), (9, 7))
            κ, φ = cpu_grid.κ[m], cpu_grid.φ[n]
            production, damping = source_split(s, model, 1, 1, m, n)
            @test production ≈ janssen_rate(κ, φ) * 1e-3 rtol=1e-10
            @test damping == 0
        end

        # Short waves aligned with the wind grow, and waves that travel against the wind do not
        @test source_split(s, model, 1, 1, 12, 2)[1] > 0
        @test source_split(s, model, 1, 1, 12, 8)[1] == 0

        # The growth rate is within a factor of two of the empirical relation of Plant (1982),
        # γ = 0.04 (u★ / c)² σ for the energy of waves aligned with the wind, for 5 < c / u★ < 20
        u★ = 0.5
        z₀ = 0.0095 * u★^2 / g
        for c in (5u★, 10u★, 20u★)
            κ = g / c^2
            rate = Ripple.pressure_correlation_growth_rate(wind_input, κ, 0.0, u★, z₀, 0.0)
            plant = 0.04 * (u★ / c)^2 * sqrt(g * κ)
            @test 1/2 < rate / plant < 2
        end

        # With the sea-state-dependent roughness of Janssen (1991), u★ and z₀ satisfy the logarithmic profile
        # U₁₀ = (u★ / ϰ) log(10 / z₀), with the Charnock roughness z₀ = 0.0095 u★² / g on a calm sea,
        # which gives a drag coefficient of about 1.5 × 10⁻³ at 15 m s⁻¹ (Wu 1982: 1.8 × 10⁻³)
        roughness_input = PressureCorrelationInput(wind=15, direction=π / 6)
        function roughness_state(N)
            model = source_model(roughness_input, spectral_grid, N)
            state = Ripple.source_state(roughness_input, model.grid, model.spectral_grid, Float64)
            fields = Ripple.wave_fields(model)
            Ripple.compute_source_state!(state, roughness_input, fields)
            τʷ = host(state.wave_stress)[1]
            Ripple.compute_source_state!(state, roughness_input, fields)
            return host(state.friction_velocity)[1], host(state.roughness_length)[1], τʷ
        end

        u★, z₀, _ = roughness_state(1e-9)
        @test z₀ ≈ 0.0095 * u★^2 / g rtol=1e-6
        @test 15 ≈ u★ / 0.4 * log(10 / z₀) rtol=1e-6
        @test 1.3e-3 < (u★ / 15)^2 < 1.7e-3

        # Young seas support a large wave stress τʷ, which roughens the surface: z₀ = 0.0095 u★² / g / √(1 - τʷ / u★²)
        u★, z₀, τʷ = roughness_state(1)
        @test 0.1 < τʷ / u★^2 < 1
        @test z₀ ≈ 0.0095 * u★^2 / g / sqrt(1 - τʷ / u★^2) rtol=1e-4
        @test 15 ≈ u★ / 0.4 * log(10 / z₀) rtol=1e-6

        # Winds provide both speed and direction
        hurricane = HollandHurricaneWind(center=(0.5, -40e3), vmax=40, rmax=40e3, radius=400e3)
        stormy = source_model(PressureCorrelationInput(wind=hurricane), spectral_grid, 1e-3)
        @test wind_angle(hurricane, 0.5, 0.5, 0) ≈ π
        @test source_split(stormy.sources, stormy, 1, 1, 12, 7)[1] > 0
        @test source_split(stormy.sources, stormy, 1, 1, 12, 1)[1] == 0
    end

    @testset "Whitecapping" begin
        spectral_grid = frequency_grid(Nf=8, Nφ=8)
        cpu_grid = cpu(spectral_grid)
        action = 0.05
        weights = host(spectral_cell_measures(spectral_grid))

        # Mean steepness ᾱ = E κ̄², with variance-weighted means
        whitecapping = MeanSpectrumWhitecapping()
        model = source_model(whitecapping, spectral_grid, action)
        Ψ = [sqrt(g * cpu_grid.κ[m]) * action * weights[m, n] / g for m in 1:8, n in 1:8]
        E = sum(Ψ)
        κ̄ = (sum(Ψ[m, n] * sqrt(cpu_grid.κ[m]) for m in 1:8, n in 1:8) / E)^2
        σ̄ = sum(Ψ[m, n] * sqrt(g * cpu_grid.κ[m]) for m in 1:8, n in 1:8) / E
        κ = cpu_grid.κ[5]
        _, damping = source_split(model.sources, model, 1, 1, 5, 3)
        @test damping ≈ 2.1 * (E * κ̄^2)^2 * σ̄ * (0.4 * κ / κ̄ + 0.6 * (κ / κ̄)^2)

        empty = source_model(whitecapping, spectral_grid, 0)
        @test source_split(empty.sources, empty, 1, 1, 5, 3) == (0, 0)
    end

    @testset "DiscreteInteractionApproximation" begin
        quadruplet = SymmetricQuadruplet()
        λ = quadruplet.frequency_offset

        # The quadruplet is resonant: 2k = k₊ + k₋ with σ± = (1 ± λ)σ and κ ∝ σ²
        k⁺ = (1 + λ)^2 .* (cos(quadruplet.direction_offset_plus), sin(quadruplet.direction_offset_plus))
        k⁻ = (1 - λ)^2 .* (cos(quadruplet.direction_offset_minus), -sin(quadruplet.direction_offset_minus))
        @test collect(k⁺ .+ k⁻) ≈ [2, 0] atol=1e-12
        @test rad2deg(quadruplet.direction_offset_plus) ≈ 11.48 atol=0.01
        @test rad2deg(quadruplet.direction_offset_minus) ≈ 33.56 atol=0.01

        spectral_grid = FrequencyDirectionGrid(arch; frequency=[0.05 * 1.1^(m - 1) for m in 1:30], φ=range(0, 2π, length=37)[1:36])
        cpu_grid = cpu(spectral_grid)
        dia = DiscreteInteractionApproximation()
        spectrum = JONSWAPSpectrum(Hs=3, Tp=8, spread=0.5)
        model = source_model(dia, spectral_grid, spectrum)

        transfer = Array(Ripple.computed_source_state(model.sources, model).transfer)[1, 1, :, :]
        weights = host(spectral_cell_measures(spectral_grid))
        κ = cpu_grid.κ
        σ = sqrt.(g .* κ)
        @test maximum(abs, transfer) > 0

        # Quadruplets whose waves all lie within the spectral grid conserve action and energy to round-off...
        interior_action = zeros(1, 1, 30, 36)
        for m in 8:22, n in 1:36
            interior_action[1, 1, m, n] = exp(-((m - 15) / 3)^2) * max(cos(cpu_grid.φ[n]), 0)^2 + 1e-3
        end
        interior = source_model(dia, spectral_grid, interior_action)
        interior_transfer = Array(Ripple.computed_source_state(interior.sources, interior).transfer)[1, 1, :, :] .* weights
        @test abs(sum(interior_transfer)) < 1e-12 * sum(abs, interior_transfer)
        @test abs(sum(σ .* interior_transfer)) < 1e-12 * sum(abs, σ .* interior_transfer)

        # ...and momentum up to the interpolation of the outer waves in direction.
        # Spectra that reach the end of the grid lose action through its high-frequency end.
        action_transfer = transfer .* weights
        @test abs(sum(κ .* cos.(cpu_grid.φ') .* interior_transfer)) < 0.05 * sum(abs, κ .* interior_transfer)
        @test abs(sum(action_transfer)) < 0.05 * sum(abs, action_transfer)

        # ...and move energy from the peak of the spectrum towards lower frequencies
        frequency_transfer = vec(sum(σ .* action_transfer, dims=2))
        peak = argmax(vec(sum(host(model.action)[1, 1, :, :] .* weights .* σ, dims=2)))
        @test sum(frequency_transfer[1:peak-1]) > 0

        # The interactions are cubic in the wave action
        doubled = source_model(dia, spectral_grid, 2 .* host(model.action))
        doubled_transfer = Array(Ripple.computed_source_state(doubled.sources, doubled).transfer)[1, 1, :, :]
        @test doubled_transfer ≈ 8 .* transfer

        still = source_model(dia, spectral_grid, 0)
        @test all(Array(Ripple.computed_source_state(still.sources, still).transfer) .== 0)

        # Gains are production, and losses are damping
        m, n = Tuple(argmax(transfer))
        production, damping = source_split(model.sources, model, 1, 1, m, n)
        @test production ≈ transfer[m, n]
        @test damping == 0
        m, n = Tuple(argmin(transfer))
        production, damping = source_split(model.sources, model, 1, 1, m, n)
        @test production == 0
        @test damping ≈ -transfer[m, n] / host(model.action)[1, 1, m, n]

        # Conservation to round-off holds across frequency ratios and directional resolutions,
        # and momentum is conserved up to the directional interpolation
        for ratio in (1.07, 1.1, 1.15, 1.2), Nφ in (24, 36, 48)
            Nf = ceil(Int, log(16) / log(ratio)) + 1
            grid = FrequencyDirectionGrid(arch; frequency=[0.05 * ratio^(m - 1) for m in 1:Nf],
                                          φ=range(0, 2π, length=Nφ+1)[1:Nφ])
            f = Array(grid.frequency)
            φ = Array(grid.φ)
            N = zeros(1, 1, Nf, Nφ)
            for m in 1:Nf, n in 1:Nφ
                x = log(f[m] / 0.4) / log(1.6)
                N[1, 1, m, n] = abs(x) < 1 ? (1 - x^2)^3 * exp(-2 * sin(φ[n] / 2)^2 / 0.3) : 0.0
            end
            model = source_model(dia, grid, N)
            T = Array(Ripple.computed_source_state(model.sources, model).transfer)[1, 1, :, :] .* host(spectral_cell_measures(grid))
            σ = 2π .* f
            κ = σ .^ 2 ./ g
            @test abs(sum(T)) < 1e-12 * sum(abs, T)
            @test abs(sum(σ .* T)) < 1e-12 * sum(abs, σ .* T)
            @test abs(sum(κ .* cos.(φ') .* T)) < 0.03 * sum(abs, κ .* T)
        end

        # The absolute magnitude of the transfer, from the formula of WAVEWATCH III (w3snl1md) for a spectrum with
        # action only at a central cell c and at a cell p that surrounds the outer wave of frequency (1 + λ) f_c.
        # The term of the transfer at c proportional to N_c² N_p is the loss -2 C g⁻⁴ f¹¹ E_c² E₊ / (1 + λ)⁴,
        # with E₊ = w_p E_p the interpolated variance density, converted to action density at c
        ratio_grid = FrequencyDirectionGrid(arch; frequency=[0.05 * 1.1^(m - 1) for m in 1:30], φ=range(0, 2π, length=37)[1:36])
        f = Array(ratio_grid.frequency)
        f_faces = Array(ratio_grid.frequency_faces)
        measures = host(spectral_cell_measures(ratio_grid))
        Δφ = 2π / 36
        c = (10, 1)
        p = (12, 2)
        variance_per_action(m, n) = 2π * f[m] * measures[m, n] / g / ((f_faces[m+1] - f_faces[m]) * Δφ)
        frequency_weight = 1 - (1.25 * f[10] - f[12]) / (f[13] - f[12])
        direction_weight = 1 - (quadruplet.direction_offset_plus - Δφ) / Δφ
        w = frequency_weight * direction_weight

        function central_transfer(Nc, Np)
            N = zeros(1, 1, 30, 36)
            N[1, 1, c...] = Nc
            N[1, 1, p...] = Np
            model = source_model(dia, ratio_grid, N)
            return Array(Ripple.computed_source_state(model.sources, model).transfer)[1, 1, c...]
        end

        # Only the terms N_c² N_p and N_c N_p² contribute at c; isolate the first
        cubic_coefficient = 2 * central_transfer(1, 1) - central_transfer(1, 2) / 2
        expected = -2 * 2.78e7 / g^4 * f[10]^11 * variance_per_action(c...) * w * variance_per_action(p...) / 1.25^4
        @test cubic_coefficient ≈ expected rtol=1e-10

        # The gravitational acceleration of the quadruplet must match that of the spectral grid
        lunar = DiscreteInteractionApproximation(SymmetricQuadruplet(gravitational_acceleration=1.62))
        @test_throws ArgumentError SpectralWaveModel(column_grid(), ratio_grid; sources=lunar)

        @test_throws ArgumentError SpectralWaveModel(column_grid(), polar_grid(); sources=dia)
        linear = FrequencyDirectionGrid(arch; frequency=0.05:0.01:0.2, φ=range(0, 2π, length=13)[1:12])
        @test_throws ArgumentError SpectralWaveModel(column_grid(), linear; sources=dia)
    end

    @testset "PrecomputedSources" begin
        spectral_grid = frequency_grid(Nf=16, Nφ=12)
        wind_input = PressureCorrelationInput(wind=12)
        dissipation = MeanSpectrumWhitecapping()
        nonlinear = DiscreteInteractionApproximation()
        sources = PrecomputedSources(; wind_input, dissipation, nonlinear)
        model = source_model(sources, spectral_grid, JONSWAPSpectrum(Hs=1, Tp=6); timestepper=:SemiImplicitEuler)

        capped = PrecomputedSources(; wind_input)
        splits = [source_split(source, model, 1, 1, 8, 1) for source in (capped, dissipation, nonlinear)]
        production, damping = source_split(model.sources, model, 1, 1, 8, 1)
        @test production ≈ sum(first, splits)
        @test damping ≈ sum(last, splits)

        initial_height = host(significant_wave_height(model.action))[1]
        for _ in 1:20
            time_step!(model, 30)
        end
        @test all(isfinite, host(model.action))
        @test host(significant_wave_height(model.action))[1] > initial_height
    end

    @testset "SourceLimiter and HighFrequencyTail" begin
        U = 20
        spectral_grid = frequency_grid(Nf=36, Nφ=12)
        cpu_grid = cpu(spectral_grid)
        wind_input = PressureCorrelationInput(wind=U, drag=BulkWindDrag())
        nonlinear = DiscreteInteractionApproximation()
        spectrum = JONSWAPSpectrum(Hs=0.5, Tp=4)

        limited = source_model(PrecomputedSources(; wind_input, nonlinear, high_frequency_tail=nothing), spectral_grid, spectrum)
        unlimited = source_model(PrecomputedSources(; wind_input, nonlinear, limiter=nothing, high_frequency_tail=nothing),
                                 spectral_grid, spectrum)

        # The net source of E(f, φ) is bounded by C g u★ f̄ f⁻⁴, with f̄ the energy-weighted mean frequency
        N = host(limited.action)[1, 1, :, :]
        f = cpu_grid.frequency
        variance = 2π .* f .* N .* host(spectral_cell_measures(spectral_grid)) ./ g
        f̄ = sum(variance .* f) / sum(variance)
        u★ = friction_velocity(BulkWindDrag(), U)
        any_limited = false

        for m in 1:36, n in (1, 4, 7)
            bound = 5e-7 * g * u★ * f̄ / f[m]^4 / Ripple.energy_per_action(cpu_grid, m, g)
            net = source_tendency(unlimited.sources, unlimited, 1, 1, m, n)
            @test source_tendency(limited.sources, limited, 1, 1, m, n) ≈ clamp(net, -bound, bound)
            any_limited |= abs(net) > bound
        end

        @test any_limited

        # The tail of the variance spectrum above max(2.5 f̄, 4 g / (28 × 2π u★)) decays as f⁻⁵ after each time step
        sources = PrecomputedSources(; wind_input, nonlinear)
        model = source_model(sources, spectral_grid, spectrum; timestepper=:SemiImplicitEuler)
        time_step!(model, 60)
        N = host(model.action)[1, 1, :, 1]
        E = [Ripple.energy_per_action(cpu_grid, m, g) * N[m] for m in 1:36]
        tail_frequency = max(2.5 * f̄, 4 * g / (28 * 2π * u★))
        tail = findfirst(>(tail_frequency), f)
        @test tail < 36
        @test E[tail+1:end] ./ E[tail:end-1] ≈ fill(1.1^-5, 36 - tail)

        @test_throws ArgumentError PrecomputedSources(; wind_input=LinearWindInput(rate=1), limiter=SourceLimiter())
        @test PrecomputedSources(; wind_input=LinearWindInput(rate=1)).limiter === nothing
    end

    @testset "Duration-limited growth" begin
        # A single column with the source terms of WAM cycle 4 (ST3 in WAVEWATCH III)
        function grow(U, Δt, duration; drag=WaveSupportedRoughness())
            spectral_grid = frequency_grid(Nf=36, Nφ=24, minimum_frequency=0.03)
            sources = PrecomputedSources(wind_input = PressureCorrelationInput(wind=U; drag),
                                         dissipation = MeanSpectrumWhitecapping(),
                                         nonlinear = DiscreteInteractionApproximation())
            model = source_model(sources, spectral_grid, JONSWAPSpectrum(Hs=0.1, Tp=2.5, spread=0.5);
                                 timestepper=:SemiImplicitEuler)
            for _ in 1:round(Int, duration / Δt)
                time_step!(model, Δt)
            end
            return host(significant_wave_height(model.action))[1]
        end

        # Kahma and Calkoen (1992): g² E / U⁴ = 5.2e-7 χ^0.9 and U ωₚ / g = 13.7 χ^-0.27 with χ = g X / U²,
        # converted to duration t with the peak group velocity, g t / U = 37.5 χ^0.73
        function kahma_calkoen_height(U, t)
            χ = (0.73 * g * t / U / 27.4)^(1 / 0.73)
            return 4 * sqrt(5.2e-7 * χ^0.9) * U^2 / g
        end

        # Growth follows the empirical relation from short to long time steps, and in hurricane-force winds
        # with a drag coefficient that saturates (the sea-state-dependent roughness of Janssen (1991) overestimates
        # the drag in hurricane-force winds, and with it the growth)
        for (U, Δt, drag) in ((15, 60, WaveSupportedRoughness()), (15, 600, WaveSupportedRoughness()), (40, 600, BulkWindDrag(:capped)))
            Hs = grow(U, Δt, 12hours; drag)
            @test isfinite(Hs)
            @test Hs ≈ kahma_calkoen_height(U, 12hours) rtol=0.3
        end

        # A fully developed sea in moderate winds is close to that of Pierson and Moskowitz (1964), Hs = 0.0246 U²
        @test grow(15, 600, 72hours) ≈ 0.0246 * 15^2 rtol=0.1

        # In strong winds the drag coefficient increases, and WAM cycle 4 physics, which scales with u★, saturates
        # well above the Pierson-Moskowitz height for U₁₀
        @test_broken grow(30, 600, 96hours) ≈ 0.0246 * 30^2 rtol=0.1
    end
end
