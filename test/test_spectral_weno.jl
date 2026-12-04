@testset "Spectral WENO on non-uniform grids" begin
    # A smooth, monotone wave action N(κ) = exp(κ / a), whose averages over spectral cells with respect to
    # the measure κ dκ are exact: ∫ κ exp(κ / a) dκ = a exp(κ / a) (κ - a)
    a = 0.05
    N(κ) = exp(κ / a)
    κ_antiderivative(κ) = a * exp(κ / a) * (κ - a)
    log_spaced_faces(Nκ) = exp.(range(log(0.02), log(0.2), length=Nκ+1))

    function cell_averages(κᶠ)
        Δs = diff(κᶠ .^ 2 ./ 2)
        return diff(κ_antiderivative.(κᶠ)) ./ Δs
    end

    @testset "Coefficients reduce to the uniform-grid coefficients" begin
        w = Ripple.weno_coefficients(0:10)
        @test w.table[:, 5, 1] ≈ [1/3, -7/6, 11/6, -1/6, 5/6, 1/3, 1/3, 5/6, -1/6, 1/10, 6/10, 3/10]
        @test w.table[:, 5, 2] ≈ w.table[:, 5, 1]

        periodic = Ripple.weno_coefficients(range(0, 2π, length=9); periodic=true)
        @test periodic.table[:, 1, 1] ≈ w.table[:, 5, 1]
        @test periodic.table[:, 1, 2] ≈ w.table[:, 5, 1]
    end

    # Maximum error of the reconstruction at the faces with a full stencil, from below and from above
    function face_reconstruction_error(Nκ; uniform_coefficients=false)
        κᶠ = log_spaced_faces(Nκ)
        sᶠ = κᶠ .^ 2 ./ 2
        Ñ = cell_averages(κᶠ)
        w = uniform_coefficients ? Ripple.weno_coefficients(0:Nκ) : Ripple.weno_coefficients(sᶠ)

        error = 0.0
        for m in 3:Nκ-3 # the face between the cells m and m + 1
            exact = N(κᶠ[m + 1])
            from_below = Ripple.upwind_face_value(Ñ[m-2:m+3]..., +1, true, w, m + 1)
            from_above = Ripple.upwind_face_value(Ñ[m-2:m+3]..., -1, true, w, m + 1)
            error = max(error, abs(from_below - exact), abs(from_above - exact))
        end

        return error
    end

    @testset "Convergence of the face reconstruction on log-spaced κ" begin
        resolutions = (32, 64, 128, 256, 512)
        errors = [face_reconstruction_error(Nκ) for Nκ in resolutions]
        observed_order = log2.(errors[1:end-1] ./ errors[2:end])
        @info "Order of the WENO reconstruction on log-spaced κ: $observed_order"
        @test all(observed_order[3:end] .> 4.5)

        # Uniform-grid coefficients are at most second-order accurate for averages in κ²/2 on a stretched grid
        uniform_errors = [face_reconstruction_error(Nκ; uniform_coefficients=true) for Nκ in resolutions]
        uniform_order = log2.(uniform_errors[1:end-1] ./ uniform_errors[2:end])
        @info "Order of the uniform-grid WENO reconstruction on log-spaced κ: $uniform_order"
        @test all(uniform_order .< 2.5)
        @test errors[end] < uniform_errors[end] / 1000
    end

    # The refraction tendency of waves along x in a uniform strain ∂x Ux = α, for which κ κ̇ = -α κ².
    # The exact cell average of -(1/κ) ∂κ(κ κ̇ N) with respect to κ dκ is α [κ² N] / Δ(κ²/2).
    function refraction_tendency_error(Nκ)
        κᶠ = log_spaced_faces(Nκ)
        κᶜ = sqrt.(κᶠ[1:end-1] .* κᶠ[2:end])
        spectral_grid = PolarWaveVectorGrid(CPU(); κ=κᶜ, φ=[0.0], κ_faces=κᶠ, φ_faces=[-0.1, 0.1])
        Ñ = reshape(cell_averages(κᶠ), 1, 1, 1, Nκ, 1)

        α = 1e-4
        zero_gradient = zeros(1, 1, Nκ)
        currents = (∂xUx = fill(α, 1, 1, Nκ), ∂yUx = zero_gradient, ∂xUy = zero_gradient, ∂yUy = zero_gradient)
        directions = (cosφᶜ = [1.0], sinφᶜ = [0.0], cosφᶠ = cos.([-0.1, 0.1]), sinφᶠ = sin.([-0.1, 0.1]), periodic_φ = false,
                      κ_weno = Ripple.weno_coefficients(κᶠ .^ 2 ./ 2), φ_weno = Ripple.weno_coefficients([-0.1, 0.1]))
        D = (; currents, bathymetry = nothing, directions)

        Δs = diff(κᶠ .^ 2 ./ 2)
        error = 0.0
        for m in 4:Nκ-3
            Fκ⁻, Fκ⁺, _, _, κ_measure⁻¹, _ = Ripple.refraction_fluxes(1, 1, m, 1, spectral_grid, D, Ñ)
            tendency = -(Fκ⁺ - Fκ⁻) * κ_measure⁻¹
            exact = α * (κᶠ[m+1]^2 * N(κᶠ[m+1]) - κᶠ[m]^2 * N(κᶠ[m])) / Δs[m]
            error = max(error, abs(tendency - exact) / abs(exact))
        end

        return error
    end

    @testset "Convergence of the refraction tendency on log-spaced κ" begin
        errors = [refraction_tendency_error(Nκ) for Nκ in (32, 64, 128, 256, 512)]
        observed_order = log2.(errors[1:end-1] ./ errors[2:end])
        @info "Order of the refraction tendency on log-spaced κ: $observed_order"
        @test all(observed_order[3:end] .> 4.5)
    end
end
