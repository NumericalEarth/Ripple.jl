"""
    time_step!(model::SpectralWaveModel, Δt; callbacks=[])

Step the wave action of `model` forward by `Δt`.
"""
function TimeSteppers.time_step!(model::SpectralWaveModel, Δt; callbacks=[])
    Δt > 0 || throw(ArgumentError("the time step must be positive"))
    step_action!(model, model.timestepper, convert(eltype(model), Δt))
    apply_propagation_smoothing!(model, model.propagation_smoothing, Δt)
    return nothing
end

TimeSteppers.update_state!(model::SpectralWaveModel, callbacks=[]; kwargs...) = nothing

function launch_step!(model, kernel!, args...)
    grid = model.grid
    launch!(architecture(grid), grid, size(model.action), kernel!, model.action.data, args...)
    return nothing
end

function step_action!(model, ::ForwardEulerTimeStepper, Δt)
    compute_tendencies!(model)
    launch_step!(model, _euler_step!, model.tendencies.data, Δt)
    tick!(model.clock, Δt)
    return nothing
end

function step_action!(model, timestepper::AdamsBashforth2TimeStepper, Δt)
    G = model.tendencies
    G⁻ = timestepper.previous_tendencies
    compute_tendencies!(model)

    if timestepper.previous_tendencies_ready
        launch_step!(model, _adams_bashforth2_step!, G.data, G⁻.data, Δt)
    else
        launch_step!(model, _euler_step!, G.data, Δt)
    end

    copyto!(G⁻, G)
    timestepper.previous_tendencies_ready = true
    tick!(model.clock, Δt)

    return nothing
end

# The three stages of SSP-RK3 evaluate tendencies at tⁿ, tⁿ + Δt, and tⁿ + Δt / 2.
function step_action!(model, timestepper::SSPRungeKutta3TimeStepper, Δt)
    FT = eltype(model)
    clock = model.clock
    G = model.tendencies
    N⁰ = timestepper.initial_action
    copyto!(N⁰, model.action)

    # Compute the stage times a priori to avoid accumulating round-off error
    tⁿ⁺¹ = next_time(clock, Δt)
    tⁿ⁺½ = next_time(clock, Δt / 2)

    compute_tendencies!(model)
    launch_step!(model, _euler_step!, G.data, Δt)
    tick_stage!(clock, time_difference_in_seconds(tⁿ⁺¹, clock.time))

    compute_tendencies!(model)
    launch_step!(model, _ssp_runge_kutta3_stage!, N⁰.data, G.data, Δt, convert(FT, 3 // 4), convert(FT, 1 // 4))
    tick_stage!(clock, time_difference_in_seconds(tⁿ⁺½, clock.time))

    compute_tendencies!(model)
    launch_step!(model, _ssp_runge_kutta3_stage!, N⁰.data, G.data, Δt, convert(FT, 1 // 3), convert(FT, 2 // 3))
    tick_stage!(clock, time_difference_in_seconds(tⁿ⁺¹, clock.time), Δt)

    return nothing
end

function step_action!(model, timestepper::SemiImplicitEulerTimeStepper, Δt)
    grid = model.grid
    λ = timestepper.damping_rate
    compute_tendencies!(model)

    # `compute_tendencies!` has computed the source state; without sources there is no damping
    launch!(architecture(grid), grid, size(λ), _compute_damping_rate!,
            λ.data, model.sources, model.source_state, wave_fields(model))

    launch_step!(model, _semi_implicit_euler_step!, model.tendencies.data, λ.data, Δt)
    tick!(model.clock, Δt)

    return nothing
end
