"""
    time_step!(model::SpectralWaveModel, Δt; callbacks=[])

Step the wave action of `model` forward by `Δt`.
"""
function TimeSteppers.time_step!(model::SpectralWaveModel, Δt; callbacks=[])
    Δt > 0 || throw(ArgumentError("the time step must be positive"))
    step_action!(model, model.timestepper, convert(eltype(model), Δt))
    apply_source_constraints!(model.sources, model.source_state, wave_fields(model))
    apply_propagation_smoothing!(model, model.propagation_smoothing, Δt)
    tick!(model.clock, Δt)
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

    return nothing
end

function step_action!(model, timestepper::SSPRungeKutta3TimeStepper, Δt)
    FT = eltype(model)
    G = model.tendencies
    N⁰ = timestepper.initial_action
    copyto!(N⁰, model.action)

    compute_tendencies!(model)
    launch_step!(model, _euler_step!, G.data, Δt)

    compute_tendencies!(model)
    launch_step!(model, _ssp_runge_kutta3_stage!, N⁰.data, G.data, Δt, convert(FT, 3 // 4), convert(FT, 1 // 4))

    compute_tendencies!(model)
    launch_step!(model, _ssp_runge_kutta3_stage!, N⁰.data, G.data, Δt, convert(FT, 1 // 3), convert(FT, 2 // 3))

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

    return nothing
end
