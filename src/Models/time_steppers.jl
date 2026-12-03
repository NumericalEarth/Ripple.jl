#####
##### Time steppers for the wave action. Every stage clips the wave action to be nonnegative.
#####

"""
    ForwardEulerTimeStepper()

First-order explicit time stepper, ``N^{n+1} = N^n + Δt G^n``.
"""
struct ForwardEulerTimeStepper end

"""
    SemiImplicitEulerTimeStepper

First-order time stepper that treats the damping part of the source terms implicitly:
with source ``S = P - λ N`` and all other tendencies ``T``,

```math
N^{n+1} = \\frac{N^n + Δt (T^n + P^n)}{1 + Δt λ^n} .
```
"""
struct SemiImplicitEulerTimeStepper{F}
    damping_rate :: F
end

"""
    AdamsBashforth2TimeStepper

Second-order Adams-Bashforth time stepper, ``N^{n+1} = N^n + Δt (3 G^n - G^{n-1}) / 2``,
which takes a forward Euler step when the previous tendency is not available.
"""
mutable struct AdamsBashforth2TimeStepper{F}
    const previous_tendencies :: F
    previous_tendencies_ready :: Bool
end

"""
    SSPRungeKutta3TimeStepper

Third-order strong-stability-preserving Runge-Kutta time stepper of Shu and Osher (1988).
"""
struct SSPRungeKutta3TimeStepper{F}
    initial_action :: F
end

"""
    TimeStepper(name::Symbol, action)

Return the time stepper called `name`: one of `:ForwardEuler`, `:SemiImplicitEuler`, `:AB2`, or `:RK3`.
"""
TimeStepper(name::Symbol, action) = TimeStepper(Val(name), action)
TimeStepper(::Val{:ForwardEuler}, action) = ForwardEulerTimeStepper()
TimeStepper(::Val{:SemiImplicitEuler}, action) = SemiImplicitEulerTimeStepper(similar(action))
TimeStepper(::Val{:AB2}, action) = AdamsBashforth2TimeStepper(similar(action), false)
TimeStepper(::Val{:RK3}, action) = SSPRungeKutta3TimeStepper(similar(action))

TimeStepper(::Val{name}, action) where name =
    throw(ArgumentError("timestepper must be :ForwardEuler, :SemiImplicitEuler, :AB2, or :RK3, but got :$name"))

TimeSteppers.reset!(::Union{ForwardEulerTimeStepper, SemiImplicitEulerTimeStepper, SSPRungeKutta3TimeStepper}) = nothing

function TimeSteppers.reset!(timestepper::AdamsBashforth2TimeStepper)
    timestepper.previous_tendencies_ready = false
    return nothing
end

Base.summary(ts::Union{ForwardEulerTimeStepper, SemiImplicitEulerTimeStepper,
                       AdamsBashforth2TimeStepper, SSPRungeKutta3TimeStepper}) = string(nameof(typeof(ts)))

#####
##### Kernels
#####

@kernel function _euler_step!(N, G, Δt)
    i, j, m, n = @index(Global, NTuple)
    @inbounds N[i, j, 1, m, n] = max(0, N[i, j, 1, m, n] + Δt * G[i, j, 1, m, n])
end

@kernel function _adams_bashforth2_step!(N, G, G⁻, Δt)
    i, j, m, n = @index(Global, NTuple)
    @inbounds begin
        tendency = 3 * G[i, j, 1, m, n] / 2 - G⁻[i, j, 1, m, n] / 2
        N[i, j, 1, m, n] = max(0, N[i, j, 1, m, n] + Δt * tendency)
    end
end

# One stage of SSP-RK3: an Euler step followed by a convex combination with the initial action N⁰
@kernel function _ssp_runge_kutta3_stage!(N, N⁰, G, Δt, α, β)
    i, j, m, n = @index(Global, NTuple)
    @inbounds begin
        euler = max(0, N[i, j, 1, m, n] + Δt * G[i, j, 1, m, n])
        N[i, j, 1, m, n] = max(0, α * N⁰[i, j, 1, m, n] + β * euler)
    end
end

@kernel function _compute_damping_rate!(λ, sources, state, fields)
    i, j, m, n = @index(Global, NTuple)
    @inbounds λ[i, j, 1, m, n] = implicit_source_rate(sources, state, fields, i, j, m, n)
end

@kernel function _semi_implicit_euler_step!(N, G, λ, Δt)
    i, j, m, n = @index(Global, NTuple)
    @inbounds begin
        λᵢⱼ = λ[i, j, 1, m, n]
        explicit_tendency = G[i, j, 1, m, n] + λᵢⱼ * N[i, j, 1, m, n]
        N[i, j, 1, m, n] = max(0, (N[i, j, 1, m, n] + Δt * explicit_tendency) / (1 + Δt * λᵢⱼ))
    end
end
