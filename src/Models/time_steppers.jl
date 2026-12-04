#####
##### Time steppers for the wave action.
#####
##### The forward Euler, semi-implicit Euler, and SSP-RK3 time steppers limit the fluxes and sinks of wave action
##### so that the wave action stays nonnegative and transport conserves wave action exactly.
##### Adams-Bashforth is not a convex combination of forward Euler steps, so it is not positivity-preserving.
#####

"""
    ForwardEulerTimeStepper

First-order explicit time stepper, ``N^{n+1} = N^n + Δt G^n``, which is positivity-preserving.
"""
struct ForwardEulerTimeStepper{F}
    limiter :: F
end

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
    limiter :: F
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

Third-order strong-stability-preserving Runge-Kutta time stepper of Shu and Osher (1988),
which is positivity-preserving.
"""
struct SSPRungeKutta3TimeStepper{F}
    initial_action :: F
    limiter :: F
end

"""
    TimeStepper(name::Symbol, action)

Return the time stepper called `name`: one of `:ForwardEuler`, `:SemiImplicitEuler`, `:AB2`, or `:RK3`.
"""
TimeStepper(name::Symbol, action) = TimeStepper(Val(name), action)
TimeStepper(::Val{:ForwardEuler}, action) = ForwardEulerTimeStepper(similar(action))
TimeStepper(::Val{:SemiImplicitEuler}, action) = SemiImplicitEulerTimeStepper(similar(action), similar(action))
TimeStepper(::Val{:AB2}, action) = AdamsBashforth2TimeStepper(similar(action), false)
TimeStepper(::Val{:RK3}, action) = SSPRungeKutta3TimeStepper(similar(action), similar(action))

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
    @inbounds N[i, j, 1, m, n] += Δt * G[i, j, 1, m, n]
end

@kernel function _adams_bashforth2_step!(N, G, G⁻, Δt)
    i, j, m, n = @index(Global, NTuple)
    @inbounds N[i, j, 1, m, n] += Δt * (3 * G[i, j, 1, m, n] / 2 - G⁻[i, j, 1, m, n] / 2)
end

# One stage of SSP-RK3: an Euler step followed by a convex combination with the initial action N⁰
@kernel function _ssp_runge_kutta3_stage!(N, N⁰, G, Δt, α, β)
    i, j, m, n = @index(Global, NTuple)
    @inbounds N[i, j, 1, m, n] = α * N⁰[i, j, 1, m, n] + β * (N[i, j, 1, m, n] + Δt * G[i, j, 1, m, n])
end

# The tendency G excludes the damping λ N, which is treated implicitly
@kernel function _semi_implicit_euler_step!(N, G, λ, Δt)
    i, j, m, n = @index(Global, NTuple)
    @inbounds N[i, j, 1, m, n] = (N[i, j, 1, m, n] + Δt * G[i, j, 1, m, n]) / (1 + Δt * λ[i, j, 1, m, n])
end
