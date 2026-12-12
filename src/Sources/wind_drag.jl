"""
    BulkWindDrag(formulation=:linear)

Drag coefficient that relates the friction velocity to the wind speed at 10 meters, ``u_★ = \\sqrt{C_d} U_{10}``:

- `:linear`: ``C_d = (0.8 + 0.065 U_{10}) × 10^{-3}`` (Wu 1982);
- `:capped`: ``C_d = (8.058 + 0.967 U_{10} - 0.016 U_{10}^2) × 10^{-4}``, which saturates in strong winds
  (Hwang 2011) and is bounded from below by ``4 × 10^{-4}``.
"""
struct BulkWindDrag{F} end

function BulkWindDrag(formulation::Symbol=:linear)
    formulation ∈ (:linear, :capped) ||
        throw(ArgumentError("the BulkWindDrag formulation must be :linear or :capped"))
    return BulkWindDrag{formulation}()
end

"""
    drag_coefficient(drag, U₁₀)

Return the drag coefficient for the 10-meter wind speed `U₁₀`.
"""
@inline drag_coefficient(::BulkWindDrag{:linear}, U₁₀) = (8 + 65 * U₁₀ / 100) / 10000

@inline function drag_coefficient(::BulkWindDrag{:capped}, U₁₀)
    Cᵈ = (8058 + 967 * U₁₀ - 16 * U₁₀^2) / 10^7
    return max(Cᵈ, 4 * one(Cᵈ) / 10000)
end

"""
    friction_velocity(drag, U₁₀)

Return the friction velocity ``u_★ = \\sqrt{C_d} U_{10}``.
"""
@inline friction_velocity(drag, U₁₀) = U₁₀ * sqrt(max(drag_coefficient(drag, U₁₀), zero(U₁₀)))
