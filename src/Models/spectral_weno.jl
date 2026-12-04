#####
##### Fifth-order WENO reconstruction (Jiang and Shu, 1996) on non-uniform spectral grids
#####
##### The unknowns are averages over spectral cells with respect to the measure of the cell, which is
##### κ dκ = d(κ²/2) in wavenumber and dφ in direction. The reconstruction in wavenumber is therefore carried
##### out in the coordinate s = κ²/2, which is non-uniform even for uniformly-spaced κ. The coefficients of the
##### three candidate stencils and the optimal weights depend on the spacing of the cells around each face,
##### and are tabulated once (Shu, 1998). The smoothness indicators keep their uniform-grid form, as in
##### Oceananigans' WENO schemes, which does not affect the order of accuracy in smooth regions.
#####

"""
    WENOCoefficients(table)

Coefficients of fifth-order WENO reconstructions at the faces of a non-uniform grid, stored in `table`
with size `(12, Nfaces, 2)`. For each face `f` and upwind direction `b` (`1` for reconstruction from
the cell below the face, and `2` from the cell above), `table[:, f, b]` holds the coefficients of the
three candidate stencils followed by the three optimal weights.
"""
struct WENOCoefficients{T}
    table :: T
end

Adapt.adapt_structure(to, w::WENOCoefficients) = WENOCoefficients(adapt(to, w.table))

# The coefficients of the polynomial reconstruction at `xᶠ` from the averages over the cells with `faces`:
# Σⱼ cⱼ ⟨q⟩ⱼ = q(xᶠ) for every polynomial q of degree less than the number of cells.
function reconstruction_weights(faces, xᶠ)
    k = length(faces) - 1
    h = maximum(diff(faces))
    a = (faces[1:k] .- xᶠ) ./ h
    b = (faces[2:k+1] .- xᶠ) ./ h
    A = [(b[j]^(p + 1) - a[j]^(p + 1)) / ((p + 1) * (b[j] - a[j])) for p in 0:k-1, j in 1:k]
    rhs = [p == 0 ? 1.0 : 0.0 for p in 0:k-1]
    return A \ rhs
end

# Faces of the cell `c` of a grid with `faces`, extended periodically or by the spacing of the end cells
function cell_faces(faces, c, periodic)
    Nc = length(faces) - 1
    if periodic
        period = faces[end] - faces[1]
        shift = fld(c - 1, Nc) * period
        c₀ = mod1(c, Nc)
        return faces[c₀] + shift, faces[c₀ + 1] + shift
    elseif c < 1
        Δ = faces[2] - faces[1]
        return faces[1] + (c - 1) * Δ, faces[1] + c * Δ
    elseif c > Nc
        Δ = faces[end] - faces[end-1]
        return faces[end] + (c - Nc - 1) * Δ, faces[end] + (c - Nc) * Δ
    else
        return faces[c], faces[c + 1]
    end
end

# Coefficients for the face between the cells `m` and `m + 1` from the five `cells`, ordered from the
# farthest upwind cell to the farthest downwind cell.
function face_weno_coefficients(faces, m, cells, periodic)
    xᶠ = cell_faces(faces, m, periodic)[2]
    stencil_faces(cs) = vcat([cell_faces(faces, c, periodic)[1] for c in cs], cell_faces(faces, last(cs), periodic)[2])

    # Faces of non-monotone stencils are sorted; the weights are permuted back to the order of `cells`
    function weights(cs)
        order = sortperm(collect(cs))
        sorted = collect(cs)[order]
        w = reconstruction_weights(stencil_faces(sorted), xᶠ)
        unsorted = similar(w)
        unsorted[order] = w
        return unsorted
    end

    c₀ = weights(cells[1:3])
    c₁ = weights(cells[2:4])
    c₂ = weights(cells[3:5])
    C = weights(cells)

    # Optimal weights d such that d₀ c₀ + d₁ c₁ + d₂ c₂ = C on the five cells
    M = zeros(5, 3)
    M[1:3, 1] = c₀
    M[2:4, 2] = c₁
    M[3:5, 3] = c₂
    d = M \ C

    return vcat(c₀, c₁, c₂, d)
end

"""
    weno_coefficients(faces; periodic=false)

Tabulate the coefficients of fifth-order WENO reconstructions at every face of the cells with `faces`.
"""
function weno_coefficients(faces; periodic=false)
    faces = convert(Vector{Float64}, Array(faces))
    Nc = length(faces) - 1
    table = zeros(12, Nc + 1, 2)
    for f in 1:Nc+1
        m = f - 1 # the face between the cells m and m + 1
        table[:, f, 1] = face_weno_coefficients(faces, m, (m - 2, m - 1, m, m + 1, m + 2), periodic)
        table[:, f, 2] = face_weno_coefficients(faces, m, (m + 3, m + 2, m + 1, m, m - 1), periodic)
    end
    return WENOCoefficients(table)
end

on_architecture_weno(arch, FT, w::WENOCoefficients) = WENOCoefficients(on_architecture(arch, convert(Array{FT}, w.table)))

# Reconstruction from the five values ψ₁, …, ψ₅, ordered from the farthest upwind to the farthest downwind cell
@inline function weno5_reconstruction(ψ₁, ψ₂, ψ₃, ψ₄, ψ₅, w::WENOCoefficients, f, b)
    FT = typeof(ψ₃)
    ε = 10^4 * eps(FT)
    c = w.table

    @inbounds begin
        p₀ = c[1, f, b] * ψ₁ + c[2, f, b] * ψ₂ + c[3, f, b] * ψ₃
        p₁ = c[4, f, b] * ψ₂ + c[5, f, b] * ψ₃ + c[6, f, b] * ψ₄
        p₂ = c[7, f, b] * ψ₃ + c[8, f, b] * ψ₄ + c[9, f, b] * ψ₅
        d₀ = c[10, f, b]
        d₁ = c[11, f, b]
        d₂ = c[12, f, b]
    end

    β₀ = 13 * (ψ₁ - 2 * ψ₂ + ψ₃)^2 / 12 + (ψ₁ - 4 * ψ₂ + 3 * ψ₃)^2 / 4
    β₁ = 13 * (ψ₂ - 2 * ψ₃ + ψ₄)^2 / 12 + (ψ₂ - ψ₄)^2 / 4
    β₂ = 13 * (ψ₃ - 2 * ψ₄ + ψ₅)^2 / 12 + (3 * ψ₃ - 4 * ψ₄ + ψ₅)^2 / 4

    α₀ = d₀ / (ε + β₀)^2
    α₁ = d₁ / (ε + β₁)^2
    α₂ = d₂ / (ε + β₂)^2

    return (α₀ * p₀ + α₁ * p₁ + α₂ * p₂) / (α₀ + α₁ + α₂)
end

"""
    upwind_face_value(ψ₋₂, ψ₋₁, ψ₀, ψ₊₁, ψ₊₂, ψ₊₃, velocity, has_stencil, coefficients, f)

Return the upwind-biased reconstruction of `ψ` at the face `f` between `ψ₀` and `ψ₊₁`: fifth-order WENO
with `coefficients` if `has_stencil`, and first-order upwind otherwise.
"""
@inline function upwind_face_value(ψ₋₂, ψ₋₁, ψ₀, ψ₊₁, ψ₊₂, ψ₊₃, velocity, has_stencil, coefficients, f)
    rightward = velocity >= 0

    # The stencil is mirrored for leftward velocities
    a = ifelse(rightward, ψ₋₂, ψ₊₃)
    b = ifelse(rightward, ψ₋₁, ψ₊₂)
    c = ifelse(rightward, ψ₀, ψ₊₁)
    d = ifelse(rightward, ψ₊₁, ψ₀)
    e = ifelse(rightward, ψ₊₂, ψ₋₁)
    bias = ifelse(rightward, 1, 2)

    return ifelse(has_stencil, weno5_reconstruction(a, b, c, d, e, coefficients, f, bias), c)
end
