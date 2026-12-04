"""
    AbstractSpectralGrid{FT, Arch}

Abstract supertype for two-dimensional spectral grids with floating point type `FT`
on architecture `Arch`. Wave action is stored as a cell average over each spectral cell,
so that spectral integrals are sums of cell values times `spectral_cell_measures`.
"""
abstract type AbstractSpectralGrid{FT, Arch} end

Base.eltype(::AbstractSpectralGrid{FT}) where FT = FT
Architectures.architecture(grid::AbstractSpectralGrid) = grid.architecture

function centers_to_faces(centers::AbstractVector)
    N = length(centers)
    FT = eltype(centers)
    faces = Vector{FT}(undef, N + 1)

    if N == 1
        faces[1] = centers[1] - 1 // 2
        faces[2] = centers[1] + 1 // 2
    else
        for i in 2:N
            faces[i] = (centers[i-1] + centers[i]) / 2
        end
        faces[1] = centers[1] - (faces[2] - centers[1])
        faces[end] = centers[end] + (centers[end] - faces[end-1])
    end

    return faces
end

function lower_bounded_centers_to_faces(centers::AbstractVector, lower)
    faces = centers_to_faces(centers)
    faces[1] = max(faces[1], lower)
    return faces
end

function periodic_direction_faces(φ::AbstractVector)
    FT = eltype(φ)
    Nφ = length(φ)
    Δφ = convert(FT, 2π) / Nφ
    return [φ[1] - Δφ / 2 + (n - 1) * Δφ for n in 1:Nφ+1]
end

function validate_coordinate(name, centers, faces)
    length(centers) > 0 || throw(ArgumentError("$name centers must be non-empty"))
    length(faces) == length(centers) + 1 ||
        throw(ArgumentError("$name faces must have length length(centers) + 1"))
    issorted(faces; lt = <=) || throw(ArgumentError("$name faces must be strictly increasing"))
    all(faces[i] <= centers[i] <= faces[i+1] for i in eachindex(centers)) ||
        throw(ArgumentError("every $name center must lie inside its cell faces"))
    return nothing
end

function validate_positive_coordinate(name, centers, faces)
    validate_coordinate(name, centers, faces)
    all(>(0), centers) || throw(ArgumentError("$name centers must be positive"))
    first(faces) >= 0 || throw(ArgumentError("$name faces must be nonnegative"))
    return nothing
end

annular_cell_measures(κᶠ, φᶠ) = [(κᶠ[m+1]^2 - κᶠ[m]^2) / 2 * (φᶠ[n+1] - φᶠ[n])
                                 for m in 1:length(κᶠ)-1, n in 1:length(φᶠ)-1]

"""
    coordinate_centers(grid::AbstractSpectralGrid, dim)

Return the cell centers of the spectral coordinate `dim` of `grid`.
"""
function coordinate_centers end

"""
    coordinate_faces(grid::AbstractSpectralGrid, dim)

Return the cell faces of the spectral coordinate `dim` of `grid`.
"""
function coordinate_faces end

"""
    k_components(grid::AbstractSpectralGrid, m, n)

Return the components `(kx, ky)` of the wavevector at the center of the spectral cell `(m, n)`.
"""
function k_components end

"""
    radial_wavenumber(grid::AbstractSpectralGrid, m, n)

Return the magnitude of the wavevector at the center of the spectral cell `(m, n)`.
"""
function radial_wavenumber end

"""
    coordinate_size(grid::AbstractSpectralGrid)

Return the number of cells along the two spectral coordinates of `grid`.
"""
coordinate_size(grid::AbstractSpectralGrid) = size(grid.weights)

"""
    coordinate_spacings(grid::AbstractSpectralGrid, dim)

Return the cell widths of the spectral coordinate `dim` of `grid`.
"""
coordinate_spacings(grid::AbstractSpectralGrid, dim) = diff(coordinate_faces(grid, dim))

"""
    spectral_cell_measures(grid::AbstractSpectralGrid)

Return the array of spectral cell measures ``∫∫ d²k`` over each cell of `grid`.
"""
spectral_cell_measures(grid::AbstractSpectralGrid) = grid.weights

"""
    spectral_cell_measure(grid::AbstractSpectralGrid, m, n)

Return the measure ``∫∫ d²k`` of the spectral cell `(m, n)`.
"""
@inline spectral_cell_measure(grid::AbstractSpectralGrid, m, n) = @inbounds grid.weights[m, n]

"""
    spectral_first_moment_measures(grid::AbstractSpectralGrid, m, n)

Return the integrals ``∫∫ (k_x, k_y) \\, d²k`` over the spectral cell `(m, n)`.
"""
@inline function spectral_first_moment_measures(grid::AbstractSpectralGrid, m, n)
    kx, ky = k_components(grid, m, n)
    weight = spectral_cell_measure(grid, m, n)
    return kx * weight, ky * weight
end

"""
    spectral_second_moment_measures(grid::AbstractSpectralGrid, m, n)

Return the integrals ``∫∫ (k_x², k_x k_y, k_y²) \\, d²k`` over the spectral cell `(m, n)`.
"""
@inline function spectral_second_moment_measures(grid::AbstractSpectralGrid, m, n)
    kx, ky = k_components(grid, m, n)
    weight = spectral_cell_measure(grid, m, n)
    return kx^2 * weight, kx * ky * weight, ky^2 * weight
end

"""
    spectral_table(f, grid::AbstractSpectralGrid, FT=eltype(grid))

Return an array with elements `f(grid, m, n)` for every spectral cell `(m, n)`,
on the architecture of `grid`. Tuple-valued `f` produce a tuple of arrays.
"""
function spectral_table(f, grid::AbstractSpectralGrid, FT=eltype(grid))
    cpu_grid = on_architecture(CPU(), grid)
    Nξ, Nη = coordinate_size(grid)
    values = [f(cpu_grid, m, n) for m in 1:Nξ, n in 1:Nη]
    return table_on_architecture(architecture(grid), FT, values)
end

table_on_architecture(arch, FT, values::AbstractArray{<:Number}) = on_architecture(arch, convert(Array{FT}, values))

function table_on_architecture(arch, FT, values::AbstractArray{<:Tuple})
    N = length(first(values))
    return ntuple(c -> table_on_architecture(arch, FT, getindex.(values, c)), N)
end

#####
##### Show
#####

topology_string(::Periodic) = "Periodic"
topology_string(::Bounded) = "Bounded "

domain_closing_bracket(::Bounded) = "]"
domain_closing_bracket(::Periodic) = ")"

prettynumber(x) = @sprintf("%.4g", x)

function coordinate_domain_string(topology, faces)
    faces = Array(faces)
    return string("[", prettynumber(first(faces)), ", ", prettynumber(last(faces)), domain_closing_bracket(topology))
end

function coordinate_spacing_string(faces, name)
    Δ = diff(Array(faces))
    Δmin, Δmax = extrema(Δ)
    if isapprox(Δmin, Δmax; rtol=1e-6)
        return string("regularly spaced with Δ", name, "=", prettynumber(Δmin))
    else
        return string("variably spaced with min(Δ", name, ")=", prettynumber(Δmin),
                      ", max(Δ", name, ")=", prettynumber(Δmax))
    end
end

function coordinate_summary(topology, faces, name)
    return string(topology_string(topology), " ", name, " ∈ ",
                  coordinate_domain_string(topology, faces), " ",
                  coordinate_spacing_string(faces, name))
end

function Base.summary(grid::AbstractSpectralGrid)
    Nξ, Nη = coordinate_size(grid)
    topologies = map(t -> strip(topology_string(t)), spectral_topology(grid))
    return string(Nξ, "×", Nη, " ", nameof(typeof(grid)),
                  "{", eltype(grid), ", ", topologies[1], ", ", topologies[2], "}",
                  " on ", summary(architecture(grid)))
end

function print_coordinate_tree(io, lines)
    for (n, line) in enumerate(lines)
        prefix = n == length(lines) ? "└── " : "├── "
        print(io, prefix, line)
        n < length(lines) && println(io)
    end
    return nothing
end
