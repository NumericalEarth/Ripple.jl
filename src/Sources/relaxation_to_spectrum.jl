"""
    RelaxationToSpectrum(target; timescale)

Source term that relaxes the wave action towards `target(x, y, kx, ky)` over `timescale`.
"""
struct RelaxationToSpectrum{F, FT} <: AbstractSourceTerm
    target :: F
    timescale :: FT
end

function RelaxationToSpectrum(target; timescale)
    validate_positive(; timescale)
    return RelaxationToSpectrum(target, float(timescale))
end

@inline function source_split(source::RelaxationToSpectrum, state, fields, i, j, m, n)
    x, y = cell_center(i, j, fields.grid)
    kx, ky = k_components(fields.spectral_grid, m, n)
    damping = 1 / source.timescale
    return source.target(x, y, kx, ky) * damping, damping
end
