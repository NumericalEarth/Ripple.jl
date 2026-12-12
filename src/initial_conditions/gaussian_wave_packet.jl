"""
    GaussianWavePacket(; x0=0, y0=0, kx0=1, ky0=0, spatial_width=1, spectral_width=0.2, amplitude=1)

A wave packet that is Gaussian both in physical space, centered on `(x0, y0)`, and in spectral space,
centered on `(kx0, ky0)`. `GaussianWavePacket`s are functions of `(x, y, kx, ky)` that can be passed to `set!`.
"""
struct GaussianWavePacket{FT}
    x0 :: FT
    y0 :: FT
    kx0 :: FT
    ky0 :: FT
    spatial_width :: FT
    spectral_width :: FT
    amplitude :: FT
end

function GaussianWavePacket(; x0=0, y0=0, kx0=1, ky0=0, spatial_width=1, spectral_width=0.2, amplitude=1)
    validate_positive(; spatial_width, spectral_width)
    amplitude >= 0 || throw(ArgumentError("amplitude must be nonnegative"))
    parameters = promote(float(x0), float(y0), float(kx0), float(ky0),
                         float(spatial_width), float(spectral_width), float(amplitude))
    return GaussianWavePacket(parameters...)
end

function (p::GaussianWavePacket)(x, y, kx, ky)
    r² = (x - p.x0)^2 + (y - p.y0)^2
    k² = (kx - p.kx0)^2 + (ky - p.ky0)^2
    return p.amplitude * exp(-r² / (2 * p.spatial_width^2) - k² / (2 * p.spectral_width^2))
end
