"""
    QTransform(kernel::QKernel, grid)

The finite-volume "Q-transform" on the vertical cells of `grid`, which maps a velocity profile
``u(z)`` to the Doppler velocity ``U(κ) = ∫ u Q \\, dz``, and a wave action spectrum to the
vertical profile of pseudomomentum. The integral of ``Q`` over each vertical cell is exact.
"""
struct QTransform{K, G, Z}
    kernel :: K
    grid :: G
    z_faces :: Z
end

function QTransform(kernel::QKernel, grid::AbstractGrid)
    topology(grid, 3) === Flat &&
        throw(ArgumentError("QTransform requires a grid with a resolved vertical coordinate"))
    z_faces = on_architecture(architecture(grid), collect(znodes(grid, Face())))
    return QTransform(kernel, grid, z_faces)
end

QTransform(grid::AbstractGrid) = QTransform(QKernel(eltype(grid)), grid)

Base.summary(q::QTransform) = string("QTransform on ", size(q.grid, 3), " vertical cells")
Base.show(io::IO, q::QTransform) = print(io, summary(q))

@inline depth_at(i, j, depth::Number) = depth
@inline depth_at(i, j, depth) = @inbounds depth[i, j]
