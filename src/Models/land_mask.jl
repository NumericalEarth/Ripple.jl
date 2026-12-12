#####
##### Land, where the depth is zero
#####
##### Land columns have no wave action, and no action flows through the faces between land and water.
#####

"""
    wet_mask(depth, grid)

Return `nothing` if every column of `grid` is water, and otherwise an array with horizontal halos
that is one over water and zero over land, where `depth` is zero.
"""
wet_mask(depth, grid) = nothing

function wet_mask(depth::AbstractField, grid)
    minimum(depth) > 0 && return nothing
    FT = eltype(grid)
    mask = horizontal_array(grid, FT)
    horizontal_interior(mask, grid) .= depth_values(depth) .> 0
    fill_horizontal_halos!(mask, grid)
    return mask
end

@inline is_wet(::Nothing, i, j) = true
@inline is_wet(mask, i, j) = @inbounds mask[i, j] > 0

"""
    mask_land!(action, mask, grid)

Set the wave action over land to zero.
"""
mask_land!(action, ::Nothing, grid) = nothing

function mask_land!(action, mask, grid)
    interior(action) .*= horizontal_interior(mask, grid)
    return nothing
end
