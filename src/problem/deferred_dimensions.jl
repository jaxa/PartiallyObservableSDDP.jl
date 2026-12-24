"""
    DeferredDimensions(build)

A cost or constraint whose nominal state and control dimensions are filled in
later. Cost and constraint constructors return one when they are called without
`n` and `m`; `Problem(dynamics; ...)` then calls `build(n, m)` with the nominal
dimensions of its dynamics. Pass `n` and `m` to a constructor to build the
object immediately.
"""
struct DeferredDimensions{F}
    build::F
end

"""
    bind_dimensions(x, n, m)

Return `x`, or for a `DeferredDimensions` the cost or constraint built
for nominal state dimension `n` and control dimension `m`.
"""
bind_dimensions(x, n, m) = x
bind_dimensions(d::DeferredDimensions, n, m) = d.build(n, m)

# Constructors call `_with_dimensions(build, n, m)`: built now when both
# dimensions are given, deferred when neither is.
function _with_dimensions(build, n, m)
    n === nothing && m === nothing && return DeferredDimensions(build)
    (n === nothing || m === nothing) && throw(ArgumentError("give both n and m, or neither"))
    return build(Int(n), Int(m))
end
