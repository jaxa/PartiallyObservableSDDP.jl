"""
    AffineTimeChart(reference, scale)

Affine chart `t = reference + scale*theta` mapping a well-scaled working time coordinate
`theta` to physical time `t`. The epoch manager uses it to keep normalized stage times
near unity while time-dependent models evaluate ephemerides at the physical time.
"""
struct AffineTimeChart{T<:Real}
    reference::T
    scale::T
    function AffineTimeChart(reference::T, scale::T) where {T<:Real}
        isfinite(reference) || throw(ArgumentError("time-chart reference must be finite"))
        isfinite(scale) && scale > zero(scale) ||
            throw(ArgumentError("time-chart scale must be finite and strictly positive"))
        new{T}(reference, scale)
    end
end

function AffineTimeChart(reference::Real, scale::Real)
    promoted_reference, promoted_scale = promote(reference, scale)
    return AffineTimeChart(promoted_reference, promoted_scale)
end

@inline to_physical_time(chart::AffineTimeChart, normalized_time::Real) =
    chart.reference + chart.scale * normalized_time
@inline to_normalized_time(chart::AffineTimeChart, physical_time::Real) =
    (physical_time - chart.reference) / chart.scale
