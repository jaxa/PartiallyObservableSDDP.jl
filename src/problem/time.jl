"""
    Duration

A fixed physical duration. Construct with `2seconds`, `3minutes`, or `1days`.
Years and centuries mean Julian years (365.25 days), not calendar arithmetic.
"""
struct Duration{U,T<:Real}
    magnitude::T
end

struct DurationUnit{S} end
const seconds = DurationUnit{1}()
const minutes = DurationUnit{60}()
const hours = DurationUnit{3600}()
const days = DurationUnit{86400}()
const years = DurationUnit{31557600}()
const centuries = DurationUnit{3155760000}()
_time_factor(::DurationUnit{S}) where {S} = S
unit(::Duration{U}) where {U} = U()
value(t::Duration) = t.magnitude
(u::DurationUnit)(x::Real) = Duration{typeof(u),typeof(float(x))}(float(x))
(u::DurationUnit)(t::Duration) = u(value(t) * (_time_factor(unit(t)) / _time_factor(u)))
_duration_seconds(t::Duration) = value(seconds(t))
Base.:*(x::Real, u::DurationUnit) = u(x)
Base.:*(x::Real, t::Duration) = unit(t)(x * value(t))
Base.:*(t::Duration, x::Real) = x * t
Base.zero(t::Duration) = unit(t)(zero(value(t)))
Base.zero(::Type{Duration{U,T}}) where {U,T} = U()(zero(T))
Base.isfinite(t::Duration) = isfinite(value(t))
Base.abs(t::Duration) = unit(t)(abs(value(t)))
Base.isapprox(a::Duration, b::Duration; kwargs...) = isapprox(_duration_seconds(a), _duration_seconds(b); kwargs...)
Base.broadcastable(t::Union{Duration,DurationUnit}) = Ref(t)
Base.show(io::IO, t::Duration) = print(io, _duration_seconds(t), " seconds")

"""
    EphemerisEpoch(et::Real)

An absolute epoch stored as Float64 TDB seconds past J2000 (the ephemeris time
`et` of SPICE). A UTC date is converted to it outside this package, for example
with `SPICE.utc2et` and a leap-second kernel.
"""
struct EphemerisEpoch
    et::Float64
    function EphemerisEpoch(et::Real)
        isfinite(et) || throw(ArgumentError("ephemeris time must be finite"))
        new(Float64(et))
    end
end

"Return TDB seconds past J2000 without converting through a calendar string."
ephemeris_time(epoch::EphemerisEpoch) = epoch.et
Base.:+(epoch::EphemerisEpoch, dt::Duration) = EphemerisEpoch(epoch.et + _duration_seconds(dt))
Base.:-(epoch::EphemerisEpoch, dt::Duration) = EphemerisEpoch(epoch.et - _duration_seconds(dt))
Base.:-(a::EphemerisEpoch, b::EphemerisEpoch) = (a.et-b.et)*seconds
Base.show(io::IO, epoch::EphemerisEpoch) = print(io, "EphemerisEpoch(", epoch.et, ")")
function Base.range(a::T, b::T; length::Integer) where {T<:Union{Duration,EphemerisEpoch}}
    length >= 1 || throw(ArgumentError("length must be positive"))
    length == 1 && return [a]
    result = [a + (b-a)*(k/(length-1)) for k in 0:length-1]
    result[end] = b
    return result
end
