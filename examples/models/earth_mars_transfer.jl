# Planar heliocentric two-body transfer observed by Earth-based range and
# range-rate measurements. The Earth state is supplied as an interpolant of a
# reference trajectory so the observation model can be evaluated at any time.

using Interpolations

PO.@autodiff struct TwoBody{T} <: PO.AbstractContinuousDynamics
    μ::T
    function TwoBody(μ)
        T = eltype(μ)
        new{T}(μ)
    end
end

PO.@autodiff struct RangeAndRangeRate{T,L} <: PO.AbstractObservation
    et0::T
    etf::T
    interp_earth_pv::L   # four interpolants: x, y, vx, vy of the Earth
    ϵ::T
    function RangeAndRangeRate(et0, etf, interp_earth_pv, ϵ)
        T = eltype(et0)
        new{T,typeof(interp_earth_pv)}(et0, etf, interp_earth_pv, ϵ)
    end
end

PO.@autodiff struct RangeAndRangeRateNoise{T} <: PO.AbstractObservationNoise
    σr::T
    σv::T
    function RangeAndRangeRateNoise(σr, σv)
        T = eltype(σr)
        new{T}(σr, σv)
    end
end

# Gates execution-error model: σ1 (resolution) and σ2 (shutoff) set the error
# along the thrust, σ3 (autopilot) and σ4 (pointing) the error across it.
PO.@autodiff struct Gates2DNoise{T} <: PO.AbstractProcessNoise
    σ1::T
    σ2::T
    σ3::T
    σ4::T
    ε::T
    function Gates2DNoise(σ1, σ2, σ3, σ4, ε)
        T = eltype(σ1)
        new{T}(σ1, σ2, σ3, σ4, ε)
    end
end

function PO.dynamics(model::TwoBody, x, u, t)
    r = sqrt(x[1]^2 + x[2]^2)
    μ = model.μ
    return @SVector [x[3], x[4], -μ * x[1] / r^3 + u[1], -μ * x[2] / r^3 + u[2]]
end

function PO.dynamics!(model::TwoBody, xdot, x, u, t)
    xdot .= PO.dynamics(model, x, u, t)
    return nothing
end

function PO.impulsive_dynamics(model::TwoBody, x, u, t)
    return @SVector [x[1], x[2], x[3] + u[1], x[4] + u[2]]
end

function PO.impulsive_dynamics!(model::TwoBody, xi, x, u, t)
    xi .= x
    xi[3:4] .+= u
    return nothing
end

function PO.evaluate(model::RangeAndRangeRate, x, t)
    tc = clamp(t, model.et0, model.etf)
    p = @SVector [model.interp_earth_pv[1](tc), model.interp_earth_pv[2](tc)]
    pdot = @SVector [model.interp_earth_pv[3](tc), model.interp_earth_pv[4](tc)]
    r = @SVector [x[1] - p[1], x[2] - p[2]]
    v = @SVector [x[3] - pdot[1], x[4] - pdot[2]]
    rnorm = sqrt(dot(r, r) + model.ϵ^2)
    return @SVector [rnorm, dot(r, v) / rnorm]
end

function PO.evaluate!(model::RangeAndRangeRate, y, x, t)
    y .= PO.evaluate(model, x, t)
    return nothing
end

PO.evaluate(model::RangeAndRangeRateNoise, x, t) = @SMatrix [model.σr^2 0; 0 model.σv^2]

function PO.evaluate!(model::RangeAndRangeRateNoise, R, x, t)
    copyto!(R, PO.evaluate(model, x, t))
    return nothing
end

function _gates2d_sqrt_covariance(model, u)
    r2 = dot(u, u)
    ẑ = u / sqrt(r2 + model.ε)
    σm2 = model.σ1^2 + model.σ2^2 * r2
    σp2 = model.σ3^2 + model.σ4^2 * r2
    a = sqrt(σp2)
    b = sqrt(σm2)
    return a * _gates2d_identity(u) + (b - a) * (ẑ * ẑ')
end

# A static identity for a static control, so that the noise matrix is static
# and its evaluation allocates nothing (`I(2)` is a Diagonal over a Vector).
_gates2d_identity(::StaticVector) = SMatrix{2,2,Bool}(I)
_gates2d_identity(u) = I(2)

function PO.evaluate(model::Gates2DNoise, x, u)
    B = @SMatrix [0.0 0.0;
                  0.0 0.0;
                  1.0 0.0;
                  0.0 1.0]
    return B * _gates2d_sqrt_covariance(model, u)
end

function PO.evaluate!(model::Gates2DNoise, F, x, u)
    F .= PO.evaluate(model, x, u)
    return nothing
end

PO.state_dim(::TwoBody) = 4
PO.control_dim(::TwoBody) = 2
PO.state_dim(::RangeAndRangeRate) = 4
PO.output_dim(::RangeAndRangeRate) = 2
PO.state_dim(::RangeAndRangeRateNoise) = 4
PO.output_dim(::RangeAndRangeRateNoise) = 2
PO.state_dim(::Gates2DNoise) = 4
PO.control_dim(::Gates2DNoise) = 2
PO.output_dim(::Gates2DNoise) = 2
