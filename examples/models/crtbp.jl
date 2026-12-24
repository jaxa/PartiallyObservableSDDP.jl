# Circular restricted three-body problem (Earth-Moon rotating frame) with a
# range / range-rate sensor and Gates-type execution-error process noise.

PO.@autodiff struct CRTBP{T} <: PO.AbstractContinuousDynamics
    μ::T
    function CRTBP(μ)
        T = eltype(μ)
        new{T}(μ)
    end
end

PO.@autodiff struct CRTBPRangeAndRangeRate <: PO.AbstractObservation end

PO.@autodiff struct CRTBPRangeAndRangeRateNoise{T} <: PO.AbstractObservationNoise
    σr::T
    σv::T
    function CRTBPRangeAndRangeRateNoise(σr, σv)
        T = eltype(σr)
        new{T}(σr, σv)
    end
end

# Gates model: fixed and proportional magnitude / pointing errors of the
# commanded acceleration, returned as the (6 x 3) noise injection matrix.
PO.@autodiff struct Gates3DNoise{T} <: PO.AbstractProcessNoise
    σ1::T
    σ2::T
    σ3::T
    σ4::T
    ε::T
    function Gates3DNoise(σ1, σ2, σ3, σ4, ε)
        T = eltype(σ1)
        new{T}(σ1, σ2, σ3, σ4, ε)
    end
end

function PO.dynamics(model::CRTBP, x, u, t)
    μ = model.μ
    q1, q2, q3 = x[1], x[2], x[3]
    qd1, qd2, qd3 = x[4], x[5], x[6]

    r1 = q1 + μ - 1
    r2 = q1 + μ
    q23 = q2^2 + q3^2
    rho1 = (q23 + r1^2)^(3/2)
    rho2 = (q23 + r2^2)^(3/2)

    qdd1 = 2qd2 + q1 - μ*r1/rho1 - (1-μ)*r2/rho2 + u[1]
    qdd2 = -2qd1 + q2 - q2*μ/rho1 - q2*(1-μ)/rho2 + u[2]
    qdd3 = -q3*μ/rho1 - q3*(1-μ)/rho2 + u[3]
    return @SVector [qd1, qd2, qd3, qdd1, qdd2, qdd3]
end

function PO.dynamics!(model::CRTBP, dx, x, u, t)
    dx .= PO.dynamics(model, x, u, t)
    return nothing
end

function PO.impulsive_dynamics(model::CRTBP, x, u, t)
    return @SVector [x[1], x[2], x[3], x[4] + u[1], x[5] + u[2], x[6] + u[3]]
end

function PO.impulsive_dynamics!(model::CRTBP, xi, x, u, t)
    xi .= x
    xi[4:6] .+= u
    return nothing
end

const CRTBP_EARTH_POSITION = @SVector [-0.0121505856, 0.0, 0.0]

function PO.evaluate(model::CRTBPRangeAndRangeRate, x, t)
    r = @SVector [x[1] - CRTBP_EARTH_POSITION[1], x[2] - CRTBP_EARTH_POSITION[2], x[3] - CRTBP_EARTH_POSITION[3]]
    v = @SVector [x[4], x[5], x[6]]
    rnorm = norm(r)
    return @SVector [rnorm, dot(r, v) / rnorm]
end

function PO.evaluate!(model::CRTBPRangeAndRangeRate, y, x, t)
    y .= PO.evaluate(model, x, t)
    return nothing
end

PO.evaluate(model::CRTBPRangeAndRangeRateNoise, x, t) = @SMatrix [model.σr^2 0; 0 model.σv^2]

function PO.evaluate!(model::CRTBPRangeAndRangeRateNoise, R, x, t)
    copyto!(R, PO.evaluate(model, x, t))
    return nothing
end

function _gates_sqrt_covariance(model, u, ndim)
    r2 = dot(u, u)
    ẑ = u / sqrt(r2 + model.ε)
    σm2 = model.σ1^2 + model.σ2^2 * r2   # along the thrust direction
    σp2 = model.σ3^2 + model.σ4^2 * r2   # perpendicular to it
    a = sqrt(σp2)
    b = sqrt(σm2)
    return a * _gates_identity(u, ndim) + (b - a) * (ẑ * ẑ')
end

# A static identity for a static control, so that the noise matrix is static
# and its evaluation allocates nothing (`I(ndim)` is a Diagonal over a Vector).
_gates_identity(::StaticVector{N}, ndim) where {N} = SMatrix{N,N,Bool}(I)
_gates_identity(u, ndim) = I(ndim)

function PO.evaluate(model::Gates3DNoise, x, u)
    B = @SMatrix [0.0 0.0 0.0;
                  0.0 0.0 0.0;
                  0.0 0.0 0.0;
                  1.0 0.0 0.0;
                  0.0 1.0 0.0;
                  0.0 0.0 1.0]
    return B * _gates_sqrt_covariance(model, u, 3)
end

function PO.evaluate!(model::Gates3DNoise, F, x, u)
    F .= PO.evaluate(model, x, u)
    return nothing
end

PO.state_dim(::CRTBP) = 6
PO.control_dim(::CRTBP) = 3
PO.state_dim(::CRTBPRangeAndRangeRate) = 6
PO.output_dim(::CRTBPRangeAndRangeRate) = 2
PO.state_dim(::CRTBPRangeAndRangeRateNoise) = 6
PO.output_dim(::CRTBPRangeAndRangeRateNoise) = 2
PO.state_dim(::Gates3DNoise) = 6
PO.control_dim(::Gates3DNoise) = 3
PO.output_dim(::Gates3DNoise) = 3
