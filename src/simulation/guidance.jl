"""
    AbstractGuidance

Common interface for guidance policies used in Monte Carlo analysis.
"""
abstract type AbstractGuidance end

"""
    reset!(guidance; kwargs...)

Reset internal state of a guidance policy between Monte Carlo trials.
"""
function reset!(guidance::AbstractGuidance; kwargs...)
    return guidance
end

function _check_step(k::Integer, N::Integer)
    1 <= k <= N || throw(BoundsError("guidance step k=$k out of bounds for horizon=$N"))
    return nothing
end

function _control_list(U::AbstractVector)
    isempty(U) && return Vector{Vector{Float64}}()
    if first(U) isa AbstractVector
        return [Vector(u) for u in U]
    elseif first(U) isa Number
        return [[u] for u in U]
    else
        throw(ArgumentError("Unsupported control container type: $(typeof(U))"))
    end
end

function _state_list(X::AbstractVector)
    isempty(X) && return Vector{Vector{Float64}}()
    if first(X) isa AbstractVector
        return [Vector(x) for x in X]
    elseif first(X) isa Number
        return [[x] for x in X]
    else
        throw(ArgumentError("Unsupported state-reference container type: $(typeof(X))"))
    end
end

function _gain_list(K::AbstractVector)
    isempty(K) && return Vector{Matrix{Float64}}()
    first(K) isa AbstractMatrix || throw(ArgumentError("Gains must be a vector of matrices or a 3D array"))
    return [Matrix(Kk) for Kk in K]
end

"""
    LTVFeedbackGuidance

Affine policy around a nominal plan:
`u_k = u_nom[k] + K[k] * (x - x_ref[k])`.
"""
struct LTVFeedbackGuidance{U,K,X,B} <: AbstractGuidance
    u_nom::U
    gains::K
    x_ref::X
    bounds::B
end

function LTVFeedbackGuidance(u_nom, gains, x_ref; umin=nothing, umax=nothing)
    U = _control_list(u_nom)
    K = _gain_list(gains)
    X = _state_list(x_ref)
    N = length(U)
    length(K) == N || throw(ArgumentError("gains horizon length must match controls"))
    length(X) >= N || throw(ArgumentError("x_ref must have at least as many elements as controls"))
    bounds = if (umin === nothing) || (umax === nothing)
        nothing
    else
        (Vector(umin), Vector(umax))
    end
    return LTVFeedbackGuidance{typeof(U),typeof(K),typeof(X),typeof(bounds)}(U, K, X, bounds)
end

horizonlength(guidance::LTVFeedbackGuidance) = length(guidance.u_nom)

