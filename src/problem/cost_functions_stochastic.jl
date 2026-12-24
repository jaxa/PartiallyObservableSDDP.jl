"""
    StochasticMinimumFuelCost(; smoothing=1e-8, gain_weight=0, error_covariance_weight=0,
        estimated_covariance_weight=0, n, m)

Minimum-fuel cost of a belief knot point,
```math
\\sqrt{||u||^2 + \\epsilon} + w_K \\mathrm{tr}(K P K') + w_\\Sigma \\mathrm{tr}(\\Sigma) + w_P \\mathrm{tr}(P)
```
with `smoothing` ``\\epsilon``, `gain_weight` ``w_K``, `error_covariance_weight`
``w_\\Sigma`` and `estimated_covariance_weight` ``w_P``.

Without `n` and `m` the dimensions are filled in by `Problem`; see
`DeferredDimensions`.
"""
struct StochasticMinimumFuelCost{n,m,T,TA<:AbstractMatrix{T},TV<:AbstractVector{T}} <: CostFunction
    eps::T
    w1::T
    w2::T
    w3::T
    KP::TA    # m x n
    KK::TA    # n x n
    KPK::TA   # m x m
    vecIn::TV # length n^2, vec(I_n)
    vecIm::TV # length m^2, vec(I_m)
end

function StochasticMinimumFuelCost(; smoothing=1e-8, gain_weight=0.0, error_covariance_weight=0.0,
        estimated_covariance_weight=0.0, n=nothing, m=nothing)
    T = float(promote_type(typeof(smoothing), typeof(gain_weight), typeof(error_covariance_weight),
        typeof(estimated_covariance_weight)))
    return _with_dimensions(n, m) do n, m
        KP   = zeros(T, m, n)
        KK   = zeros(T, n, n)
        KPK  = zeros(T, m, m)
        vecIn = vec(Matrix{T}(I, n, n))
        vecIm = vec(Matrix{T}(I, m, m))
        StochasticMinimumFuelCost{n,m,T,Matrix{T},Vector{T}}(
            smoothing, gain_weight, error_covariance_weight, estimated_covariance_weight,
            KP, KK, KPK,
            vecIn, vecIm,
        )
    end
end

@inline function _cost_has_estimated_state_feedback(z::ComponentKnotPoint)
    return !isempty(getstateindex(z, Val(:estimated_state_covariance))) &&
           !isempty(getcontrolindex(z, Val(:feedback_gain)))
end

@inline function _cost_estimated_state_covariance_or_zeros(z::ComponentKnotPoint, n::Int, has_estimated_state_feedback::Bool)
    has_estimated_state_feedback && return state(z, Val(:estimated_state_covariance))
    T = promote_type(eltype(state(z)), eltype(control(z)))
    return zeros(T, n, n)
end

@inline function _cost_feedback_gain_or_zeros(z::ComponentKnotPoint, m::Int, n::Int, has_estimated_state_feedback::Bool)
    has_estimated_state_feedback && return control(z, Val(:feedback_gain))
    T = promote_type(eltype(state(z)), eltype(control(z)))
    return zeros(T, m, n)
end

@inline _cost_estimated_state_covariance_index_or_empty(z::ComponentKnotPoint, has_estimated_state_feedback::Bool) =
    has_estimated_state_feedback ? getstateindex(z, Val(:estimated_state_covariance)) : Int[]

@inline _cost_feedback_gain_index_or_empty(z::ComponentKnotPoint, has_estimated_state_feedback::Bool) =
    has_estimated_state_feedback ? getcontrolindex(z, Val(:feedback_gain)) : Int[]

function evaluate(cost::StochasticMinimumFuelCost{n,m,T}, z::ComponentKnotPoint) where {n,m,T}
    un = control(z, Val(:nominal))
    P_err = state(z, Val(:error_covariance))
    has_estimated_state_feedback = _cost_has_estimated_state_feedback(z)
    P = _cost_estimated_state_covariance_or_zeros(z, n, has_estimated_state_feedback)
    K = _cost_feedback_gain_or_zeros(z, m, n, has_estimated_state_feedback)

    mul!(cost.KP, K, P)
    mul!(cost.KPK, cost.KP, K')

    s = zero(eltype(un))
    @inbounds @simd for i in eachindex(un)
        s = muladd(un[i], un[i], s)
    end
    Jn = sqrt(s + cost.eps)

    Js = cost.w2 * tr(P_err)
    if has_estimated_state_feedback
        Js += cost.w1 * tr(cost.KPK) + cost.w3 * tr(P)
    end

    return timestep(z) * (Jn + Js)
end

function gradient!(cost::StochasticMinimumFuelCost{n,m,T}, grad, z::ComponentKnotPoint) where {n,m,T}
    eps = cost.eps
    fill!(grad, zero(eltype(grad)))

    un = control(z, Val(:nominal))
    has_estimated_state_feedback = _cost_has_estimated_state_feedback(z)
    P = _cost_estimated_state_covariance_or_zeros(z, n, has_estimated_state_feedback)
    K = _cost_feedback_gain_or_zeros(z, m, n, has_estimated_state_feedback)

    nx_all            = length(state(z))
    idx_error_covariance = getstateindex(z, Val(:error_covariance))
    idx_estimated_state_covariance     = _cost_estimated_state_covariance_index_or_empty(z, has_estimated_state_feedback)
    idx_unom          = getcontrolindex(z, Val(:nominal))
    idx_feedback_gain     = _cost_feedback_gain_index_or_empty(z, has_estimated_state_feedback)

    s = zero(eltype(un))
    @inbounds @simd for i in eachindex(un)
        s = muladd(un[i], un[i], s)
    end
    thrust_mag = sqrt(s + eps)
    inv_thrust = inv(thrust_mag)

    @inbounds @simd for k in eachindex(idx_unom)
        ui   = idx_unom[k]
        gidx = nx_all + ui
        grad[gidx] = un[k] * inv_thrust
    end

    @inbounds @simd for p in eachindex(idx_error_covariance)
        grad[idx_error_covariance[p]] += cost.w2 * cost.vecIn[p]
    end

    if has_estimated_state_feedback
        mul!(cost.KK, K', K, cost.w1, 0.0)

        @inbounds @simd for p in eachindex(idx_estimated_state_covariance)
            grad[idx_estimated_state_covariance[p]]  = cost.KK[p]
            grad[idx_estimated_state_covariance[p]] += cost.w3 * cost.vecIn[p]
        end

        mul!(cost.KP, K, P, cost.w1 * 2, 0.0)
        @inbounds @simd for k in eachindex(idx_feedback_gain)
            gidx = nx_all + idx_feedback_gain[k]
            grad[gidx] = cost.KP[k]
        end
    end

    grad .*= timestep(z)
    return nothing
end

function hessian!(cost::StochasticMinimumFuelCost{n,m,T}, hess, z::ComponentKnotPoint) where {n,m,T}
    eps = cost.eps
    fill!(hess, zero(eltype(hess)))

    un = control(z, Val(:nominal))
    has_estimated_state_feedback = _cost_has_estimated_state_feedback(z)
    P = _cost_estimated_state_covariance_or_zeros(z, n, has_estimated_state_feedback)
    K = _cost_feedback_gain_or_zeros(z, m, n, has_estimated_state_feedback)

    nx_all        = length(state(z))
    idx_unom      = getcontrolindex(z, Val(:nominal))
    idx_estimated_state_covariance = _cost_estimated_state_covariance_index_or_empty(z, has_estimated_state_feedback)
    idx_feedback_gain = _cost_feedback_gain_index_or_empty(z, has_estimated_state_feedback)

    s = zero(eltype(un))
    @inbounds @simd for i in eachindex(un)
        s = muladd(un[i], un[i], s)
    end
    t2     = s + eps
    t      = sqrt(t2)
    inv_t  = inv(t)
    inv_t3 = inv_t / t2

    @inbounds for a in eachindex(idx_unom)
        ia = nx_all + idx_unom[a]
        for b in eachindex(idx_unom)
            ib = nx_all + idx_unom[b]
            val = (a == b ? inv_t : zero(eltype(hess))) - un[a]*un[b]*inv_t3
            hess[ia, ib] = val
        end
    end

    if has_estimated_state_feedback
        @inbounds for i1 in 1:n
            for i2 in 1:n
                s_local = i1 + (i2 - 1) * n
                rowP    = idx_estimated_state_covariance[s_local]
                for p in 1:m
                    for q in 1:n
                        t_local = p + (q - 1) * m
                        colK    = nx_all + idx_feedback_gain[t_local]

                        val = cost.w1 * (
                            (i1 == q ? K[p, i2] : zero(eltype(hess))) +
                            (i2 == q ? K[p, i1] : zero(eltype(hess)))
                        )

                        if val != 0
                            hess[rowP, colK] += val
                            hess[colK, rowP] += val
                        end
                    end
                end
            end
        end

        @inbounds for p in 1:m
            for q in 1:n
                t1  = p + (q - 1) * m
                row = nx_all + idx_feedback_gain[t1]
                for sidx in 1:n
                    t3  = p + (sidx - 1) * m
                    col = nx_all + idx_feedback_gain[t3]
                    hess[row, col] += 2 * cost.w1 * P[q, sidx]
                end
            end
        end
    end

    hess .*= timestep(z)
    return nothing
end
