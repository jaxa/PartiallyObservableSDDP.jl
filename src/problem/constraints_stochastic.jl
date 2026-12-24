"""
    StochasticControlNorm(Tmax; probability, smoothing=1e-8, n, m)

Chance constraint on the control magnitude,
```math
\\sqrt{||u||^2 + \\epsilon} + \\alpha \\sqrt{\\mathrm{tr}(K P K') + \\epsilon} \\le T_{max},
```
with `smoothing` ``\\epsilon`` and ``\\alpha = \\sqrt{\\chi^2_m{}^{-1}(probability)}``.
Without `n` and `m` the dimensions are filled in by `Problem`; see
`DeferredDimensions`.
"""
struct StochasticControlNorm{T} <: StageConstraint
    n::Int
    m::Int
    prob::T
    eps::T
    Tmax::T
    alpha::T                 # sqrt(chi2inv(prob, m))

    # workspaces (no allocation in evaluate!/jacobian!/jacobian_derivative!)
    KP ::Matrix{T}       # m×n, stores K*P
    vKK::Vector{T}       # length n^2, stores vec(K'K)
    vKP::Vector{T}       # length m*n, stores vec(KP)
end

StochasticControlNorm(Tmax::Real; probability::Real, smoothing::Real=1e-8, n=nothing, m=nothing) =
    _with_dimensions((n, m) -> _stochastic_control_norm(n, m, probability, smoothing, Tmax), n, m)

function _stochastic_control_norm(n::Int, m::Int, prob::Real, eps::Real, Tmax::Real)
    T  = promote_type(typeof(prob), typeof(eps), typeof(Tmax))
    alpha_ = sqrt(chi2inv(prob, m))
    KP  = zeros(T, m, n)
    vKK = zeros(T, n*n)
    vKP = zeros(T, m*n)
    return StochasticControlNorm{T}(n, m, T(prob), T(eps), T(Tmax), T(alpha_), KP, vKK, vKP)
end

@inline state_dim(con::StochasticControlNorm)  = con.n + 2 *con.n^2
@inline control_dim(con::StochasticControlNorm) = con.m + con.n*con.m
@inline sense(::StochasticControlNorm)        = Inequality()
@inline output_dim(::StochasticControlNorm) = 1
default_diffmethod(::StochasticControlNorm) = UserDefined()
default_signature(::StochasticControlNorm)  = InPlace()

@inline function _constraints_has_estimated_state_covariance(z::ComponentKnotPoint)
    return !isempty(getstateindex(z, Val(:estimated_state_covariance)))
end

# `getcontrolindex` returns an empty range for a missing component (it does
# not throw), so presence is its non-emptiness, as for the state probe above.
@inline function _constraints_has_feedback_gain(z::ComponentKnotPoint)
    return !isempty(getcontrolindex(z, Val(:feedback_gain)))
end

@inline _constraints_has_estimated_state_feedback(z::ComponentKnotPoint) =
    _constraints_has_estimated_state_covariance(z) && _constraints_has_feedback_gain(z)

@inline function _constraints_estimated_state_covariance_or_zeros(z::ComponentKnotPoint, n::Int, has_estimated_state_covariance::Bool)
    has_estimated_state_covariance && return state(z, Val(:estimated_state_covariance))
    T = promote_type(eltype(state(z)), eltype(control(z)))
    return zeros(T, n, n)
end

@inline function _constraints_feedback_gain_or_zeros(z::ComponentKnotPoint, m::Int, n::Int, has_feedback_gain::Bool)
    has_feedback_gain && return control(z, Val(:feedback_gain))
    T = promote_type(eltype(state(z)), eltype(control(z)))
    return zeros(T, m, n)
end

@inline _constraints_estimated_state_covariance_index_or_empty(z::ComponentKnotPoint, has_estimated_state_covariance::Bool) =
    has_estimated_state_covariance ? getstateindex(z, Val(:estimated_state_covariance)) : Int[]

@inline _constraints_feedback_gain_index_or_empty(z::ComponentKnotPoint, has_feedback_gain::Bool) =
    has_feedback_gain ? getcontrolindex(z, Val(:feedback_gain)) : Int[]

@inline function _stoch_ctrl_domain_penalty(F::T, floor::T) where {T}
    gamma = T(1e4)
    if F < floor
        delta = (floor - F) / floor
        pen = gamma * delta * delta
        dpen_dF = -2 * gamma * delta / floor
        d2pen_dF2 = 2 * gamma / (floor * floor)
        return pen, dpen_dF, d2pen_dF2
    end
    return zero(T), zero(T), zero(T)
end

evaluate(con::StochasticControlNorm, z::ComponentKnotPoint) = [_stochastic_control_norm_value(con, z)]

# The single constraint value (written into `c` by `evaluate!` without the
# one-element vector `evaluate` returns).
function _stochastic_control_norm_value(con::StochasticControlNorm, z::ComponentKnotPoint)
    unom = control(z, Val(:nominal))
    has_estimated_state_feedback = _constraints_has_estimated_state_feedback(z)
    P    = _constraints_estimated_state_covariance_or_zeros(z, con.n, has_estimated_state_feedback)
    K    = _constraints_feedback_gain_or_zeros(z, con.m, con.n, has_estimated_state_feedback)

    n, m = con.n, con.m
    T = eltype(unom)

    # --- 1. sqrt(‖u‖² + eps) ---
    thr2 = zero(T)
    @inbounds for i = 1:m
        thr2 += unom[i] * unom[i]
    end
    thr = sqrt(thr2 + con.eps)

    # --- 2. alpha * sqrt(tr(K P K') + eps) ---
    # alpha = sqrt(chi2inv(prob, m))
    alpha = sqrt(chi2inv(con.prob, m))

    cov_term = zero(T)
    if has_estimated_state_feedback
        eps_cov = max(con.eps, Base.eps(T))
        F = eps_cov
        @inbounds for r = 1:m, i = 1:n, j = 1:n
            F += K[r,i] * P[i,j] * K[r,j]
        end
        Fsafe = max(F, eps_cov)
        pen, _, _ = _stoch_ctrl_domain_penalty(F, eps_cov)
        cov_term = alpha * sqrt(Fsafe) + pen
    end

    return thr + cov_term - con.Tmax
end

function evaluate!(con::StochasticControlNorm, c, z::ComponentKnotPoint)
    length(c) == 1 || throw(DimensionMismatch("the constraint has one value; got a vector of length $(length(c))"))
    c[1] = _stochastic_control_norm_value(con, z)
    return c
end

function jacobian!(con::StochasticControlNorm, J, c, z::ComponentKnotPoint)
    n, m, eps_reg = con.n, con.m, con.eps
    J .= 0.0

    x      = state(z)
    nx_all = length(x)

    has_estimated_state_feedback = _constraints_has_estimated_state_feedback(z)
    P = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_feedback)     # n×n
    u = control(z, Val(:nominal))   # m
    K = _constraints_feedback_gain_or_zeros(z, m, n, has_estimated_state_feedback)   # m×n

    idx_unom      = getcontrolindex(z, Val(:nominal))
    idx_estimated_state_covariance = _constraints_estimated_state_covariance_index_or_empty(z, has_estimated_state_feedback)
    idx_feedback_gain = _constraints_feedback_gain_index_or_empty(z, has_estimated_state_feedback)

    T = eltype(u)

    # --- sqrt(norm(u)^2 + eps)
    thrust2 = zero(T)
    @inbounds for i = 1:m
        thrust2 += u[i]*u[i]
    end
    thrust_mag = sqrt(thrust2 + eps_reg)

    @inbounds for (loc_i, gi) in enumerate(idx_unom)
        J[1, nx_all + gi] = u[loc_i] / thrust_mag
    end

    if has_estimated_state_feedback
        alpha = con.alpha
        eps_cov = max(eps_reg, Base.eps(T))
        F = eps_cov
        @inbounds for r = 1:m, i = 1:n, j = 1:n
            F += K[r,i] * P[i,j] * K[r,j]
        end
        Fsafe = max(F, eps_cov)
        s = sqrt(Fsafe)
        _, dpen_dF, _ = _stoch_ctrl_domain_penalty(F, eps_cov)
        f1 = alpha / (2*s) + dpen_dF

        kidx = 1
        @inbounds for col = 1:n
            for row = 1:n
                val = zero(T)
                for r = 1:m
                    val += K[r,row] * K[r,col]
                end
                J[1, idx_estimated_state_covariance[kidx]] = f1 * val
                kidx += 1
            end
        end

        KP = con.KP
        @inbounds for r = 1:m, c_ = 1:n
            s_ij = zero(T)
            for k = 1:n
                s_ij += K[r,k] * P[k,c_]
            end
            KP[r,c_] = s_ij
        end

        kidx = 1
        @inbounds for c_ = 1:n
            for r = 1:m
                J[1, nx_all + idx_feedback_gain[kidx]] = (2*f1) * KP[r,c_]
                kidx += 1
            end
        end
    end

    return nothing
end

function jacobian_derivative!(con::StochasticControlNorm, H, b, y, z::ComponentKnotPoint)
    n, m, eps_reg = con.n, con.m, con.eps
    H .= 0.0

    x      = state(z)
    nx_all = length(x)

    has_estimated_state_feedback = _constraints_has_estimated_state_feedback(z)
    P = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_feedback)     # n×n
    u = control(z, Val(:nominal))   # m
    K = _constraints_feedback_gain_or_zeros(z, m, n, has_estimated_state_feedback)   # m×n

    idx_unom      = getcontrolindex(z, Val(:nominal))
    idx_estimated_state_covariance = _constraints_estimated_state_covariance_index_or_empty(z, has_estimated_state_feedback)   # n^2
    idx_feedback_gain = _constraints_feedback_gain_index_or_empty(z, has_estimated_state_feedback)  # m*n

    T = eltype(u)

    # ========= thrust =========
    thrust2 = zero(T)
    @inbounds for i = 1:m
        thrust2 += u[i]*u[i]
    end
    thrust_mag = sqrt(thrust2 + eps_reg)
    inv_t  = one(T) / thrust_mag
    inv_t3 = one(T) / (thrust_mag^3)

    # I/thrust_mag
    @inbounds for a = 1:m
        ia = nx_all + idx_unom[a]
        H[1, ia, ia] += inv_t
    end
    # -u u' / thrust_mag^3
    @inbounds for a = 1:m, b = 1:m
        ia = nx_all + idx_unom[a]
        ib = nx_all + idx_unom[b]
        H[1, ia, ib] -= u[a]*u[b]*inv_t3
    end

    if has_estimated_state_feedback
        alpha = con.alpha
        eps_cov = max(eps_reg, Base.eps(T))
        F = eps_cov
        @inbounds for r = 1:m, i = 1:n, j = 1:n
            F += K[r,i] * P[i,j] * K[r,j]
        end
        Fsafe = max(F, eps_cov)
        s     = sqrt(Fsafe)
        _, dpen_dF, d2pen_dF2 = _stoch_ctrl_domain_penalty(F, eps_cov)
        inv_s = one(T)/s
        inv_s3 = one(T)/(s*s*s)
        f1 = alpha * (one(T)/2) * inv_s + dpen_dF
        f2 = -alpha * (one(T)/4) * inv_s3 + d2pen_dF2

        KP  = con.KP
        vKK = con.vKK
        vKP = con.vKP

        kidx = 1
        @inbounds for col = 1:n
            for row = 1:n
                val = zero(T)
                for r = 1:m
                    val += K[r,row] * K[r,col]
                end
                vKK[kidx] = val
                kidx += 1
            end
        end

        kidx = 1
        @inbounds for c_ = 1:n
            for r = 1:m
                val = zero(T)
                for k = 1:n
                    val += K[r,k] * P[k,c_]
                end
                KP[r,c_]   = val
                vKP[kidx]  = val
                kidx      += 1
            end
        end

        n2 = n*n
        mn = m*n
        coef_pp = f2
        @inbounds for p = 1:n2
            ip = idx_estimated_state_covariance[p]
            v_p = vKK[p]
            for q = 1:n2
                iq = idx_estimated_state_covariance[q]
                H[1, ip, iq] += coef_pp * v_p * vKK[q]
            end
        end

        coef_pk1 = f1
        coef_pk2 = 2 * f2
        @inbounds for p = 1:n2
            ip_abs = idx_estimated_state_covariance[p]
            i = (p - 1) % n + 1
            j = div(p - 1, n) + 1
            G_ij = vKK[p]
            for k1 = 1:mn
                g1 = nx_all + idx_feedback_gain[k1]
                r = (k1 - 1) % m + 1
                c_ = div(k1 - 1, m) + 1
                term1 = zero(T)
                if c_ == i
                    term1 += K[r, j]
                end
                if c_ == j
                    term1 += K[r, i]
                end
                term1 *= coef_pk1
                term2 = coef_pk2 * G_ij * vKP[k1]
                val = term1 + term2
                if val != 0
                    H[1, ip_abs, g1] += val
                    H[1, g1,   ip_abs] += val
                end
            end
        end

        coef_kk1 = 2 * f1
        coef_kk2 = 4 * f2
        @inbounds for k1 = 1:mn
            g1 = nx_all + idx_feedback_gain[k1]
            r1 = (k1 - 1) % m + 1
            c1 = div(k1 - 1, m) + 1
            KP1 = vKP[k1]
            for k2 = 1:mn
                g2 = nx_all + idx_feedback_gain[k2]
                r2 = (k2 - 1) % m + 1
                c2 = div(k2 - 1, m) + 1
                term1 = (r1 == r2) ? coef_kk1 * P[c1, c2] : zero(T)
                term2 = coef_kk2 * KP1 * vKP[k2]
                val   = term1 + term2
                if val != 0
                    H[1, g1, g2] += val
                end
            end
        end
    end

    return nothing
end

# Constraint:
#   c = log( (tr(Q^p) + eps_log) / n ) / p <= 0
# where
#   P = Phat + Ptil,
#   Q = A * P * A' with A = inv(L), Pf = L * L',
#   p ∈ {1,4,8,16,32}.
#
# Notes:
# - Pf must be SPD (for Pf^{-1/2}).
# - eps_log avoids log(0) if tr(Q^p) happens to be extremely small.

mutable struct LogSchattenMaxApprox{T} <: StageConstraint
    n::Int
    m::Int
    p::Int
    eps_log::T

    # Pf^{-1/2} via Cholesky Pf = L*L' -> A = inv(L)
    A::Matrix{T}       # n×n, A = Pf^{-1/2}
    AtA::Matrix{T}     # n×n, AtA = A' * A = Pf^{-1}

    # workspaces
    Psum::Matrix{T}    # n×n
    tmp::Matrix{T}     # n×n
    Q::Matrix{T}       # n×n
    Qpow::Matrix{T}    # n×n (current Q^k)
    Qtmp::Matrix{T}    # n×n (for multiply)
    Grad::Matrix{T}    # n×n, stores ∂(tr(Q^p))/∂P = p*A'Q^{p-1}A

    # M[k] = A' * Q^k * A for k=1..(p-2) (M_0 is AtA)
    M::Vector{Matrix{T}}  # length 32 is enough for p=32
end

@inline function _check_p_smoothlog(p::Int)
    (p == 1 || p == 4 || p == 8 || p == 16 || p == 32) || error("p must be one of 1, 4, 8, 16, 32. Got $p.")
    return nothing
end

"""
    LogSchattenMaxApprox(Pf; order, epsPf=0, eps_log=1e-30, n, m)

Smooth approximation of the terminal bound ``P + \\Sigma \\preceq P_f`` on the true-state
covariance, the sum of the estimated-state covariance ``P`` and the estimation-error
covariance ``\\Sigma``. With ``Q = L^{-1} (P + \\Sigma) L^{-T}``, where ``P_f = L L^T``, the
constraint is
```math
\\frac{1}{p} \\log\\left(\\frac{\\mathrm{tr}(Q^p) + \\epsilon}{n}\\right) \\le 0,
```
with `order` ``p`` in {1, 4, 8, 16, 32} and ``\\epsilon`` = `eps_log`; `epsPf` is added
to the diagonal of ``P_f`` before its Cholesky factor is computed.

The constraint bounds the normalized Schatten-``p`` mean of the eigenvalues of ``Q``, not
the largest one: it allows ``\\lambda_{\\max}(Q)`` up to ``n^{1/p}`` (1.19 for ``n = 4``,
``p = 8``), so it does not guarantee ``P + \\Sigma \\preceq P_f``. Check
``\\lambda_{\\max}(Q)`` of the solution where the exact bound matters.

Without `n` and `m` the dimensions are filled in by `Problem`; see
`DeferredDimensions`.
"""
LogSchattenMaxApprox(Pf::AbstractMatrix; order::Int, n=nothing, m=nothing, kwargs...) =
    _with_dimensions((n, m) -> _LogSchattenMaxApprox_sized(n, m, Pf, order; kwargs...), n, m)

function _LogSchattenMaxApprox_sized(n::Int, m::Int, Pf::AbstractMatrix, p::Int;
                              epsPf::Real=0.0, eps_log::Real=1e-30)
    _check_p_smoothlog(p)
    @assert size(Pf,1) == n && size(Pf,2) == n

    T = promote_type(eltype(Pf), typeof(epsPf), typeof(eps_log))

    Pf_reg = Matrix{T}(Pf)
    if epsPf != 0
        @inbounds for i in 1:n
            Pf_reg[i,i] += T(epsPf)
        end
    end

    F = cholesky(Symmetric(Pf_reg, :L); check=true)
    L = F.L

    # A = inv(L) via solve L*A = I
    A = zeros(T, n, n)
    @inbounds for i in 1:n
        A[i,i] = one(T)
    end
    ldiv!(LowerTriangular(L), A)

    AtA = transpose(A) * A  # allocated once, at construction

    M = [zeros(T, n, n) for _ in 1:32]

    return LogSchattenMaxApprox{T}(
        n, m, p, T(eps_log),
        A, AtA,
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, n, n),
        M
    )
end

@inline state_dim(con::LogSchattenMaxApprox)       = con.n + 2*con.n^2
@inline control_dim(con::LogSchattenMaxApprox)     = con.m + con.n*con.m
@inline sense(::LogSchattenMaxApprox)              = Inequality()
@inline output_dim(::LogSchattenMaxApprox)      = 1
default_diffmethod(::LogSchattenMaxApprox)      = UserDefined()
default_signature(::LogSchattenMaxApprox)       = InPlace()

# ---- internal: build Psum and Q ----
@inline function _build_Psum_Q!(con::LogSchattenMaxApprox, Phat, Ptil)
    n = con.n
    Psum = con.Psum
    @inbounds for j in 1:n, i in 1:n
        Psum[i,j] = Phat[i,j] + Ptil[i,j]
    end

    # Q = A * Psum * A'
    A = con.A
    mul!(con.tmp, A, Psum)                 # tmp = A*Psum
    mul!(con.Q, con.tmp, transpose(A))     # Q   = tmp*A'
    return nothing
end

@inline function _trace_Qp!(con::LogSchattenMaxApprox)
    n = con.n
    p = con.p

    Q    = con.Q
    Qpow = con.Qpow
    Qtmp = con.Qtmp

    # Qpow = Q
    copyto!(Qpow, Q)

    # sequentially build Q^p
    @inbounds for _k in 2:p
        mul!(Qtmp, Qpow, Q)
        Qpow, Qtmp = Qtmp, Qpow
    end

    t = zero(eltype(Qpow))
    @inbounds for i in 1:n
        t += Qpow[i,i]
    end
    return t
end

# ---------------- evaluate ----------------
function evaluate!(con::LogSchattenMaxApprox, c, z::ComponentKnotPoint)
    has_estimated_state_covariance = _constraints_has_estimated_state_covariance(z)
    Phat = _constraints_estimated_state_covariance_or_zeros(z, con.n, has_estimated_state_covariance)
    Ptil = state(z, Val(:error_covariance))

    _build_Psum_Q!(con, Phat, Ptil)

    t = _trace_Qp!(con)
    denom = oftype(t, con.n)
    c[1] = log((t + con.eps_log) / denom) / con.p
    return nothing
end

# ---------------- jacobian ----------------
# For t = tr(Q^p): ∂t/∂P = p * A' Q^{p-1} A
# For c = log((t+eps)/n) / p: ∂c/∂P = (1/(p*(t+eps))) * ∂t/∂P
function jacobian!(con::LogSchattenMaxApprox, J, c, z::ComponentKnotPoint)
    fill!(J, 0.0)

    n = con.n
    p = con.p

    has_estimated_state_covariance = _constraints_has_estimated_state_covariance(z)
    Phat = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_covariance)
    Ptil = state(z, Val(:error_covariance))
    idx_hat = _constraints_estimated_state_covariance_index_or_empty(z, has_estimated_state_covariance)        # n^2
    idx_til = getstateindex(z, Val(:error_covariance))    # n^2

    _build_Psum_Q!(con, Phat, Ptil)

    # compute t = tr(Q^p)
    t = _trace_Qp!(con)
    inv_teps = inv(t + con.eps_log)

    A = con.A
    Grad = con.Grad

    # Grad = p * A' * Q^{p-1} * A
    if p == 1
        copyto!(Grad, con.AtA)             # Q^0 = I
    else
        Q    = con.Q
        Qpow = con.Qpow
        Qtmp = con.Qtmp
        copyto!(Qpow, Q)
        @inbounds for _k in 2:(p-1)
            mul!(Qtmp, Qpow, Q)
            Qpow, Qtmp = Qtmp, Qpow
        end

        mul!(con.tmp, Qpow, A)                 # tmp  = Q^{p-1} * A
        mul!(Grad, transpose(A), con.tmp)      # Grad = A' * tmp
    end

    coef = oftype(Grad[1,1], p) * inv_teps

    @inbounds for col in 1:n
        for row in 1:n
            k = (col-1)*n + row
            val = coef * Grad[row, col]
            if has_estimated_state_covariance
                J[1, idx_hat[k]] = val
            end
            J[1, idx_til[k]] = val
        end
    end

    J .*= 1.0./con.p

    return nothing
end

# ---------------- Hessian ----------------
# c = log(t+eps) - log(n)
# hessian_c = (1/(t+eps)) ∇²t - (1/(t+eps)^2) (∇t)(∇t)'
#
# For t = tr(Q^p):
# ∂²t/∂P_{ij}∂P_{rs} = p * Σ_{k=0}^{p-2} M_{p-2-k}[j,r] * M_k[s,i]
# where M_k = A' Q^k A, M_0 = A'A = AtA.
function jacobian_derivative!(con::LogSchattenMaxApprox, H, b, y, z::ComponentKnotPoint)
    fill!(H, 0.0)

    n = con.n
    p = con.p

    has_estimated_state_covariance = _constraints_has_estimated_state_covariance(z)
    Phat = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_covariance)
    Ptil = state(z, Val(:error_covariance))
    idx_hat = _constraints_estimated_state_covariance_index_or_empty(z, has_estimated_state_covariance)        # n^2
    idx_til = getstateindex(z, Val(:error_covariance))    # n^2

    _build_Psum_Q!(con, Phat, Ptil)

    A   = con.A
    AtA = con.AtA
    Q   = con.Q

    # t = tr(Q^p)
    t = _trace_Qp!(con)
    teps = t + con.eps_log
    inv_teps  = inv(teps)
    inv_teps2 = inv_teps * inv_teps

    # g_t wrt P is Grad = p * A' Q^{p-1} A (reuse con.Grad)
    if p == 1
        copyto!(con.Grad, AtA)              # Q^0 = I
    else
        # compute Q^{p-1} again (cheap for small n)
        Qpow = con.Qpow
        Qtmp = con.Qtmp
        copyto!(Qpow, Q)
        @inbounds for _k in 2:(p-1)
            mul!(Qtmp, Qpow, Q)
            Qpow, Qtmp = Qtmp, Qpow
        end
        mul!(con.tmp, Qpow, A)
        mul!(con.Grad, transpose(A), con.tmp)
    end
    Grad = con.Grad
    scale_grad = oftype(Grad[1,1], p)
    @inbounds for j in 1:n, i in 1:n
        Grad[i,j] *= scale_grad
    end

    # Build M_k = A' Q^k A for k=1..(p-2)
    if p >= 4
        copyto!(con.Qpow, Q)     # Q^1
        Qpow = con.Qpow
        Qtmp = con.Qtmp

        # M_1
        mul!(con.tmp, Qpow, A)
        mul!(con.M[1], transpose(A), con.tmp)

        @inbounds for k in 2:(p-2)
            mul!(Qtmp, Qpow, Q)  # Q^k
            Qpow, Qtmp = Qtmp, Qpow
            mul!(con.tmp, Qpow, A)
            mul!(con.M[k], transpose(A), con.tmp)
        end
    end

    @inline function Mget(k::Int, r::Int, c::Int)
        if k == 0
            return AtA[r,c]
        else
            return con.M[k][r,c]
        end
    end

    # Fill four blocks (hat-hat, til-til, hat-til, til-hat)
    # Each uses: inv_teps * H_t - inv_teps2 * (g_t ⊗ g_t)
    @inbounds for col1 in 1:n
        for row1 in 1:n
            k1  = (col1-1)*n + row1
            i1T = idx_til[k1]
            i1H = has_estimated_state_covariance ? idx_hat[k1] : 0
            g1  = Grad[row1, col1]   # ∂t/∂P_{row1,col1}

            for col2 in 1:n
                for row2 in 1:n
                    k2  = (col2-1)*n + row2
                    i2T = idx_til[k2]
                    i2H = has_estimated_state_covariance ? idx_hat[k2] : 0
                    g2  = Grad[row2, col2]

                    # H_t entry for t = tr(Q^p)
                    ssum = zero(eltype(AtA))
                    @inbounds for kk in 0:(p-2)
                        # (i,j)=(row1,col1), (r,s)=(row2,col2)
                        ssum += Mget(p-2-kk, col1, row2) * Mget(kk, col2, row1)
                    end
                    Ht = oftype(ssum, p) * ssum

                    v = inv_teps * Ht - inv_teps2 * (g1 * g2)

                    if has_estimated_state_covariance
                        H[1, i1H, i2H] += v
                    end
                    H[1, i1T, i2T] += v
                    if has_estimated_state_covariance
                        H[1, i1H, i2T] += v
                        H[1, i1T, i2H] += v
                    end
                end
            end
        end
    end

    H .*= 1.0./con.p

    return nothing
end

"""
    LinearStateChanceConstraint(alpha, beta; probability, n, m)

Chance constraint ``\\Pr(\\alpha^T x \\le \\beta) \\ge`` `probability` on a linear
function of the true state, imposed as
```math
q \\sqrt{\\alpha^T (P + \\Sigma) \\alpha} + \\alpha^T \\bar{x} - \\beta \\le 0,
```
where ``q`` is the `probability` quantile of the standard normal distribution.
Without `n` and `m` the dimensions are filled in by `Problem`; see
`DeferredDimensions`.
"""
struct LinearStateChanceConstraint{T,VT} <: StageConstraint
    n::Int
    m::Int
    prob::T
    alpha::VT        # length n
    beta::T
    q::T         # quantile(N(0,1), prob)
    vAA::Vector{T}  # workspace for vec(alpha*alpha'), length n^2
end

LinearStateChanceConstraint(alpha::AbstractVector, beta::Real; probability::Real, n=nothing, m=nothing) =
    _with_dimensions((n, m) -> _LinearStateChanceConstraint_sized(n, m, probability, alpha, beta), n, m)

function _LinearStateChanceConstraint_sized(n::Int, m::Int,
                                     prob::Real,
                                     alpha::AbstractVector,
                                     beta::Real)
    @assert length(alpha) == n
    T = promote_type(typeof(prob), eltype(alpha), typeof(beta))

    dist = Distributions.Normal(zero(T), one(T))
    q    = Distributions.quantile(dist, prob)

    vAA = zeros(T, n*n)
    return LinearStateChanceConstraint{T,typeof(alpha)}(
        n, m, T(prob), alpha, T(beta), T(q), vAA
    )
end

@inline output_dim(::LinearStateChanceConstraint) = 1
@inline state_dim(con::LinearStateChanceConstraint) = con.n + 2*con.n^2
@inline control_dim(con::LinearStateChanceConstraint) = con.m + con.n*con.m
@inline sense(::LinearStateChanceConstraint) = Inequality()
default_diffmethod(::LinearStateChanceConstraint) = UserDefined()
default_signature(::LinearStateChanceConstraint)  = InPlace()

function evaluate(con::LinearStateChanceConstraint, z::ComponentKnotPoint)
    n = con.n
    alpha = con.alpha

    xnom = state(z, Val(:nominal))      # length n
    Sigma    = state(z, Val(:error_covariance))     # n×n
    has_estimated_state_covariance = _constraints_has_estimated_state_covariance(z)
    P    = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_covariance)      # n×n

    T = eltype(xnom)

    # --- αᵀ x_nom ---
    dot_ax = zero(T)
    @inbounds for i = 1:n
        dot_ax += alpha[i] * xnom[i]
    end

    # --- S = αᵀ (P+Sigma) alpha ---
    S = zero(T)
    @inbounds for j = 1:n
        for i = 1:n
            S += (P[i,j] + Sigma[i,j]) * (alpha[i] * alpha[j])
        end
    end

    if S <= zero(T)
        return T(1e20)
    end

    r = sqrt(S)
    return con.q * r + dot_ax - con.beta
end

function evaluate!(con::LinearStateChanceConstraint, c, z::ComponentKnotPoint)
    c .= evaluate(con, z)
end

function jacobian!(con::LinearStateChanceConstraint, J, c, z::ComponentKnotPoint)
    n = con.n
    alpha = con.alpha
    q = con.q

    xnom = state(z, Val(:nominal))
    Sigma    = state(z, Val(:error_covariance))
    has_estimated_state_covariance = _constraints_has_estimated_state_covariance(z)
    P    = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_covariance)

    idx_x_nom = getstateindex(z, Val(:nominal))
    idx_Sigma     = getstateindex(z, Val(:error_covariance))
    idx_P     = _constraints_estimated_state_covariance_index_or_empty(z, has_estimated_state_covariance)

    T = eltype(xnom)

    J .= 0.0

    # ---- S = αᵀ (P+Sigma) alpha ----
    S = zero(T)
    @inbounds for j = 1:n
        for i = 1:n
            S += (P[i,j] + Sigma[i,j]) * (alpha[i] * alpha[j])
        end
    end

    if S <= zero(T)
        return
    end

    r    = sqrt(S)
    coef = q / (2r)

    # --- ∂c/∂x_nom = alpha ---
    @inbounds for i = 1:n
        gi = idx_x_nom[i]
        J[1, gi] = alpha[i]
    end

    # --- vAA = vec(ααᵀ) ---
    vAA = con.vAA
    k = 1
    @inbounds for j = 1:n
        for i = 1:n
            vAA[k] = alpha[i] * alpha[j]
            k += 1
        end
    end

    @inbounds for k = 1:n^2
        J[1, idx_Sigma[k]] = coef * vAA[k]
        if has_estimated_state_covariance
            J[1, idx_P[k]] = coef * vAA[k]
        end
    end

end

function jacobian_derivative!(con::LinearStateChanceConstraint, H, b, y, z::ComponentKnotPoint)
    n = con.n
    alpha = con.alpha
    q = con.q

    xnom = state(z, Val(:nominal))
    Sigma    = state(z, Val(:error_covariance))
    has_estimated_state_covariance = _constraints_has_estimated_state_covariance(z)
    P    = _constraints_estimated_state_covariance_or_zeros(z, n, has_estimated_state_covariance)

    idx_x_nom = getstateindex(z, Val(:nominal))
    idx_Sigma     = getstateindex(z, Val(:error_covariance))
    idx_P     = _constraints_estimated_state_covariance_index_or_empty(z, has_estimated_state_covariance)

    T = eltype(xnom)

    H .= 0.0

    # ---- S = αᵀ (P+Sigma) alpha ----
    S = zero(T)
    @inbounds for j = 1:n
        for i = 1:n
            S += (P[i,j] + Sigma[i,j]) * (alpha[i] * alpha[j])
        end
    end

    if S <= zero(T)
        return
    end

    r    = sqrt(S)
    r3   = r*r*r
    coef = -q / (4*r3)

    # --- vAA = vec(ααᵀ) ---
    vAA = con.vAA
    k = 1
    @inbounds for j = 1:n
        for i = 1:n
            vAA[k] = alpha[i] * alpha[j]
            k += 1
        end
    end

    # --- 4 blocks (ΣΣ, ΣP, PΣ, PP)  ---
    @inbounds for a = 1:n^2
        iaSigma = idx_Sigma[a]
        iaP = has_estimated_state_covariance ? idx_P[a] : 0
        va  = vAA[a]
        for b = 1:n^2
            ibSigma = idx_Sigma[b]
            ibP = has_estimated_state_covariance ? idx_P[b] : 0
            vb  = vAA[b]
            val = coef * va * vb

            H[1, iaSigma, ibSigma] += val   # Sigma-Sigma
            if has_estimated_state_covariance
                H[1, iaSigma, ibP] += val   # Sigma-P
                H[1, iaP, ibSigma] += val   # P-Sigma
                H[1, iaP, ibP] += val   # P-P
            end
        end
    end
end
