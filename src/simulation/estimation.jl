abstract type AbstractEstimator end

@inline _knotpoint(x, u, t, dt) = KnotPoint(x, u, t, dt)

function _dynamics_step(model::AbstractDiscreteMap, x, u, t, dt)
    z = _knotpoint(x, u, t, dt)
    sig = default_signature(model)
    if sig isa InPlace
        xn = zeros(eltype(x), length(x))
        discrete_dynamics!(model, xn, z)
        return xn
    end
    try
        return discrete_dynamics(model, z)
    catch err
        msg = sprint(showerror, err)
        if occursin("Detected non-constant types in an out-of-place ODE solve", msg) &&
           x isa AbstractVector && u isa AbstractVector
            xs = SVector{length(x),eltype(x)}(x)
            us = SVector{length(u),eltype(u)}(u)
            return discrete_dynamics(model, _knotpoint(xs, us, t, dt))
        end
        rethrow(err)
    end
end

function _observation_eval(obs_model::AbstractObservation, x, t)
    return evaluate(obs_model, x, t)
end

function _fd_observation_jacobian(obs_model::AbstractObservation, x::AbstractVector, t; eps=1e-6)
    x0 = Vector(x)
    y0 = Vector(_observation_eval(obs_model, x0, t))
    nx = length(x0)
    ny = length(y0)
    H = zeros(eltype(y0), ny, nx)
    for j in 1:nx
        xp = copy(x0)
        dx = eps * max(1.0, abs(x0[j]))
        xp[j] += dx
        yp = Vector(_observation_eval(obs_model, xp, t))
        @inbounds for i in 1:ny
            H[i, j] = (yp[i] - y0[i]) / dx
        end
    end
    return H
end

function _try_observation_jacobian(obs_model::AbstractObservation, x::AbstractVector, t)
    yhat = Vector(_observation_eval(obs_model, x, t))
    ny = length(yhat)
    nx = length(x)
    J = zeros(eltype(x), ny, nx)
    try
        # zero-length control is valid for StateOnly observation functions
        z = _knotpoint(x, zeros(eltype(x), 0), t, 0.0)
        jacobian!(StaticReturn(), ForwardAD(), obs_model, J, copy(yhat), z)
        return J
    catch
        return _fd_observation_jacobian(obs_model, x, t)
    end
end

"""
    EKFEstimator(prob)

Extended Kalman filter used by `run_monte_carlo` (its default `estimator`). It
holds the state estimate `x` and the error covariance `P`, which are set from
the initial sampler at the start of every trial, propagated through the stage
dynamics with the process noise covariance chosen in `MonteCarloConfig`, and
updated with every scheduled observation.
"""
mutable struct EKFEstimator{T} <: AbstractEstimator
    x::Vector{T}
    P::Matrix{T}
end

# The state and covariance are set by `initialize!` at the start of each trial.
EKFEstimator(prob::Problem) = EKFEstimator(eltype(get_initial_state(prob))[], zeros(eltype(get_initial_state(prob)), 0, 0))

function initialize!(est::EKFEstimator, x0, P0, t0)
    est.x = Vector(x0)
    est.P = Matrix(P0)
    return est
end

estimate_state(est::EKFEstimator) = est.x
error_covariance(est::EKFEstimator) = est.P

function _process_noise_cov(process_noise_model, model::AbstractDiscreteMap, x, u, t, dt;
                            process_noise_covariance::Symbol=:euler)
    if process_noise_model === nothing
        n = length(x)
        return zeros(eltype(x), n, n)
    end
    F = Matrix(evaluate(process_noise_model, x, u))
    Qk = F * F'
    if process_noise_covariance == :euler
        return dt * Qk
    else
        Ad = discrete_state_jacobian(model, x, u, t, dt)
        xnext = _dynamics_step(model, x, u, t, dt)
        Fnext = Matrix(evaluate(process_noise_model, xnext, u))
        Q = 0.5 .* (Ad * Qk * Ad' + Fnext * Fnext') .* dt
        return 0.5 .* (Q + Q')
    end
end

function predict!(est::EKFEstimator, model::AbstractDiscreteMap, u, dt, t;
                  process_noise_model=nothing, process_noise_covariance::Symbol=:euler)
    xk = est.x
    uk = Vector(u)
    xpred = Vector(_dynamics_step(model, xk, uk, t, dt))
    A = discrete_state_jacobian(model, xk, uk, t, dt)
    Q = _process_noise_cov(process_noise_model, model, xk, uk, t, dt;
                           process_noise_covariance=process_noise_covariance)

    Ppred = A * est.P * A' + Q
    est.x .= xpred
    est.P .= 0.5 .* (Ppred + Ppred')
    return est
end

function update!(est::EKFEstimator, obs_model::AbstractObservation, obs_noise_model::AbstractObservationNoise, y, t)
    yk = Vector(y)
    yhat = Vector(_observation_eval(obs_model, est.x, t))
    H = _try_observation_jacobian(obs_model, est.x, t)
    R = Matrix(evaluate(obs_noise_model, est.x, t))
    innovation = yk - yhat

    S = H * est.P * H' + R
    F = cholesky(Symmetric(S); check=false)
    if !issuccess(F)
        return est
    end

    # K = P H' S^{-1}
    K = (F \ (H * est.P'))'
    I_n = Matrix{eltype(est.P)}(I, size(est.P, 1), size(est.P, 2))
    KH = K * H
    xnew = est.x + K * innovation
    Pnew = (I_n - KH) * est.P * (I_n - KH)' + K * R * K'

    est.x .= xnew
    est.P .= 0.5 .* (Pnew + Pnew')
    return est
end

function _cholesky_psd(A::AbstractMatrix{T}; jitter0::T=T(1e-12), max_tries::Int=8) where {T}
    As = Symmetric(0.5 .* (A + A'))
    F = cholesky(As; check=false)
    if issuccess(F)
        return F, zero(T), true
    end
    jitter = jitter0
    n = size(A, 1)
    I_n = Matrix{T}(I, n, n)
    for _ in 1:max_tries
        F = cholesky(Symmetric(As + jitter .* I_n); check=false)
        if issuccess(F)
            return F, jitter, true
        end
        jitter *= T(10)
    end
    return F, jitter, false
end

