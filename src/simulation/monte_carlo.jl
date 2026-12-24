using Random
using Statistics

"""
    MonteCarloConfig(; kwargs...)

Settings of `run_monte_carlo`. The defaults follow the paper's examples.

- `n_trials = 1`: number of closed-loop trials.
- `show_progress = true`: print the trial count while running.
- `guidance_state = :estimate`: state fed to the guidance policy, the EKF
  estimate (`:estimate`) or the true state (`:truth`).
- `control_update = :substep`: recompute the control at every observation
  substep (`:substep`) or once per control interval (`:stage`).
- `use_process_noise = true`: perturb the true state with process noise.
- `process_noise_covariance = :nonlinear_covariance_ode`: covariance of the
  process noise drawn over each substep. `:nonlinear_covariance_ode` integrates
  the covariance ODE along the true state (`process_noise_ode_steps` bounds the
  coarsest step); `:lyapunov_ode` integrates the linear Lyapunov ODE with the
  Jacobian frozen at the start; `:trapezoid` averages the noise intensity at both
  ends of the step; `:euler` takes `F Fᵀ dt`. The EKF prediction uses the Euler
  covariance for `:euler` and the trapezoidal one otherwise.
- `process_noise_ode_steps = 8`: number of RK4 steps of `:lyapunov_ode` and
  minimum number of adaptive steps of `:nonlinear_covariance_ode`.
- `use_measurement_noise = true`: add measurement noise to the observations.
- `store_covariance = true`: keep the EKF covariance history of every trial.
- `fail_on_nonfinite = true`: mark a trial as failed when the state, the
  estimate or the covariance becomes non-finite.
"""
Base.@kwdef struct MonteCarloConfig
    n_trials::Int = 1
    show_progress::Bool = true
    guidance_state::Symbol = :estimate   # :estimate | :truth
    control_update::Symbol = :substep     # :stage | :substep
    use_process_noise::Bool = true
    process_noise_covariance::Symbol = :nonlinear_covariance_ode   # :euler | :trapezoid | :lyapunov_ode | :nonlinear_covariance_ode
    process_noise_ode_steps::Int = 8
    use_measurement_noise::Bool = true
    store_covariance::Bool = true
    fail_on_nonfinite::Bool = true
end

struct MeasurementRecord{T}
    trial::Int
    stage::Int
    substep::Int
    source_id::Symbol
    t::T
    y_true::Vector{T}
    y_meas::Vector{T}
    y_pred::Vector{T}
    innovation::Vector{T}
end

mutable struct TrialResult{T}
    x_true::Vector{Vector{T}}
    x_est::Vector{Vector{T}}
    P_hist::Vector{Matrix{T}}
    controls::Vector{Vector{T}}
    measurements::Vector{MeasurementRecord{T}}
    status::Symbol
    message::String
end

"""
    MonteCarloResult

Outcome of `run_monte_carlo`. `terminal_errors` holds, for each successful
trial, the terminal estimation error `x_true - x_est` (not the deviation from
the target). `mean_terminal_error` is their mean and `rms_terminal_error` is
`sqrt(mean(norm(e)^2))` over the successful trials.
"""
struct MonteCarloResult{T}
    trials::Vector{TrialResult{T}}
    terminal_errors::Vector{Vector{T}}
    mean_terminal_error::Vector{T}
    rms_terminal_error::T
    success_count::Int
end

function _default_init_sampler(rng, prob::Problem, trial::Int)
    belief = _planning_model(first(get_model(prob)))
    if belief !== nothing
        z = model_knotpoint(belief, get_initial_state(prob),
            zeros(control_dim(belief)), grid_start_time(prob.epoch), 0.0)
        x0 = Vector(state(z, Val(:nominal)))
        error_cov = Matrix(state(z, Val(:error_covariance)))
        estimate_cov = Matrix(state(z, Val(:estimated_state_covariance)))
        estimate = x0 + _sample_initial_covariance(rng, estimate_cov)
        truth = estimate + _sample_initial_covariance(rng, error_cov)
        return (x_true=truth, x_est=estimate, P0=copy(error_cov))
    end
    x0 = Vector(get_initial_state(prob))
    P0 = zeros(eltype(x0), length(x0), length(x0))
    return (x_true=x0, x_est=copy(x0), P0=P0)
end

_planning_model(model::FullBeliefMap) = model
_simulation_model(model) = (belief = _planning_model(model); belief === nothing ? model : belief.model_dyn_nominal)

function _sample_initial_covariance(rng, covariance)
    factor = eigen(Symmetric(covariance))
    minimum(factor.values) >= -100eps(max(1.0, opnorm(covariance))) ||
        throw(ArgumentError("initial covariance must be positive semidefinite for sampling"))
    return factor.vectors * (sqrt.(max.(factor.values, 0)) .* randn(rng, size(covariance, 1)))
end

@inline _is_outofplace_type_mismatch(err) =
    occursin("Detected non-constant types in an out-of-place ODE solve", sprint(showerror, err))

function _integrate_lyapunov_cov(A::AbstractMatrix, FFt::AbstractMatrix, dt; steps::Int=8)
    steps >= 1 || throw(ArgumentError("process_noise_ode_steps must be >= 1"))
    n = size(A, 1)
    h = dt / steps
    Q = zeros(eltype(A), n, n)
    f(Qm) = A * Qm + Qm * A' + FFt
    for _ in 1:steps
        k1 = f(Q)
        k2 = f(Q .+ 0.5h .* k1)
        k3 = f(Q .+ 0.5h .* k2)
        k4 = f(Q .+ h .* k3)
        Q .+= (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
    end
    return 0.5 .* (Q + Q')
end

function _safe_discrete_step(model::AbstractDiscreteMap, x, u, t, dt)
    z = KnotPoint(x, u, t, dt)
    try
        return discrete_dynamics(model, z)
    catch err
        if _is_outofplace_type_mismatch(err) && x isa AbstractVector && u isa AbstractVector
            xs = SVector{length(x),eltype(x)}(x)
            us = SVector{length(u),eltype(u)}(u)
            return discrete_dynamics(model, KnotPoint(xs, us, t, dt))
        end
        rethrow(err)
    end
end

function _control_at_substep(guidance::LTVFeedbackGuidance, k::Integer, x::AbstractVector, x_ref_sub, t; kwargs...)
    _check_step(k, horizonlength(guidance))
    uk = copy(guidance.u_nom[k])
    Kk = guidance.gains[k]
    xr = x_ref_sub
    length(x) == length(xr) || throw(DimensionMismatch("state and x_ref dimensions must match"))
    size(Kk, 1) == length(uk) || throw(DimensionMismatch("gain row dimension must match control dimension"))
    size(Kk, 2) == length(xr) || throw(DimensionMismatch("gain column dimension must match state dimension"))
    uk .+= Kk * (x .- xr)

    if guidance.bounds !== nothing
        umin, umax = guidance.bounds
        length(umin) == length(uk) || throw(DimensionMismatch("umin length must match control dimension"))
        length(umax) == length(uk) || throw(DimensionMismatch("umax length must match control dimension"))
        @inbounds for i in eachindex(uk)
            uk[i] = clamp(uk[i], umin[i], umax[i])
        end
    end
    return uk
end

function _truth_process_noise_cov(
    model::AbstractDiscreteMap,
    process_noise_model,
    x,
    u,
    t,
    dt,
    config::MonteCarloConfig,
)
    process_noise_model === nothing && return zeros(eltype(x), length(x), length(x))
    F = Matrix(evaluate(process_noise_model, x, u))
    FFt = F * F'
    if config.process_noise_covariance == :euler
        return dt .* FFt
    elseif config.process_noise_covariance == :trapezoid
        # Trapezoidal discrete covariance approximation:
        # Q ≈ (Ad * FkFk' * Ad' + Fk+1Fk+1') * dt / 2
        Ad = discrete_state_jacobian(model, x, u, t, dt)
        xnext = _safe_discrete_step(model, x, u, t, dt)
        Fnext = Matrix(evaluate(process_noise_model, xnext, u))
        Q = 0.5 .* (Ad * FFt * Ad' + Fnext * Fnext') .* dt
        return 0.5 .* (Q + Q')
    elseif config.process_noise_covariance == :lyapunov_ode
        A = continuous_jacobian(model, x, u, t, dt)
        return _integrate_lyapunov_cov(A, FFt, dt; steps=config.process_noise_ode_steps)
    elseif config.process_noise_covariance == :nonlinear_covariance_ode
        return process_noise_covariance(model, process_noise_model, x, u, t, dt;
            steps=config.process_noise_ode_steps)
    else
        throw(ArgumentError("process_noise_covariance must be :euler, :trapezoid, :lyapunov_ode, or :nonlinear_covariance_ode"))
    end
end

# Measurement drawn from the trial's random number generator, so that a fixed
# `rng` seed reproduces the whole Monte Carlo run.
function _noisy_measurement(rng, model::AbstractObservation, noise::AbstractObservationNoise, x, t)
    y = Vector(evaluate(model, x, t))
    R = evaluate(noise, x, t)
    L = cholesky(Symmetric(Matrix(R))).L
    return y + L * randn(rng, eltype(y), length(y))
end

function _sample_process_noise(rng, model::AbstractDiscreteMap, process_noise_model, x, u, t, dt, config::MonteCarloConfig)
    Q = _truth_process_noise_cov(model, process_noise_model, x, u, t, dt, config)
    FQ, _, ok = _cholesky_psd(Q)
    ok || return zeros(eltype(x), length(x))
    xi = randn(rng, size(Q, 1))
    return FQ.L * xi
end

@inline _isfinite_vec(x::AbstractVector) = all(isfinite, x)
@inline _isfinite_mat(A::AbstractMatrix) = all(isfinite, A)
@inline _asvec(x::AbstractVector) = collect(x)

function _state_with_noise(xnext::AbstractVector, w::AbstractVector)
    if xnext isa Vector
        y = copy(xnext)
        y .+= w
        return y
    end
    try
        return xnext + typeof(xnext)(w)
    catch
        y = collect(xnext)
        y .+= w
        return y
    end
end

function _new_trial_result(::Type{T}, N::Int) where {T}
    return TrialResult{T}(Vector{Vector{T}}(undef, N),
                          Vector{Vector{T}}(undef, N),
                          Matrix{T}[],
                          Vector{T}[],
                          MeasurementRecord{T}[],
                          :ok,
                          "")
end

# One maneuver stage of the simulation grid: substep lengths, the observation
# availability per substep, and the partial-interval map for every substep.
# `nothing` marks a zero-length substep, which passes the state through and
# still applies its scheduled observations. Partial maps are built once per
# stage and reused by every trial, since the schedule does not depend on the
# trial.
struct _StageSimulationPlan{T}
    dts::Vector{T}
    obs_available::Matrix{Bool}
    models::Vector{Union{Nothing,AbstractDiscreteMap}}
end

function _validate_substep_lengths(dts)
    all(dt -> isfinite(dt) && dt >= zero(dt), dts) ||
        throw(ArgumentError("stage_substeps.dts must be finite and nonnegative"))
    sum(dts) > zero(eltype(dts)) ||
        throw(ArgumentError("stage_substeps.dts must have a positive total"))
    return nothing
end

function _substep_models(model::AbstractDiscreteMap, dts_sub, stage_dt)
    models = Vector{Union{Nothing,AbstractDiscreteMap}}(undef, length(dts_sub))
    elapsed = zero(stage_dt)
    for (sub, dt) in enumerate(dts_sub)
        first_fraction = clamp(elapsed / stage_dt, 0, 1)
        last_fraction = sub == length(dts_sub) ? 1.0 : clamp((elapsed + dt) / stage_dt, 0, 1)
        models[sub] = if dt == zero(dt) || last_fraction <= first_fraction
            nothing
        elseif first_fraction == 0 && last_fraction == 1
            model
        else
            restrict_transition(model, first_fraction, last_fraction)
        end
        elapsed += dt
    end
    return models
end

function _stage_simulation_plans(models, E::EpochManager, plan, sources, stage_substeps)
    nsrc = sources === nothing ? 0 : length(sources)
    stage_substeps === nothing || _validate_substep_lengths(stage_substeps.dts)
    return map(1:num_knots(E)-1) do k
        stage_dt = knot_intervals(E)[k]
        if stage_substeps === nothing
            sched_stage = stage_schedule(E, k)
            dts_sub = Vector(sched_stage.dts)
            obs_available_sub = Matrix(sched_stage.obs_available)
        else
            sched = stage_substeps
            scale = stage_dt / sum(sched.dts)
            dts_sub = Vector(sched.dts .* scale)
            obs_available_sub = Matrix(sched.obs_available)
        end
        size(obs_available_sub, 1) == length(dts_sub) || throw(DimensionMismatch(
            "stage_substeps observation rows must match the number of substeps"))
        return _StageSimulationPlan(dts_sub, Matrix{Bool}(obs_available_sub),
            _substep_models(models[k], dts_sub, stage_dt))
    end
end

"""
    run_monte_carlo(prob, guidance, config; estimator=EKFEstimator, kwargs...)

Run Monte Carlo simulation using an existing optimization `Problem`, a guidance policy,
and an estimator created per trial.

Keyword arguments:
- `estimator`: an estimator type built as `estimator(prob)` (default `EKFEstimator`), or a
  function called per trial with `(; trial, prob, rng)`; `initialize!` then sets its
  initial estimate and covariance from `init_sampler`
- `rng`: random number generator
- `init_sampler`: `(rng, prob, trial) -> (x_true, x_est, P0)` NamedTuple
- `process_noise_model`: optional `AbstractProcessNoise`
- `stage_substeps`: optional `StaticObservationSchedule` used as an
  intra-stage simulation/measurement schedule
- `observation_sources`: optional vector of observation sources used with `stage_substeps`

`config.control_update` controls intra-stage guidance evaluation. `:stage` computes the
control once at the start of each maneuver stage and reuses it for all substeps. `:substep`
recomputes the control at every substep.

Substeps evaluate partial stage intervals through `restrict_transition`, built once
per stage and reused by every trial. Input impulses therefore act once per stage, at its
start. A zero-length substep passes the state through unchanged (no propagation or
estimator prediction) and still applies the observations scheduled at that substep.
"""
function run_monte_carlo(
    prob::Problem,
    guidance::AbstractGuidance,
    config::MonteCarloConfig;
    estimator=EKFEstimator,
    rng=Random.default_rng(),
    init_sampler=_default_init_sampler,
    process_noise_model=nothing,
    stage_substeps=nothing,
    observation_sources=nothing,
)
    config.guidance_state in (:estimate, :truth) ||
        throw(ArgumentError("guidance_state must be :estimate or :truth"))
    config.control_update in (:stage, :substep) ||
        throw(ArgumentError("control_update must be :stage or :substep"))
    config.n_trials >= 1 || throw(ArgumentError("n_trials must be >= 1"))
    config.process_noise_covariance in (:euler, :trapezoid, :lyapunov_ode, :nonlinear_covariance_ode) ||
        throw(ArgumentError("process_noise_covariance must be :euler, :trapezoid, :lyapunov_ode, or :nonlinear_covariance_ode"))
    config.process_noise_ode_steps >= 1 ||
        throw(ArgumentError("process_noise_ode_steps must be >= 1"))

    E = get_epoch(prob)
    models = _simulation_model.(get_model(prob))
    process_noises = [process_noise_model === nothing && _planning_model(model) !== nothing ?
        _planning_model(model).model_dyn_noise : process_noise_model for model in get_model(prob)]
    plan = get_observation_plan(E)
    if plan !== nothing
        stage_substeps === nothing && observation_sources === nothing || throw(ArgumentError(
            "a planned problem uses its resolved epoch schedule and sources; rebuild the epoch and problem to change them"))
    end
    sources = observation_sources === nothing ? (plan === nothing ? nothing : plan.sources) : observation_sources

    Ndv = num_knots(E)
    nstages = Ndv - 1

    if stage_substeps !== nothing
        sources === nothing && throw(ArgumentError("observation_sources or an observation_plan is required when stage_substeps is provided"))
        size(stage_substeps.obs_available, 2) == length(sources) ||
            throw(DimensionMismatch("stage_substeps observation count must match number of observation_sources"))
    end

    T0 = eltype(get_initial_state(prob))
    trials = TrialResult{T0}[]
    terminal_errors = Vector{Vector{T0}}()
    success = 0
    plans = _stage_simulation_plans(models, E, plan, sources, stage_substeps)
    nsrc = sources === nothing ? 0 : length(sources)

    for trial in 1:config.n_trials
        if config.show_progress
            print("\r[MC] trial ", trial, "/", config.n_trials)
            flush(stdout)
        end
        init = init_sampler(rng, prob, trial)
        x_true = copy(init.x_true)
        x_est0 = copy(init.x_est)
        P0 = Matrix(init.P0)

        est = estimator isa Type ? estimator(prob) : estimator((; trial=trial, prob=prob, rng=rng))
        initialize!(est, x_est0, P0, grid_start_time(E))
        reset!(guidance; trial=trial, prob=prob)

        T = eltype(x_true)
        result = _new_trial_result(T, Ndv)
        result.x_true[1] = _asvec(x_true)
        result.x_est[1] = _asvec(estimate_state(est))
        if config.store_covariance
            push!(result.P_hist, copy(error_covariance(est)))
        end

        t_stage_start = first_knot_time(E)
        failed = false

        try
            for k in 1:nstages
                stage_noise = process_noises[k]
                stage_plan = plans[k]
                dts_sub = stage_plan.dts
                obs_available_sub = stage_plan.obs_available

                t = t_stage_start
                stage_control = nothing
                x_ref_sub = guidance isa LTVFeedbackGuidance ? copy(guidance.x_ref[k]) : nothing
                for sub in 1:length(dts_sub)
                    dt = dts_sub[sub]
                    submodel = stage_plan.models[sub]
                    if config.control_update == :substep || stage_control === nothing
                        x_guidance = config.guidance_state == :truth ? x_true : estimate_state(est)
                        uk = _control_at_substep(guidance, k, x_guidance, x_ref_sub, t;
                                                 estimator=est, trial=trial, prob=prob)
                        if stage_control === nothing
                            stage_control = _asvec(uk)
                            push!(result.controls, copy(stage_control))
                        end
                    else
                        uk = copy(stage_control)
                    end

                    if submodel !== nothing
                        xnext = _safe_discrete_step(submodel, x_true, uk, t, dt)
                        if config.use_process_noise && stage_noise !== nothing
                            w = _sample_process_noise(rng, submodel, stage_noise, x_true, uk, t, dt, config)
                            xnext = _state_with_noise(xnext, w)
                        end
                        x_true = xnext

                        predict!(est, submodel, uk, dt, t;
                                 process_noise_model=stage_noise,
                                 process_noise_covariance=config.process_noise_covariance)
                    end
                    t_obs = t + dt

                    for j in 1:nsrc
                        if obs_available_sub[sub, j]
                            source = sources[j]
                            y_true = Vector(evaluate(source.model, x_true, t_obs))
                            y_meas = if config.use_measurement_noise
                                _noisy_measurement(rng, source.model, source.noise, x_true, t_obs)
                            else
                                copy(y_true)
                            end
                            y_pred = Vector(evaluate(source.model, estimate_state(est), t_obs))
                            innovation = y_meas - y_pred
                            update!(est, source.model, source.noise, y_meas, t_obs)
                            push!(result.measurements, MeasurementRecord(
                                trial, k, sub, source.id, t_obs,
                                y_true, y_meas, y_pred, innovation
                            ))
                        end
                    end

                    if config.fail_on_nonfinite
                        if !_isfinite_vec(x_true) || !_isfinite_vec(estimate_state(est)) || !_isfinite_mat(error_covariance(est))
                            throw(ErrorException("non-finite state or covariance detected"))
                        end
                    end
                    if config.control_update == :substep && x_ref_sub !== nothing && submodel !== nothing
                        x_ref_sub = Vector(_safe_discrete_step(submodel, x_ref_sub, guidance.u_nom[k], t, dt))
                    end
                    t = t_obs
                    t_stage_start = t_obs
                end

                result.x_true[k+1] = _asvec(x_true)
                result.x_est[k+1] = _asvec(estimate_state(est))
                if config.store_covariance
                    push!(result.P_hist, copy(error_covariance(est)))
                end
            end
        catch err
            # An interrupt stops the run instead of failing one trial.
            err isa InterruptException && rethrow()
            failed = true
            result.status = :error
            result.message = sprint(showerror, err)
        end

        if !failed
            result.status = :ok
            err = result.x_true[end] - result.x_est[end]
            push!(terminal_errors, err)
            success += 1
        end
        push!(trials, result)
    end
    config.show_progress && println()

    if isempty(terminal_errors)
        n = state_dim(first(models))
        mean_err = zeros(Float64, n)
        rms = Inf
    else
        n = length(first(terminal_errors))
        mean_err = zeros(Float64, n)
        for e in terminal_errors
            mean_err .+= e
        end
        mean_err ./= length(terminal_errors)
        rms = sqrt(mean(sum(abs2, e) for e in terminal_errors))
    end

    return MonteCarloResult(trials, terminal_errors, mean_err, rms, success)
end
