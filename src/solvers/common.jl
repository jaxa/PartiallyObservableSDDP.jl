"""
    _solver_stage_transitions(prob; derivative_order=nothing)

One privately owned batch of the problem's compiled stage transitions. Each
solver instance prepares exactly one such batch; internal problems built from
it use [`_owned_problem`](@ref) so the stages are not copied again.
"""
_solver_stage_transitions(prob::Problem; derivative_order=nothing) =
    copy_models([stage_transition(prob, k) for k in 1:horizonlength(prob)-1];
        derivative_order)

"""
    _solver_stage_maps(models)

The stage maps as a `Vector{AbstractDiscreteMap}`, the representation every solver
stores. The solver types then do not depend on the dynamics model type, so the
solver algorithms (backward/forward passes, globalization) are compiled once
per option/element type instead of once per model, so changing only the
integrator of an otherwise identical problem does not re-infer the solver code.
Model evaluation dispatches once per stage call on the element type.
"""
_solver_stage_maps(models::AbstractVector) = convert(Vector{AbstractDiscreteMap}, models)

"State, error-state and control dimensions of each stage map."
_stage_dimensions(models) = (Int[state_dim(model) for model in models],
    Int[errstate_dim(model) for model in models], Int[control_dim(model) for model in models])

"""
    _owned_problem(prob, transitions, obj, constraints)

Internal problem over `prob`'s epoch, initial state, and trajectory whose stage
maps are `transitions` as given (no additional model copy). The caller owns
`transitions`: either a batch from `_solver_stage_transitions`, or the source
problem's maps when the internal problem is never evaluated itself and the
solver that consumes it prepares its own batch.
"""
function _owned_problem(prob::Problem, transitions::AbstractVector{<:AbstractDiscreteMap},
        obj::AbstractObjective, constraints::ConstraintList)
    return Problem(_OwnedStageTransitions(), transitions, obj, constraints, prob.epoch,
        prob.x0, prob.Z, prob.N, get_initial_time(prob), get_final_time(prob))
end

"""
    _DDPValueRecursionCheckpoint{T}

Copies of the value recursion (`S`, `K`, `d`, `DeltaV`) of a solver, the
fields of [`_ddp_value_recursion_checkpoint`](@ref)'s result.
"""
struct _DDPValueRecursionCheckpoint{T}
    Sx::Vector{Vector{T}}
    Sxx::Vector{Matrix{T}}
    K::Vector{Matrix{T}}
    d::Vector{Vector{T}}
    delta_value::Matrix{T}
end

struct DDPSolverCommon{Nx,Ne,Nu,T,V,KP}
    x0::Vector{T}
    tf::T
    N::Int

    epoch::EpochManager
    Z::SampledTrajectory{Nx,Nu,T,KP}
    Z_bar::SampledTrajectory{Nx,Nu,T,KP}
    dx::Vector{Vector{T}}
    du::Vector{Vector{T}}

    trqp_cache_u::TRQPCache{T}
    trqp_cache_lambda::TRQPCache{T}
    gains::Vector{Matrix{T}}  # N-1 × (Nu,Ne+1)
    K::Vector{SubArray{T,2,Matrix{T},Tuple{ColonSlice, UnitRange{Int}}, true}}  # N-1 × (Nu,Ne)
    d::Vector{SubArray{T,1,Matrix{T},Tuple{ColonSlice, Int}, true}}             # N-1 × (Nu,)
    D::Vector{DynamicsExpansion{T}}
    G::Vector{Matrix{T}}  # N × (Nx,Ne)

    Efull::CostExpansion{T}  # Cost expansion (full state)
    Eerr::CostExpansion{T}   # Cost expansion (error state)
    Q::Vector{StateControlExpansion{T}}      # Action-value expansion
    S::Vector{StateControlExpansion{T}}      # Action-value expansion
    DeltaV::Matrix{T}

    Qtmp::StateControlExpansion{T}
    Quu_reg::Matrix{T}
    backward_param_tmp::Matrix{T}

    # intermediate state
    z1::KP
    z2::KP

    grad::Vector{T}
    xdot::Vector{T}

    # Declared numerical control-scaling partition per stage (N-1 entries),
    # resolved once from the stage layouts; see `_resolved_control_scaling_blocks`.
    control_scaling_blocks::Vector{_ControlScalingBlocks}

    # Control-sized scratch for the forward-pass feedback law and trial control
    # (see `_feedback_control_step!`).
    forward_work::NTuple{4,Vector{T}}

    # Per-stage dimensions resolved from the stage maps at construction, so
    # per-knot dimension queries do not dispatch on the type-erased maps.
    stage_state_dims::Vector{Int}
    stage_error_dims::Vector{Int}
    stage_control_dims::Vector{Int}

    # Reusable checkpoint for evaluations that run the value recursion and
    # restore it (`_ddp_value_recursion_checkpoint!`), allocated on first use.
    value_checkpoint::Base.RefValue{Union{Nothing,_DDPValueRecursionCheckpoint{T}}}
end

function get_common_params(prob::Problem{T}, use_static::Val{USE_STATIC};
        dynamics_expansion_order::Int=2,
        multiplier_dimension::Integer=0,
        backward_parameter_dimension::Integer=multiplier_dimension) where {T, USE_STATIC}
    nx,nu = dims(prob)
    N = horizonlength(prob)
    ne = errstate_dim.(prob.model)
    push!(ne,ne[end])

    x0 = copy(prob.x0)
    samestatedim = all(x->x == nx[1], nx)
    samecontroldim = all(u->u == nu[1], nu)
    if USE_STATIC
        @assert  samestatedim && samecontroldim "Cannot use StaticArrays with varying state or control dimension."
        Nx = length(prob.x0)
        Nu = nu[1]
        Ne = ne[1]
    else
        Nx = samestatedim ? nx[1] : Any
        Ne = samestatedim ? ne[1] : Any
        Nu = samecontroldim ? nu[1] : Any
    end

    Z = SampledTrajectory([copy_knotpoint(z; use_static=USE_STATIC) for z in prob.Z])
    z1 = copy_knotpoint(Z[1]; use_static=USE_STATIC)
    z2 = copy_knotpoint(Z[1]; use_static=USE_STATIC)
    settime!(z1, 0.0)
    settime!(z2, 0.0)
    settimestep!(z1, 0.0)
    settimestep!(z2, 0.0)
    V = vectype(Z[1])
    KP = knotpointtype(Z)
    Z_bar = copy(Z)

    setstate!(Z[1], prob.x0)  # set initial state

    epoch = get_epoch(prob)
    dx = [zeros(T,Nx) for k = 1:N]
    du = [zeros(T,Nu) for k = 1:N-1]

    trqp_cache_u = TRQPCache(T,Nx,Nu)
    nlambda_max = max(Nx, Nu, multiplier_dimension, 1)
    trqp_cache_lambda = TRQPCache(T,0,nlambda_max)
    gains = [zeros(T,Nu,Nx+1) for k = 1:N-1]
    K = [view(gain,:,1:Nx) for (k,gain) in enumerate(gains)]
    d = [view(gain,:,Nx+1) for (k,gain) in enumerate(gains)]

    D = [DynamicsExpansion{T}(Nx,Nu; derivative_order=dynamics_expansion_order) for k = 1:N-1]
    G = [Matrix(one(T)*I, nx[k], ne[k]) for k = 1:N]
    push!(G, copy(G[end]))

    Eerr = CostExpansion{T}([Nx for i=1:N], [Nu for i=1:N])
    Efull = FullStateExpansion(Eerr, prob.model[1])
    Q = [StateControlExpansion{T}(Nx,Nu) for k = 1:N-1]
    S = [StateControlExpansion{T}(Nx) for k = 1:N]
    DeltaV = zeros(T,N,2)

    Qtmp = StateControlExpansion{T}(Nx,Nu)
    Quu_reg = zeros(T,Nu,Nu)
    backward_param_tmp = zeros(T, Nu, max(backward_parameter_dimension, 1))

    grad = zeros(T,N-1)
    xdot = zeros(T,Nx)
    control_scaling_blocks = _resolved_control_scaling_blocks(prob.model)

    common = DDPSolverCommon{Nx,Ne,Nu,T,V,KP}(
        x0, get_final_time(prob), N, get_epoch(prob), Z, Z_bar, dx, du, trqp_cache_u, trqp_cache_lambda,
        gains, K, d, D, G, Efull, Eerr, Q, S, DeltaV, Qtmp, Quu_reg,
        backward_param_tmp, z1, z2, grad, xdot, control_scaling_blocks,
        ntuple(_ -> zeros(T, Nu), 4),
        _stage_dimensions(prob.model)...,
        Base.RefValue{Union{Nothing,_DDPValueRecursionCheckpoint{T}}}(nothing),
    )
    return common, Nx, Ne, Nu, V, KP
end

@inline function _ddp_symmetrize!(matrix::AbstractMatrix)
    @inbounds for column in axes(matrix, 2)
        for row in (column + 1):size(matrix, 1)
            value = (matrix[row, column] + matrix[column, row]) / 2
            matrix[row, column] = value
            matrix[column, row] = value
        end
    end
    return matrix
end

function _ddp_action_value_expansion!(Q, work, E, dynamics, next_value,
        dynamics_expansion_order::Integer)
    matmul!(Q.x, dynamics.fx', next_value.x)
    Q.x .+= E.x

    matmul!(Q.u, dynamics.fu', next_value.x)
    Q.u .+= E.u

    matmul!(work.xx, next_value.xx, dynamics.fx)
    matmul!(Q.xx, dynamics.fx', work.xx)
    Q.xx .+= E.xx

    matmul!(work.ux, dynamics.fu', next_value.xx)
    matmul!(Q.uu, work.ux, dynamics.fu)
    Q.uu .+= E.uu

    matmul!(Q.ux, dynamics.fu', work.xx)
    Q.ux .+= E.ux

    if dynamics_expansion_order > 1
        contract_add_13_11!(Val(:12), Q.xx, next_value.x, dynamics.fxx)
        contract_add_13_11!(Val(:12), Q.ux, next_value.x, dynamics.fux)
        contract_add_13_11!(Val(:12), Q.uu, next_value.x, dynamics.fuu)
    end

    _ddp_symmetrize!(Q.uu)
    return nothing
end

function _ddp_update_cost_to_go!(value, Q, gain, step, work)
    value.x .= Q.x
    matmul!(work.u, Q.uu, step)
    matmul!(value.x, gain', work.u, 1.0, 1.0)
    matmul!(value.x, gain', Q.u, 1.0, 1.0)
    matmul!(value.x, Q.ux', step, 1.0, 1.0)

    value.xx .= Q.xx
    matmul!(work.ux, Q.uu, gain)
    matmul!(value.xx, gain', work.ux, 1.0, 1.0)
    matmul!(value.xx, gain', Q.ux, 1.0, 1.0)
    matmul!(value.xx, Q.ux', gain, 1.0, 1.0)
    _ddp_symmetrize!(value.xx)
    return nothing
end

function _ddp_value_recursion_checkpoint(common)
    return (
        Sx=[copy(value.x) for value in common.S],
        Sxx=[copy(value.xx) for value in common.S],
        K=[copy(gain) for gain in common.K],
        d=[copy(step) for step in common.d],
        delta_value=copy(common.DeltaV),
    )
end

"""
    _ddp_value_recursion_checkpoint!(common)

The same copies as [`_ddp_value_recursion_checkpoint`](@ref), written into
storage `common` keeps for reuse (allocated on the first call). There is one
such checkpoint per solver: use it only for an evaluation that restores the
recursion before anything else checkpoints it (the AL stationarity
evaluation, the final Riccati refactorization); nested or long-lived
checkpoints keep using `_ddp_value_recursion_checkpoint`.
"""
function _ddp_value_recursion_checkpoint!(common::DDPSolverCommon)
    checkpoint = common.value_checkpoint[]
    if checkpoint === nothing
        stored = _ddp_value_recursion_checkpoint(common)
        checkpoint = _DDPValueRecursionCheckpoint(
            stored.Sx, stored.Sxx, stored.K, stored.d, stored.delta_value)
        common.value_checkpoint[] = checkpoint
        return checkpoint
    end
    for index in eachindex(common.S)
        copyto!(checkpoint.Sx[index], common.S[index].x)
        copyto!(checkpoint.Sxx[index], common.S[index].xx)
    end
    for index in eachindex(common.K)
        copyto!(checkpoint.K[index], common.K[index])
    end
    for index in eachindex(common.d)
        copyto!(checkpoint.d[index], common.d[index])
    end
    copyto!(checkpoint.delta_value, common.DeltaV)
    return checkpoint
end

function _restore_ddp_value_recursion!(common, checkpoint;
        restore_value::Bool=true)
    if restore_value
        for index in eachindex(common.S)
            copyto!(common.S[index].x, checkpoint.Sx[index])
            copyto!(common.S[index].xx, checkpoint.Sxx[index])
        end
        for index in eachindex(common.K)
            copyto!(common.K[index], checkpoint.K[index])
        end
    end
    for index in eachindex(common.d)
        copyto!(common.d[index], checkpoint.d[index])
    end
    copyto!(common.DeltaV, checkpoint.delta_value)
    return common
end

function _reset!(solver)
    opts = options(solver)
    reset!(stats(solver), opts.iterations, solvername(solver))
    return solver
end

function _initialize!(solver)
    reset!(solver)  # resets the stats

    # Set the verbosity level
    SolverLogging.setlevel!(solver.logger, solver.opts.verbose)

    # Initial rollout
    if solver.opts.closed_loop_initial_rollout
        # Use a closed-loop rollout, using feedback gains only
        # If the solver was just initialized, this is equivalent to a forward simulation
        # without feedback since the gains are all zero
        forwardpass!(solver)
    else
        rollout!(dynamics_signature(solver), solver.model, solver.common.Z_bar, solver.common.x0)
    end

    # Copy to Z and model
    # We'll try to always evaluate our constraint information on the Z trajectory
    # since the constraints cache the trajectory and incur an allocation when the
    # cache entry changed
    copyto!(solver.common.Z, solver.common.Z_bar)
    return nothing
end

function _gradient!(solver, Z)
    avggrad = 0.0
    for k in eachindex(solver.common.d)
        m = control_dim(solver,k)
        umax = -Inf
        d = solver.common.d[k]
        u = control(Z[k])
        for i = 1:m
            umax = max(umax, abs(d[i]) / (abs(u[i]) + 1))
        end
        solver.common.grad[k] = umax
        avggrad += umax
    end
    return avggrad / length(solver.common.d)
end

function _record_iteration!(solver, J, dJ, grad; iter=true)
    lg = solver.logger
    if iter
        record_iteration!(solver.stats, cost=J, dJ=dJ, gradient=grad,
            primal_residual=0.0, dual_residual=grad, complementarity=0.0, iter=iter)
    end
    iter = solver.stats.iterations
    Delta = solver.opts.trust_region_radius
    expected_DeltaJ = -sum(solver.common.DeltaV)
    rho = dJ / expected_DeltaJ
    @log lg "cost" J
    @log lg "iter" iter
    @log lg "dJ" dJ
    @log lg "expected" expected_DeltaJ
    @log lg "dJ/expected" rho
    @log lg "grad" grad
    @log lg "log10(Delta)" log10(Delta)
    return nothing
end

function _evaluate_trustregion_convergence(solver, Jnew, Jprev)
    lg = solver.logger

    epsilon1 = solver.opts.trust_region_expand_tolerance
    epsilon2 = solver.opts.trust_region_accept_tolerance
    kappa = solver.opts.trust_region_update_fraction
    Deltamin = solver.opts.trust_region_radius_min
    Deltamax = solver.opts.trust_region_radius_max
    Delta = solver.opts.trust_region_radius
    expected_DeltaJ = sum(solver.common.DeltaV)
    rho = (Jnew - Jprev) / expected_DeltaJ

    if 1-epsilon1 < rho && !solver.stats.is_trustregion_failed
        solver.opts.trust_region_radius = min((1+kappa)*Delta, Deltamax)
        return true
    elseif 1-epsilon2 < rho && !solver.stats.is_trustregion_failed
        return true
    end
    # Degenerate model decrease: at an inner stationary point the backward
    # pass returns d ≈ 0, the predicted decrease is pure roundoff, and rho
    # above is a quotient of two noise terms whose sign is arbitrary.
    # Rejecting would shrink the radius to its floor and report a converged
    # subproblem as TRUSTREGION_FAIL, depending on the sign of roundoff.
    # Accept the numerically zero step without changing the radius; the
    # gradient-based convergence test then ends the solve. This branch is
    # reached only after the ratio test has rejected the step.
    # Threshold = a few ulps of the cost itself: "the model predicted a
    # decrease that the cost evaluation cannot even represent". Anything
    # looser would swallow genuine (small) decreases.
    tol_degenerate = 64 * eps(typeof(rho)) * max(one(Jprev), abs(Jprev))
    if abs(expected_DeltaJ) <= tol_degenerate && abs(Jnew - Jprev) <= tol_degenerate &&
       !solver.stats.is_trustregion_failed
        return true
    end
    solver.opts.trust_region_radius = max((1-kappa)*Delta, Deltamin)
    return false
end

function _evaluate_convergence(solver)
    lg = solver.logger

    # Get current iterations
    i = solver.stats.iterations
    grad = solver.stats.gradient[i]
    dJ = solver.stats.dJ[i]
    J = solver.stats.cost[i]

    # Check for cost convergence
    # must satisfy both
    if (0.0 <= dJ < solver.opts.cost_tolerance) && (grad < solver.opts.gradient_tolerance) && !solver.stats.is_trustregion_failed
        @log lg "info" "Cost criteria satisfied" :append
        solver.stats.status = SOLVE_SUCCEEDED
        return true
    end

    # Check total iterations
    if i >= solver.opts.iterations
        @log lg "info" "Hit max iteration. Terminating" :append
        solver.stats.status = MAX_ITERATIONS
        return true
    end

    if solver.stats.is_trustregion_failed
        @log lg "info" "Trustregion failed. Terminating" :append
        solver.stats.status = TRUSTREGION_FAIL
        return true
    end

    return false
end

const ALCONSTRAINT_PARAMS = Set((
    :use_conic_cost,
    :penalty_initial,
    :penalty_scaling,
    :penalty_max,
    :dual_max
))

"""
    ConstraintOptions(; use_conic_cost=false, penalty_initial=2.0, penalty_scaling=2.0,
                      penalty_max=1e8, dual_max=1e8)

Augmented Lagrangian settings of one constraint: the initial penalty, the
factor by which a penalty update multiplies it, its upper bound, and the bound
on the dual variables. `use_conic_cost` selects the conic form of the penalty
term instead of the equality/inequality form. Attach it with
`constraint => target => ConstraintOptions(...)`, or set the solver's
`constraint_defaults`.
"""
Base.@kwdef mutable struct ConstraintOptions{T}
    use_conic_cost::Bool = false
    penalty_initial::T = 2.0
    penalty_scaling::T = 2.0
    penalty_max::T = 1e8
    dual_max::T = 1e8
    usedefault::Dict{Symbol,Bool} = Dict(Pair.(
        ALCONSTRAINT_PARAMS,
        trues(length(ALCONSTRAINT_PARAMS))
    ))
end

# Element-type conversion for the option container.
#
# `ALSolverOptions{T}` holds a `ConstraintOptions{T}` whose @kwdef default is the
# concrete `ConstraintOptions()` (element type Float64), so that the untyped
# `ALSolverOptions()` constructor that @kwdef emits works (that method evaluates
# defaults in module scope, where `T` is unbound). For any other `T`, as in
# `ALSolverOptions{Float32}()`, the default needs this elementwise conversion;
# without it the constructor throws
# `MethodError: Cannot convert an object of type ConstraintOptions{Float64}`.
Base.convert(::Type{ConstraintOptions{T}}, opts::ConstraintOptions{T}) where {T} = opts
function Base.convert(::Type{ConstraintOptions{S}},
        opts::ConstraintOptions{T}) where {S,T}
    return ConstraintOptions{S}(
        opts.use_conic_cost,
        S(opts.penalty_initial),
        S(opts.penalty_scaling),
        S(opts.penalty_max),
        S(opts.dual_max),
        copy(opts.usedefault),
    )
end

"""
    constraint_options(T, constraints::ConstraintList, i, default=ConstraintOptions())
    constraint_options(T, constraints::ConstraintList, default=ConstraintOptions())

Solver options of constraint `i` (or of every constraint). Options given with the
constraint as a `ConstraintOptions` replace `default` (the solver's
`constraint_defaults`); a NamedTuple of its fields
(`constraints=[c => :stages => (penalty_initial=2e-6,)]`) changes only those fields
of `default`. Each call returns an independent copy.
"""
constraint_options(::Type{T}, cons::ConstraintList, i::Integer, default=ConstraintOptions{T}()) where {T} =
    _constraint_options(T, cons.options[i], default)
constraint_options(::Type{T}, cons::ConstraintList, default=ConstraintOptions{T}()) where {T} =
    ConstraintOptions{T}[constraint_options(T, cons, i, default) for i in eachindex(cons.options)]

_constraint_options(::Type{T}, ::Nothing, default) where {T} =
    convert(ConstraintOptions{T}, deepcopy(default))
_constraint_options(::Type{T}, options::ConstraintOptions, default) where {T} =
    convert(ConstraintOptions{T}, deepcopy(options))
function _constraint_options(::Type{T}, options::NamedTuple, default) where {T}
    result = _constraint_options(T, nothing, default)
    for (name, value) in pairs(options)
        hasfield(ConstraintOptions, name) && name !== :usedefault ||
            throw(ArgumentError("ConstraintOptions has no option `$name`."))
        setproperty!(result, name, value)
    end
    return result
end
_constraint_options(::Type, options, default) = throw(ArgumentError(
    "constraint options must be a ConstraintOptions or a NamedTuple of its fields; got $(typeof(options))."))

usestatic(obj) = vectype(obj) <: StaticArray
dynamics_signature(obj) = usestatic(obj) ? StaticReturn() : InPlace()
function_signature(obj) = usestatic(obj) ? StaticReturn() : InPlace()
usestaticdefault(model::AbstractFunction) = Val(default_signature(model) == StaticReturn())
