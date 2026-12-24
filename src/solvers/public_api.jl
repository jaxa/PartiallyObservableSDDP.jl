# Public solver constructors and result accessors.

function _public_solver_options(::Type{O}, supplied, prob::Problem) where {O<:AbstractSolverOptions}
    supplied === nothing || supplied isa O || throw(ArgumentError("expected $O options, got $(typeof(supplied))"))
    opts = supplied === nothing ? O() : _copy_solver_options(supplied)
    if supplied === nothing && hasproperty(opts, :dynamics_diffmethod)
        opts.dynamics_diffmethod = default_diffmethod(first(get_model(prob)))
    end
    return opts
end

"""
    DDPSolver(prob; options=nothing, kwargs...)

Unconstrained differential dynamic programming solver for `prob`. `options`
is a `DDPSolverOptions`; when omitted, the dynamics differentiation method is
taken from the problem's stage maps.
"""
function DDPSolver(prob::Problem{T}; options=nothing,
        stats=DDPSolverStats{T}(parent=solvername(DDPSolver)), kwargs...) where T
    opts = _public_solver_options(DDPSolverOptions{T}, options, prob)
    is_constrained(prob) && throw(ArgumentError(
        "DDPSolver requires an unconstrained problem; use ALSolver for this problem"))
    return _build_DDPSolver(prob, opts, stats; kwargs...)
end

"""
    ALSolver(prob; options=nothing, kwargs...)

Augmented Lagrangian solver that handles the constraints of `prob` around an
inner `DDPSolver`. `options` is an `ALSolverOptions`.
"""
function ALSolver(prob::Problem{T}; options=nothing,
        stats=ALSolverStats{T}(parent=solvername(ALSolver)), kwargs...) where T
    opts = _public_solver_options(ALSolverOptions{T}, options, prob)
    return _build_ALSolver(prob, opts, stats; kwargs...)
end

"""
    objective_value(solver)

Evaluate the original problem objective on the current trajectory. Augmented
Lagrangian penalty terms are excluded.
"""
objective_value(solver::AbstractSolver) = cost(_original_objective(get_objective(solver)), trajectory(solver))
_original_objective(obj::AbstractObjective) = obj
_original_objective(obj::AbstractALObjective) = _original_objective(obj.obj)

for f in (:error_covariance, :estimated_state_covariance, :true_state_covariance)
    @eval $f(solver::AbstractSolver) = $f(trajectory(solver))
end

"""
    solution_summary(solver)

Main results of a solve as a NamedTuple: `nominal_states`, `nominal_controls`,
`status`, `iterations`, `objective` (the original objective, without penalty
terms) and `max_violation` (`nothing` for unconstrained solvers). For a belief
problem it also holds the optimized `feedback_gains` and the
`estimated_state_covariance` and `error_covariance` at every knot.
"""
function solution_summary(solver::AbstractSolver)
    Z = trajectory(solver)
    summary = (
        nominal_states = states(Z, :nominal),
        nominal_controls = controls(Z, :nominal),
        status = status(solver),
        iterations = iterations(solver),
        objective = objective_value(solver),
        max_violation = applicable(max_violation, solver) ? max_violation(solver) : nothing,
    )
    x = state(Z[1])
    hasproperty(x, :error_covariance) || return summary
    return merge(summary, (
        feedback_gains = controls(Z, :feedback_gain),
        estimated_state_covariance = estimated_state_covariance(Z),
        error_covariance = error_covariance(Z),
    ))
end

"""
    set_initial_guess!(solver; states=nothing, controls=nothing)

Overwrite the solver's current trajectory with a new initial guess, from which
the next `solve!` starts. See the `Problem` keyword `initial_guess` for the
accepted forms.
"""
function set_initial_guess!(solver::AbstractSolver; states=nothing, controls=nothing)
    guess = _prepare_initial_guess(trajectory(solver); states, controls)
    _commit_initial_guess!(trajectory(solver), guess)
    # The first rollout of solve! starts from Z_bar.
    common = _inner_ddp(solver).common
    copyto!(common.Z_bar, common.Z)
    _set_final_riccati_status!(solver; attempted=false, success=false, reason=:not_attempted)
    return solver
end

_inner_ddp(solver::DDPSolver) = solver
_inner_ddp(solver::ALSolver) = get_ddp(solver)
