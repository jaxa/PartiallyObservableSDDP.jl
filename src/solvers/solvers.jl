@enum(ScalarMeasure, TRACE, MINSING, MAXSING, TRACEMINUS, DET, COND, SPECIFICCOL)

"""
    AbstractSolver{T}

A general abstraction for the solvers in this package. All solvers support the following
methods:

    get_model
    get_objective
    trajectory
    set_options!
    cost
    max_violation

As well as the following solver-specific methods:

    stats
    options
"""
abstract type AbstractSolver{T} end

# Default getters
@inline stats(solver::AbstractSolver) = solver.stats
iterations(solver::AbstractSolver) = stats(solver).iterations
@inline options(solver::AbstractSolver) = solver.opts

solvername(solver::S) where S <: AbstractSolver = solvername(S)
is_parentsolver(solver::AbstractSolver) = stats(solver).parent == solvername(solver)

function startsolve!(solver::AbstractSolver)
    is_parentsolver(solver) && (stats(solver).tstart = time_ns())
    return solver
end

"""
    terminate!(solver::AbstractSolver)

Perform any necessary actions after finishing the solve.
"""
function terminate!(solver::AbstractSolver)
    # Time solve
    stat = stats(solver)
    stat.tsolve = (time_ns() - stat.tstart)*1e-9  # in seconds

    # Delete extra stats entries, only if terminal solver
    opts = options(solver)
    if opts.trim_stats
        trim!(stats(solver), solvername(solver))
    end

    # Print solve summary
    if solver.opts.show_summary && is_parentsolver(solver)
        print_summary(solver)
    end
end

"""
    TerminationStatus

* `UNSOLVED`: Initial value. Solve either hasn't been attempted or is in progress.
* `SOLVE_SUCCEEDED`: Solve met all the required convergence criteria.
* `MAX_ITERATIONS`: Solve was unable to meet the required convergence criteria
  within the maximum number of iterations.
* `MAX_ITERATIONS_OUTER`: Solve was unable to meet the required constraint
  satisfaction within the maximum number of outer loop iterations.
* `MAXIMUM_COST`: Cost exceeded maximum allowable cost.
* `STATE_LIMIT`: State values exceeded the imposed numerical limits.
* `CONTROL_LIMIT`: Control values exceeded the imposed numerical limits.
* `NO_PROGRESS`: The solver made no acceptable progress.
* `COST_INCREASE`: The cost increased during the forward pass.
* `TRUSTREGION_FAIL`: A trust-region subproblem of the backward pass failed, or
  the forward pass found no acceptable step within `trust_region_max_iterations`
  trials or before the radius reached `trust_region_radius_min`.
* `FEASIBLE_POINT_FOUND`: The feasibility tolerance is met but the KKT
  stationarity tolerance is not: a partial success. Use
  `is_solve_successful`/`is_solve_failure` instead of ordinal comparisons.
* `INFEASIBLE_STATIONARY_POINT`: The stationarity measure is converged while the
  constraint violation stays far above tolerance: the iterate is a stationary
  point of the infeasibility measure, not a solution.

The solvers in this package do not set `MAXIMUM_COST`, `STATE_LIMIT`,
`CONTROL_LIMIT`, `NO_PROGRESS`, `COST_INCREASE` or `INFEASIBLE_STATIONARY_POINT`.
"""
@enum(TerminationStatus, UNSOLVED, SOLVE_SUCCEEDED, MAX_ITERATIONS, MAX_ITERATIONS_OUTER, MAXIMUM_COST, STATE_LIMIT, CONTROL_LIMIT, NO_PROGRESS, COST_INCREASE, TRUSTREGION_FAIL, FEASIBLE_POINT_FOUND, INFEASIBLE_STATIONARY_POINT)

@inline status(solver::AbstractSolver) = stats(solver).status

"""
    is_solve_successful(status)

Whether a termination status represents a (possibly partial) success:
`SOLVE_SUCCEEDED` or `FEASIBLE_POINT_FOUND`. Prefer this over
`status == SOLVE_SUCCEEDED` and over ordinal comparisons such as
`status > SOLVE_SUCCEEDED`, which misclassify `FEASIBLE_POINT_FOUND`.
"""
@inline is_solve_successful(status::TerminationStatus) =
    status == SOLVE_SUCCEEDED || status == FEASIBLE_POINT_FOUND

"""
    is_solve_failure(status)

Whether a termination status represents a failed solve. `UNSOLVED` (still in
progress) and the successful statuses are not failures.
"""
@inline is_solve_failure(status::TerminationStatus) =
    !(status == UNSOLVED || is_solve_successful(status))

struct SolverResiduals{T}
    primal::T
    dual::T
    complementarity::T
end

function residuals(solver::AbstractSolver)
    solver_stats = stats(solver)
    iteration = solver_stats.iterations
    T = eltype(solver_stats.primal_residual)
    iteration == 0 && return SolverResiduals(T(NaN), T(NaN), T(NaN))
    return SolverResiduals(
        solver_stats.primal_residual[iteration],
        solver_stats.dual_residual[iteration],
        solver_stats.complementarity[iteration],
    )
end

function kkt_residual(solver::AbstractSolver)
    values = residuals(solver)
    finite_values = filter(isfinite, (values.primal, values.dual, values.complementarity))
    return isempty(finite_values) ? oftype(values.primal, NaN) : maximum(finite_values)
end

function _termination_description(status::TerminationStatus)
    status == SOLVE_SUCCEEDED && return "convergence criteria satisfied"
    status == MAX_ITERATIONS && return "iteration limit reached"
    status == MAX_ITERATIONS_OUTER && return "outer-iteration limit reached"
    status == MAXIMUM_COST && return "maximum allowable cost exceeded"
    status == STATE_LIMIT && return "state numerical limit exceeded"
    status == CONTROL_LIMIT && return "control numerical limit exceeded"
    status == NO_PROGRESS && return "no acceptable progress"
    status == COST_INCREASE && return "objective increased"
    status == TRUSTREGION_FAIL && return "trust-region step failed"
    status == FEASIBLE_POINT_FOUND &&
        return "feasible point found; stationarity tolerance not met"
    status == INFEASIBLE_STATIONARY_POINT &&
        return "stationary point of the infeasibility measure; constraints not satisfied"
    return "solve has not completed"
end

@inline function _option_tolerance(opts, name::Symbol, default)
    return hasproperty(opts, name) ? getproperty(opts, name) : default
end

function _residual_tolerances(solver::AbstractSolver, values::SolverResiduals{T}) where T
    opts = options(solver)
    nan = T(NaN)
    constrained = is_constrained(solver)
    primal = constrained ? _option_tolerance(opts, :constraint_tolerance, nan) : zero(T)
    dual = _option_tolerance(
        opts,
        :dual_tolerance,
        _option_tolerance(opts, :gradient_tolerance, nan),
    )
    complementarity = constrained ?
        _option_tolerance(opts, :complementarity_tolerance, nan) : zero(T)
    return SolverResiduals(primal, dual, complementarity)
end

function _scaled_convergence_residual(values::SolverResiduals, tolerances::SolverResiduals)
    scaled = zero(values.primal)
    found = false
    for (value, tolerance) in zip(
            (values.primal, values.dual, values.complementarity),
            (tolerances.primal, tolerances.dual, tolerances.complementarity))
        isfinite(tolerance) || continue
        found = true
        if !isfinite(value)
            return oftype(scaled, Inf)
        elseif iszero(tolerance)
            iszero(value) || return oftype(scaled, Inf)
        else
            scaled = max(scaled, abs(value) / tolerance)
        end
    end
    return found ? scaled : oftype(scaled, NaN)
end

@inline function _set_final_riccati_status!(solver::AbstractSolver;
        attempted::Bool, success::Bool, reason::Symbol)
    solver.stats.final_riccati_attempted = attempted
    solver.stats.final_riccati_success = success
    solver.stats.final_riccati_failure_reason = reason
    return solver
end

@inline function _final_riccati_diagnostic(solver::AbstractSolver)
    solver.stats.final_riccati_success && return :available
    return solver.stats.final_riccati_failure_reason
end

# The cone of a constraint wrapper, dispatched on the wrapper: the constraint
# sets hold their wrappers in abstractly typed vectors, so reading the
# (inline-stored) `con` field in the caller would box it.
_constraint_sense(constraint) = sense(constraint.con)

function constraint_complementarity(conset)
    result = 0.0
    found = false
    for constraint in conset
        constraint_sense = _constraint_sense(constraint)
        constraint_sense isa Inequality || continue
        hasfield(typeof(constraint), :lambda) || continue
        duals = getfield(constraint, :lambda)
        for (values, dual) in zip(constraint.vals, duals)
            @inbounds for index in eachindex(values, dual)
                result = max(result, abs(values[index] * dual[index]))
                found = true
            end
        end
    end
    return found ? result : 0.0
end

function _print_summary_value(io::IO, label, value, col0;
        tolerance=nothing, success_color=crayon"green", failure_color=crayon"red")
    print(io, col0, "    ", rpad(label, 31), ": ")
    if tolerance !== nothing && isfinite(tolerance)
        color = isfinite(value) && abs(value) <= tolerance ? success_color : failure_color
        println(io, color, value, col0, "  (tol <= ", tolerance, ")")
    else
        println(io, col0, value)
    end
end

print_summary(solver::AbstractSolver) = print_summary(stdout, solver)

function print_summary(io::IO, solver::AbstractSolver)
    stat = stats(solver)
    succeeded = is_solve_successful(status(solver))
    col_h1 = succeeded ? crayon"bold green" : crayon"bold red"
    col_h2 = crayon"bold blue"
    col0 = Crayon(reset=true)
    status_color = succeeded ? crayon"green" : crayon"red"

    # Info header
    println(io, col_h1, "\nSOLVE COMPLETED", col0)
    println(io, col0, "  Solver: ", crayon"bold cyan", solvername(solver), col0)

    # Result
    println(io, col_h2, "\n  Result", col0)
    println(io, col0, "    Status                         : ",
        status_color, status(solver), col0)
    println(io, col0, "    Reason                         : ",
        _termination_description(status(solver)))

    # Stats
    println(io, col_h2, "\n  Solve Statistics", col0)
    println(io, col0, "    Total iterations               : ", iterations(solver))
    println(io, col0, "    Solve time                     : ", stat.tsolve, " s")

    # Convergence
    println(io, col_h2, "\n  Convergence", col0)
    if iterations(solver) == 0
        println(io, crayon"red", "    No iteration diagnostics are available.", col0)
    else
        iteration = iterations(solver)
        values = residuals(solver)
        tolerances = _residual_tolerances(solver, values)
        scaled_residual = _scaled_convergence_residual(values, tolerances)
        cost_tolerance = _option_tolerance(options(solver), :cost_tolerance, NaN)

        _print_summary_value(io, "Objective", stat.cost[iteration], col0)
        _print_summary_value(
            io,
            "Objective change |dJ|",
            abs(stat.dJ[iteration]),
            col0;
            tolerance=cost_tolerance,
        )
        _print_summary_value(
            io,
            "Primal infeasibility",
            values.primal,
            col0;
            tolerance=tolerances.primal,
        )
        _print_summary_value(
            io,
            "Dual infeasibility",
            values.dual,
            col0;
            tolerance=tolerances.dual,
        )
        _print_summary_value(
            io,
            "Complementarity",
            values.complementarity,
            col0;
            tolerance=tolerances.complementarity,
        )
        _print_summary_value(io, "KKT residual (max)", kkt_residual(solver), col0)
        if isfinite(scaled_residual)
            _print_summary_value(
                io,
                "Scaled convergence residual",
                scaled_residual,
                col0;
                tolerance=one(scaled_residual),
            )
        end
    end

    diagnostics = summary_algorithm_diagnostics(solver)
    if !isempty(diagnostics)
        println(io, col_h2, "\n  Algorithm State", col0)
        for (label, value) in diagnostics
            _print_summary_value(io, label, value, col0)
        end
    end
    print(io, Crayon(reset=true))
    return nothing
end

"""
    UnconstrainedSolver

Unconstrained optimization solver. Public construction rejects constrained problems.
"""
abstract type UnconstrainedSolver{T} <: AbstractSolver{T} end

"""
    ConstrainedSolver

Abstract solver for constrained trajectory optimization problems

In addition to the methods required for `AbstractSolver`, all `ConstrainedSolver`s
must define the following method
```julia
get_constraints(::ConstrainedSolver)::ALConstraintSet
```
"""
abstract type ConstrainedSolver{T} <: AbstractSolver{T} end

is_constrained(::Type{<:AbstractSolver})::Bool = true
is_constrained(::Type{<:ConstrainedSolver})::Bool = true
is_constrained(::Type{<:UnconstrainedSolver})::Bool = false
is_constrained(solver::AbstractSolver) = is_constrained(typeof(solver)) && !isempty(get_constraints(solver))

function cost(solver::AbstractSolver, Z=trajectory(solver))
    obj = get_objective(solver)
    J = cost(obj, Z)
    return J
end

states(solver::AbstractSolver, args...) = states(trajectory(solver), args...)
controls(solver::AbstractSolver, args...) = controls(trajectory(solver), args...)

# Default getters
@inline times(solver::AbstractSolver) =
    times(trajectory(solver))

