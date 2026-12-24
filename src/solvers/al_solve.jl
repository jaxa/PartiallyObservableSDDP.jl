"""
Sets the tolerance for the iLQR solver to the intermediate tolerances, until the last
outer loop iteration.
"""
function set_tolerances!(solver::ALSolver{T}, i::Int, cost_tol=solver.opts.cost_tolerance,
                         grad_tol=solver.opts.gradient_tolerance) where T
    opts = options(solver)
    if i != solver.opts.iterations_outer
        opts.cost_tolerance = opts.cost_tolerance_intermediate
        opts.gradient_tolerance = opts.gradient_tolerance_intermediate
    else
        opts.cost_tolerance = cost_tol
        opts.gradient_tolerance = grad_tol
    end

    if hasproperty(opts, :al_outer_callback)
        callback = getproperty(opts, :al_outer_callback)
        isnothing(callback) || callback(solver, i)
    end

    return nothing
end

@inline function _al_inner_verbose(verbose::Int)
    verbose >= 6 && return 4
    verbose >= 5 && return 3
    return 0
end

function _solve_al_inner!(solver::ALSolver)
    # Keep low AL verbosity focused on outer progress, and restore the public
    # option even if an objective/constraint evaluation throws.
    verbose_outer = solver.opts.verbose
    solver.opts.verbose = _al_inner_verbose(verbose_outer)
    try
        solve!(solver.ddp)
    finally
        solver.opts.verbose = verbose_outer
        SolverLogging.setlevel!(getlogger(solver), verbose_outer)
    end
    return solver.ddp
end

function solve!(solver::ALSolver{T}) where T
    # A repeated solve! on the same object starts from a fresh status and
    # history.
    reset!(stats(solver), solver.opts.iterations, solvername(solver))
    startsolve!(solver)
    _set_final_riccati_status!(
        solver; attempted=false, success=false, reason=:not_attempted,
    )
    conset = get_constraints(solver)
    if !is_constrained(solver)
        ddp = get_ddp(solver)
        solve!(ddp)
        is_parentsolver(solver) && _finalize_riccati!(ddp)
        terminate!(solver)
        return solver
    end

    # Terminal tolerances
    cost_tol = solver.opts.cost_tolerance
    grad_tol = solver.opts.gradient_tolerance

    Z = solver.ddp.common.Z
    previous_violation = typemax(T)
    try
        for al_iter = 1:solver.opts.iterations_outer
            # Set potentially looser tolerances for inner DDP solve.
            set_tolerances!(solver, al_iter, cost_tol, grad_tol)

            if stats(solver).iterations >= solver.opts.iterations
                stats(solver).status = MAX_ITERATIONS
            else
                _solve_al_inner!(solver)
            end

            # A failed inner solve (a trust-region failure among them) ends
            # the AL loop.
            is_solve_failure(status(solver)) && break

            # Evaluate the constraints and the cost for the current trajectory
            J = cost(solver, Z)  # NOTE: this evaluates the constraints
            c_max = max_violation(conset)
            mu_max = max_penalty(conset)
            record_iteration!(solver, J, c_max, mu_max)

            # Check if it's converged (against the terminal gradient tolerance:
            # set_tolerances! has swapped opts.gradient_tolerance for the
            # intermediate one on non-final outer iterations)
            isconverged = evaluate_convergence(solver, grad_tol)
            if isconverged
                break
            end

            # Outer loop updates.
            update_penalty = al_iter == 1 ||
                c_max > solver.opts.penalty_update_threshold * previous_violation
            update_augmented_lagrangian!(conset; update_penalty)
            previous_violation = c_max

            # Reset the inner DDP solver before the next outer iteration.
            reset!(solver.ddp)
        end
    finally
        solver.opts.cost_tolerance = cost_tol
        solver.opts.gradient_tolerance = grad_tol
    end
    is_parentsolver(solver) && _finalize_riccati!(get_ddp(solver))
    terminate!(solver)
    return solver
end

function record_iteration!(solver::ALSolver, J, c_max, mu_max)
    stats = solver.stats
    # The recorded dual residual is the reduced AL stationarity (see
    # al_stationarity.jl), not the inner iLQR's feedforward diagnostic — that one
    # remains available as stats.gradient. NaN means the unregularized
    # recursion could not verify stationarity at this iterate.
    dual = _al_reduced_stationarity!(get_ddp(solver))
    record_iteration!(stats, cost=J, c_max=c_max, penalty_max=mu_max,
        primal_residual=c_max, dual_residual=dual,
        complementarity=constraint_complementarity(get_constraints(solver)), is_outer=true)
    lg = getlogger(solver)
    SolverLogging.setlevel!(lg, solver.opts.verbose)
    @log lg "iter" stats.iterations
    @log lg "AL" stats.iterations_outer
    @log lg "cost" J
    @log lg "cmax" c_max
    if solver.opts.verbose >= 4
        @log lg "mu_max" mu_max
    end
    if solver.opts.verbose >= 2
        @log lg "info" "AL" :append
        printlog(lg)
        @log lg "info" ""
    end
end

function evaluate_convergence(
        solver::ALSolver,
        grad_tol=solver.opts.gradient_tolerance)
    lg = getlogger(solver)
    iter = solver.stats.iterations
    isconverged = false
    if solver.stats.c_max[iter] < solver.opts.constraint_tolerance
        # SOLVE_SUCCEEDED requires the reduced stationarity (recorded as
        # dual_residual) to meet the terminal gradient tolerance as well;
        # feasibility alone gives FEASIBLE_POINT_FOUND. A NaN stationarity
        # means the unregularized recursion could not verify it, and
        # feasibility alone is then accepted. The default gradient_tolerance
        # (10.0) is loose; a smaller value makes this test require stationarity.
        stationarity = solver.stats.dual_residual[iter]
        if !isfinite(stationarity) || stationarity < grad_tol
            @log lg "info" "Constraint tolerance met."
            solver.stats.status = SOLVE_SUCCEEDED
        else
            @log lg "info" "Feasible; stationarity tolerance not met."
            solver.stats.status = FEASIBLE_POINT_FOUND
        end
        isconverged = true
        # A solution found exactly on the final permitted inner or outer
        # iteration remains a solution; budget exhaustion must not overwrite
        # its success status below.
        return true
    end
    alcons = get_constraints(solver).constraints
    penalty_limit = isempty(alcons) ? Inf : maximum(con.opts.penalty_max for con in alcons)
    if solver.opts.terminate_at_max_penalty &&
            solver.stats.penalty_max[iter] >= penalty_limit
        @log lg "info" "Hit max penalty."
        isconverged = true
    end
    if iter >= solver.opts.iterations
        @log lg "info" "Hit max iterations."
        solver.stats.status = MAX_ITERATIONS
        isconverged = true
    end
    if solver.stats.iterations_outer >= solver.opts.iterations_outer
        @log lg "info" "Hit max AL iterations."
        solver.stats.status = MAX_ITERATIONS_OUTER
        isconverged = true
    end
    return isconverged
end
