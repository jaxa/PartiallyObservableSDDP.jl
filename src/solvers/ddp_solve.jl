"""
    initialize!(solver::DDPSolver)

Resets the solver statistics, regularization, and performs the initial
rollout.

With `closed_loop_initial_rollout = true`, the initial rollout uses the feedback
gains stored in `solver.K`. These are zero for a new solver; when `solve!` is called
again they are the gains of the last solve, which can stabilize the rollout.
Otherwise the initial rollout simulates the stored controls in open loop.
"""
function initialize!(solver::DDPSolver)
    _validate_dynamics_storage(solver)
    return _initialize!(solver)
end

function gradient!(solver::DDPSolver, Z=solver.common.Z)
    return _gradient!(solver, Z)
end

"""
    record_iteration!(solver, J, dJ, grad)

Records the information on the current iteration of the solver, storing all of the
data in the [`DDPSolverStats`](@ref) struct stored in the solver.
"""
function record_iteration!(solver::DDPSolver{<:Any,O}, J, dJ, grad; iter=true) where O
    return _record_iteration!(solver, J, dJ, grad; iter)
end

function evaluate_trustregion_convergence!(solver::DDPSolver, Jnew, Jprev)
    return _evaluate_trustregion_convergence(solver, Jnew, Jprev)
end

function evaluate_convergence(solver::DDPSolver)
    return _evaluate_convergence(solver)
end


function solve!(solver::DDPSolver)
    startsolve!(solver)
    _set_final_riccati_status!(
        solver; attempted=false, success=false, reason=:not_attempted,
    )
    lg = solver.logger
    initialize!(solver)
    J_prev = cost(solver, solver.common.Z_bar)
    for iter = 1:solver.opts.iterations
        # Calculate expansions
        dynamics_expansion!(solver, solver.common.Z_bar)
        cost_expansion!(solver.obj, solver.common.Efull, solver.common.Z_bar)

        # Get next
        J_new = 0.0
        dJ = 0.0
        radius_used = solver.opts.trust_region_radius
        trial_count = 0
        for iter_trustregion = 1:solver.opts.trust_region_max_iterations
            radius_used = solver.opts.trust_region_radius
            trial_count = iter_trustregion
            backwardpass!(solver)
            forwardpass!(solver)
            J_new = cost(solver, solver.common.Z_bar)
            dJ = J_prev - J_new
            if evaluate_trustregion_convergence!(solver, J_new, J_prev)
                # Accept the step and update the current trajectory
                # This is kept out of the forward pass function to make it easier to
                # benchmark the forward pass
                copyto!(solver.common.Z, solver.common.Z_bar)
                J_prev = J_new
                break
            end

            # Print log
            if solver.opts.verbose >= 4
                record_iteration!(solver, J_new, dJ, NaN; iter=false)
                @log lg "info" "NOT ACCEPTED" :append
                printlog(lg)
                @log lg "info" ""  # clear the info field
            end

            if iter_trustregion == solver.opts.trust_region_max_iterations || solver.opts.trust_region_radius < 1.001*solver.opts.trust_region_radius_min
                solver.stats.is_trustregion_failed = true
                break
            end
        end

        # Calculate the gradient of the new trajectory
        grad = gradient!(solver)

        # Record the iteration
        record_iteration!(solver, J_new, dJ, grad)

        if hasproperty(solver.opts, :ddp_iteration_callback)
            callback = solver.opts.ddp_iteration_callback
            if !isnothing(callback)
                predicted = -sum(solver.common.DeltaV)
                callback(solver, (; iteration=solver.stats.iterations,
                    trials=trial_count, radius_used,
                    radius_next=solver.opts.trust_region_radius,
                    objective=J_new, decrease=dJ, predicted,
                    ratio=dJ/predicted, step_measure=grad))
            end
        end

        # Check convergence
        exit = evaluate_convergence(solver)

        # Print log
        if solver.opts.verbose >= 3
            printlog(lg)
            @log lg "info" ""  # clear the info field
        end

        # Exit
        exit && break
    end
    copyto!(solver.common.Z_bar, solver.common.Z)
    is_parentsolver(solver) && _finalize_riccati!(solver)
    terminate!(solver)
    return solver
end
