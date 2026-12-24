"""
    forwardpass!(solver)

The system is simulated forward using the
local affine feedback control policy computed by the backward pass, scaling the
feedforward terms until satisfactory progress is made.

Returns the new cost after finding a line search step size that makes sufficient progress.
The new trajectories are stored in `solver.Z_bar`, and are copied in the main solve
step.
"""
function forwardpass!(solver::DDPSolver)
    N = solver.common.N
    Z = solver.common.Z; Z_bar = solver.common.Z_bar
    E = solver.common.epoch
    K = solver.common.K; d = solver.common.d;
    deltax = solver.common.dx; deltau = solver.common.du
    z1 = solver.common.z1
    z2 = solver.common.z2

    setstate!(Z_bar[1], solver.common.x0)
    sig = dynamics_signature(solver)

    for k = 1:N-1
        _ddp_state_diff!(solver.model[k], deltax[k], Z_bar[k], Z[k])
        deltau[k] .= d[k]
        matmul!(deltau[k], K[k], deltax[k], 1.0, 1.0)

        if any(isnan, deltau[k]) || any(isnan, K[k]) || any(isnan, deltax[k])
            break
        end

        if solver.opts.safeguard_enabled
            deltau[k] .*= solver.opts.feedforward_step_safeguard_factor * solver.opts.trust_region_radius / max(solver.opts.feedforward_step_safeguard_factor * solver.opts.trust_region_radius, norm(deltau[k]))
        end

        deltau[k] .+= control(Z[k])

        if solver.opts.control_saturation_enabled
            deltau[k] .*= min(1.0, solver.opts.control_norm_limit / norm(deltau[k]))
        end

        setcontrol!(Z_bar[k], deltau[k])
        propagate_dynamics!(sig, solver.model[k], Z_bar[k+1], Z_bar[k])
    end
end

# Extract static state vectors after dispatching on the concrete stage model.
# Passing them across the abstract model dispatch would box both states.
function _ddp_state_diff!(model, delta, z, reference)
    state_diff!(model, delta, state(z), state(reference))
    return nothing
end
