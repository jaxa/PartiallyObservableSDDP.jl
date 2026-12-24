"""
    _al_reduced_stationarity!(ddp::DDPSolver) -> Float64

Scaled sup-norm `max_k max_i |Qu_k[i]| / (1 + |u_k[i]|)` of the unregularized
reduced AL gradient on the accepted trajectory, or `NaN` when the
unregularized recursion is unavailable at this point. Mutates only workspace
(expansions, Q) and checkpoint-restores the value recursion.
"""
function _al_reduced_stationarity!(ddp::DDPSolver)
    common = ddp.common
    checkpoint = _ddp_value_recursion_checkpoint!(common)
    stationarity = NaN
    try
        dynamics_expansion!(ddp, common.Z)
        cost_expansion!(ddp.obj, common.Efull, common.Z)
        if _ddp_unregularized_backwardpass!(ddp)
            value = 0.0
            for k in eachindex(common.d)
                Qu = common.Q[k].u
                u = control(common.Z[k])
                @inbounds for i in eachindex(Qu)
                    value = max(value, abs(Qu[i]) / (1 + abs(u[i])))
                end
            end
            stationarity = value
        end
    finally
        _restore_ddp_value_recursion!(common, checkpoint; restore_value=true)
    end
    return stationarity
end
