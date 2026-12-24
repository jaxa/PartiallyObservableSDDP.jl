function backwardpass!(solver::DDPSolver)
    # Extract Variables
    N = solver.common.N
    D = solver.common.D     # dynamics expansion
    E = solver.common.Eerr  # cost expansion
    S = solver.common.S     # quadratic cost-to-go
    Q = solver.common.Q     # action-value expansion
    Z = solver.common.Z
    K = solver.common.K
    d = solver.common.d
    trqp_cache = solver.common.trqp_cache_u
    dx = solver.common.dx
    DeltaV = solver.common.DeltaV
    Delta = solver.opts.trust_region_radius           # trust region radius
    solver.stats.is_trustregion_failed = false
    Qtmp = solver.common.Qtmp
    Quu_reg = solver.common.Quu_reg
    # `control_trust_region_scale` is an untyped options field (users may
    # hand it a scalar); `normalize_control_scale!` converts it to a
    # `Matrix{T}` at solver construction, so the assertion below is exact and
    # keeps the whole trqp! call chain statically dispatched (an untyped read
    # would make every stage's trqp! call dynamic and box its arguments).
    control_scale_option =
        solver.opts.control_trust_region_scale::Matrix{eltype(Quu_reg)}
    control_step_scale =
        solver.opts.control_scaling_step_scale::Matrix{eltype(Quu_reg)}
    control_scaling_strategy = solver.opts.control_scaling_strategy
    control_scaling_application = solver.opts.control_scaling_application
    control_scaling_power = solver.opts.control_scaling_power
    control_scaling_min = solver.opts.control_scaling_min
    control_scaling_max = solver.opts.control_scaling_max
    if control_scaling_application === :feedforward && solver.opts.svd_backward_pass
        throw(ArgumentError(
            "control_scaling_application=:feedforward is not supported " *
            "with svd_backward_pass=true.",
        ))
    end

    # Terminal cost-to-go
    S[N].xx .= E[N].xx
    S[N].x .= E[N].x

    k = N-1
    DeltaV .= 0
    while k > 0
        n = state_dim(solver, k)
        m = control_dim(solver, k)

        matmul!(Q[k].x, D[k].fx', S[k+1].x)
        Q[k].x .+= E[k].x

        matmul!(Q[k].u, D[k].fu', S[k+1].x)
        Q[k].u .+= E[k].u

        matmul!(Qtmp.xx, S[k+1].xx, D[k].fx)
        matmul!(Q[k].xx, D[k].fx', Qtmp.xx)
        Q[k].xx .+= E[k].xx

        matmul!(Qtmp.ux, D[k].fu', S[k+1].xx)
        matmul!(Q[k].uu, Qtmp.ux, D[k].fu)
        Q[k].uu .+= E[k].uu

        matmul!(Qtmp.xx, S[k+1].xx, D[k].fx)
        matmul!(Q[k].ux, D[k].fu', Qtmp.xx)
        Q[k].ux .+= E[k].ux

        if solver.opts.dynamics_expansion_order > 1
            contract_add_13_11!(Val(:12), Q[k].xx, S[k+1].x, D[k].fxx)
            contract_add_13_11!(Val(:12), Q[k].ux, S[k+1].x, D[k].fux)
            contract_add_13_11!(Val(:12), Q[k].uu, S[k+1].x, D[k].fuu)
        end

        transpose!(Qtmp.uu, Q[k].uu)
        Q[k].uu .+= Qtmp.uu
        Q[k].uu ./= 2

        uk = control(solver.common.Z[k])
        automatic_control_scaling = _automatic_control_scaling_enabled(
            uk, solver.opts.automatic_control_scaling)
        feedforward_only_scaling =
            control_scaling_application === :feedforward &&
            automatic_control_scaling

        if solver.opts.svd_backward_pass
            U,s,V = svd(Q[k].uu)
            Tfull = trqp_cache.Tfull
            nu = length(Q[k].u)
            r = 0
            @inbounds for i in 1:length(s)
                if s[i] > solver.opts.svd_min_singular_value
                    r += 1
                    for j in 1:size(U,1)
                        Tfull[r,j] = U[j,i]
                    end
                end
            end
            Tr = @view Tfull[1:r, :]
            # d_T = T*d
            d_T = @view trqp_cache.d_T[1:r]
            mul!(d_T, Tr, d[k])
            # Quu_reg_T = T*Quu_reg*T'
            Quu_reg_T = @view trqp_cache.Quu_reg_T[1:r, 1:r]
            Quu_T     = @view trqp_cache.Quu_T[1:r, 1:nu]
            mul!(Quu_T,    Tr, Quu_reg)
            mul!(Quu_reg_T, Quu_T, Tr')
            # H = T*Q[k].uu*T'
            H_T     = @view trqp_cache.H_T[1:r, 1:r]
            mul!(Quu_T, Tr, Q[k].uu)
            mul!(H_T, Quu_T, Tr')
            # g = T*Q[k].u
            g_T = @view trqp_cache.g_T[1:r]
            mul!(g_T, Tr, Q[k].u)
            # D = T*Dscale*T'
            Dscale_T = @view trqp_cache.Dscale_T[1:r, 1:r]
            control_scale = automatic_control_scaling ? _ddp_stage_control_metric!(
                trqp_cache.D_free, control_scale_option, control_step_scale,
                Q[k].uu, uk, solver.opts.automatic_control_scaling,
                control_scaling_strategy, control_scaling_power,
                control_scaling_min, control_scaling_max,
                solver.common.control_scaling_blocks[k],
            ) : control_scale_option
            mul!(Quu_T,    Tr, control_scale)
            mul!(Dscale_T, Quu_T, Tr')
            trqp_status = trqp!(d_T, Quu_reg_T, H_T, g_T, Delta, Dscale_T, trqp_cache)
        else
            Dscale = automatic_control_scaling ? _ddp_stage_control_metric!(
                trqp_cache.Dscale_T, control_scale_option, control_step_scale,
                Q[k].uu, uk, solver.opts.automatic_control_scaling,
                control_scaling_strategy, control_scaling_power,
                control_scaling_min, control_scaling_max,
                solver.common.control_scaling_blocks[k],
            ) : control_scale_option
            trqp_status = trqp!(d[k], Quu_reg, Q[k].uu, Q[k].u, Delta, Dscale, trqp_cache)
            if trqp_status == TR_SOLVED && feedforward_only_scaling
                physical_status = trqp!(
                    trqp_cache.d_free, trqp_cache.Hreg_free,
                    Q[k].uu, Q[k].u, Delta, control_scale_option, trqp_cache,
                )
                if physical_status != TR_SOLVED
                    println(
                        "Physical-feedback TRQP failed! -- stage ", k,
                        " -- status : ", physical_status,
                    )
                    solver.stats.is_trustregion_failed = true
                    return deltaV
                end
                copyto!(Quu_reg, trqp_cache.Hreg_free)
            end
        end

        if trqp_status != TR_SOLVED
            println("TRQP failed! -- stage ", k, " -- status : ", trqp_status)
            solver.stats.is_trustregion_failed = true
            return DeltaV
        end

        if solver.opts.svd_backward_pass
            Quu_chol = cholesky!(Symmetric(Quu_reg_T))
            Tux = @view trqp_cache.Tux[1:r, :]
            Ktmp = @view trqp_cache.Ktmp[1:r, :]
            mul!(Tux, Tr, Q[k].ux)
            ldiv!(Ktmp, Quu_chol, Tux)
            Ktmp .*= -1.0
            mul!(d[k], Tr', d_T)
            mul!(K[k], Tr', Ktmp)
        else
            Quu_chol = cholesky!(Symmetric(Quu_reg))
            ldiv!(K[k], Quu_chol, Q[k].ux)
            K[k] .*= -1.0
            # K[k] .= -(Quu_chol \ Q[k].ux)
        end

        # safeguards
        if solver.opts.safeguard_enabled
            # Allocation-free form of
            #   K .= f*norm(d .+ tol) / max(f*norm(d .+ tol), norm(K*dx)) * K
            # Qtmp.u is free scratch here: the cost-to-go update below
            # overwrites it.
            if feedforward_only_scaling
                Qtmp.u .= trqp_cache.d_free
            else
                Qtmp.u .= d[k]
            end
            Qtmp.u .+= solver.opts.numerical_zero_tolerance
            guarded_norm =
                solver.opts.feedback_gain_safeguard_factor * norm(Qtmp.u)
            mul!(Qtmp.u, K[k], dx[k])
            K[k] .*= guarded_norm / max(guarded_norm, norm(Qtmp.u))
        end

        # Update Cost-to-go
        # S[k].x .= Q[k].x + K[k]' * Q[k].uu * d[k] + K[k]' * Q[k].u + Q[k].ux' * d[k]
        S[k].x .= Q[k].x
        matmul!(Qtmp.u, Q[k].uu, d[k])
        matmul!(S[k].x, K[k]', Qtmp.u, 1.0, 1.0)
        matmul!(S[k].x, K[k]', Q[k].u, 1.0, 1.0)
        matmul!(S[k].x, Q[k].ux', d[k], 1.0, 1.0)

        # S[k].xx .= Q[k].xx + K[k]' * Q[k].uu * K[k] + K[k]' * Q[k].ux + Q[k].ux' * K[k]
        # S[k].xx .= 0.5 * (S[k].xx + S[k].xx')
        S[k].xx .= Q[k].xx
        matmul!(Qtmp.ux, Q[k].uu, K[k])
        matmul!(S[k].xx, K[k]', Qtmp.ux, 1.0, 1.0)
        matmul!(S[k].xx, K[k]', Q[k].ux, 1.0, 1.0)
        matmul!(S[k].xx, Q[k].ux', K[k], 1.0, 1.0)

        # Symmeterize Cost-to-go Hessian
        transpose!(Qtmp.xx, S[k].xx)
        S[k].xx .+= Qtmp.xx
        S[k].xx ./= 2

        DeltaV[k,1] += dot(d[k], Q[k].u)
        DeltaV[k,2] += 0.5 * dot(d[k], Q[k].uu, d[k])

        k -= 1
    end
    return DeltaV
end

function _ddp_unregularized_backwardpass!(solver::DDPSolver)
    common = solver.common
    N = common.N
    E = common.Eerr
    S = common.S
    Q = common.Q
    K = common.K
    d = common.d
    work = common.Qtmp
    Quu = common.Quu_reg

    copyto!(S[N].x, E[N].x)
    copyto!(S[N].xx, E[N].xx)
    fill!(common.DeltaV, zero(eltype(common.DeltaV)))
    for k in N-1:-1:1
        _ddp_action_value_expansion!(
            Q[k], work, E[k], common.D[k], S[k + 1],
            solver.opts.dynamics_expansion_order,
        )
        copyto!(Quu, Q[k].uu)
        factor = cholesky!(Symmetric(Quu); check=false)
        isposdef(factor) || return false

        copyto!(d[k], Q[k].u)
        ldiv!(factor, d[k])
        d[k] .*= -1
        copyto!(K[k], Q[k].ux)
        ldiv!(factor, K[k])
        K[k] .*= -1

        _ddp_update_cost_to_go!(S[k], Q[k], K[k], d[k], work)
        common.DeltaV[k, 1] = dot(d[k], Q[k].u)
        common.DeltaV[k, 2] = 0.5 * dot(d[k], Q[k].uu, d[k])
    end
    return true
end

function _refactorize_final_riccati!(solver::DDPSolver)
    _set_final_riccati_status!(
        solver; attempted=true, success=false, reason=:not_attempted,
    )
    checkpoint = _ddp_value_recursion_checkpoint!(solver.common)
    dynamics_expansion!(solver, solver.common.Z)
    cost_expansion!(solver.obj, solver.common.Efull, solver.common.Z)
    success = _ddp_unregularized_backwardpass!(solver)
    _restore_ddp_value_recursion!(
        solver.common, checkpoint; restore_value=!success,
    )
    _set_final_riccati_status!(
        solver;
        attempted=true,
        success=success,
        reason=success ? :none : :nonpositive_reduced_hessian,
    )
    return success
end

function _finalize_riccati!(solver::DDPSolver)
    if status(solver) != SOLVE_SUCCEEDED
        _set_final_riccati_status!(
            solver; attempted=false, success=false, reason=:solve_not_succeeded,
        )
        return false
    elseif !solver.opts.compute_final_riccati
        _set_final_riccati_status!(
            solver; attempted=false, success=false, reason=:disabled,
        )
        return false
    end
    return _refactorize_final_riccati!(solver)
end

# `control_trust_region_scale!` with the stage's declared scaling blocks. A
# literal `nothing` when there are none: the keyword call on the stored
# `Union{Nothing,Tuple}` value dispatches at runtime and boxes the Hessian view
# and the control. The result is `physical_base` or `destination`, both
# `Matrix{T}`.
@inline function _ddp_stage_control_metric!(destination, physical_base, step_base,
        hessian, control, enabled, strategy, power, lower, upper, blocks)
    metric = blocks === nothing ?
        control_trust_region_scale!(destination, physical_base, step_base, hessian,
            control, enabled, strategy, power, lower, upper; blocks=nothing) :
        control_trust_region_scale!(destination, physical_base, step_base, hessian,
            control, enabled, strategy, power, lower, upper; blocks)
    return metric::typeof(physical_base)
end
