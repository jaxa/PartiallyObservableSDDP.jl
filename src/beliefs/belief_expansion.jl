
function jacobian!(model::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}, J, y, z::AbstractKnotPoint) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}
    z = _belief_knotpoint(model, z)
    # Block assembly only writes nonzero dependencies. The remaining entries
    # must be zero even when the caller supplies an uninitialized/reused buffer.
    fill!(J, zero(eltype(J)))
    zn = model.zn_cache
    settime!(zn, time(z))
    settimestep!(zn, timestep(z))
    setstate!(zn, state(z, Val(:nominal)))
    setcontrol!(zn, control(z, Val(:nominal)))

    # The covariance map depends on f_x and h_x, so its first derivative
    # requires f_xx and h_xx. Noise maps enter directly and require only
    # their first derivatives here.
    jacobian_computation!(model,
                            zn,
                            jacobian_and_derivative!,
                            jacobian!,
                            jacobian_and_derivative!,
                            jacobian!,
                            bandle_expansion!)

    # The covariance derivative routines below consume the intermediate
    # propagation buffers stored on model_dyn_cov.  Forward trial rollouts
    # may have overwritten those buffers at a different knot point, so
    # refresh them from the same z used for this expansion.
    discrete_dynamics!(model.model_dyn_cov, nothing, z)  # buffers only, no output

    # The derivative kernels take dimension-free views (see kernel_data.jl).
    # The cache is borrowed and returned explicitly, not in a do-block, whose
    # closure would capture the map and allocate; the kernel views refill its
    # storage.
    pool = model.model_dyn_cov.workspace_pool
    cache = _borrow_covariance_workspace(pool)
    try
        kcov = _FullCovKernelData(model.model_dyn_cov, cache.kernel_views)
        zi = _BeliefKnotIndex(model.model_dyn_cov, z, cache.kernel_views)
        for k = eachindex(model.model_dyn_cov.obs_schedule.dts)
            # Derivatives of the estimation error covariance.
            jacobian_err_cov!(kcov, zi, k, cache)
            jacobian_est_cov!(kcov, zi, k, cache)

            if k == 1
                replace!(J, kcov.Dn[k], cache, zi)
            else
                chainrule!(J, kcov.Dn[k], cache, zi)
            end
        end
    finally
        _return_covariance_workspace!(pool, cache)
    end
    _project_symmetric_covariance_inputs!(J, z, Nx)
end

function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, model::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}, H, J, y, z::ComponentKnotPoint) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}
    jacobian_and_derivative!(model, H, J, y, z)
end

function jacobian_and_derivative!(model::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}, H, J, y, z::ComponentKnotPoint) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}
    z = _belief_knotpoint(model, z)
    # A first-order-only map rejects this call before touching caller buffers.
    if !_full_second_order_available(model.model_dyn_cov)
        throw(ArgumentError("Second derivatives require derivative_order=2 at construction"))
    end
    # Every branch below assembles only the nonzero blocks. Reused or
    # uninitialized caller buffers must start from zero for both orders.
    fill!(J, zero(eltype(J)))
    fill!(H, zero(eltype(H)))

    zn = model.zn_cache
    settime!(zn, time(z))
    settimestep!(zn, timestep(z))
    setstate!(zn, state(z, Val(:nominal)))
    setcontrol!(zn, control(z, Val(:nominal)))

    jacobian_computation!(model,
                            zn,
                            jacobian_and_derivative!,
                            jacobian_and_derivative!,
                            jacobian_and_derivative!,
                            jacobian_and_derivative!,
                            bandle_expansion!)

    # Keep the model-global covariance propagation buffers coherent with
    # the knot point whose Jacobian/Hessian is being assembled.
    discrete_dynamics!(model.model_dyn_cov, nothing, z)  # buffers only, no output

    # Third-order completion (third_order_expansion.jl), with scratch lent by
    # the pool.
    pool = model.model_dyn_cov.workspace_pool
    third = _third_order_applies(model) ? _lend_third_order_workspace!(pool, model, z) : nothing

    # The cache is borrowed and returned explicitly, not in a do-block, whose
    # closure would capture the map and allocate; the kernel views refill its
    # storage.
    cache = _borrow_covariance_workspace(pool)
    try
        kcov = _FullCovKernelData(model.model_dyn_cov, cache.kernel_views)
        zi = _BeliefKnotIndex(model.model_dyn_cov, z, cache.kernel_views)
        for k = eachindex(model.model_dyn_cov.obs_schedule.dts)
            third_terms = third === nothing ? nothing : _third_order_columns(kcov, zi, k, cache, third)
            # Derivatives of the estimation error covariance.
            jacobian_err_cov!(kcov, zi, k, cache)
            jacobian_derivative_err_cov!(kcov, zi, k, cache)
            jacobian_est_cov!(kcov, zi, k, cache)
            jacobian_derivative_est_cov!(kcov, zi, k, cache)
            third_terms === nothing ||
                _add_third_order_terms!(cache, third_terms..., Nx, Nu)

            if k == 1
                replace!(H, J, kcov.Dn[k], cache, zi)
            else
                chainrule!(H, J, kcov.Dn[k], cache, zi)
            end
        end
        _mirror_mixed_blocks!(H, zi)
    finally
        _return_covariance_workspace!(pool, cache)
    end
    _return_third_order_workspace!(pool, third)
    _project_symmetric_covariance_inputs!(H, J, z, Nx)
end

# A[rows, cols(, pages)] = block, and the gain step of chainrule!, behind a
# function barrier.
@noinline function _copy_covariance_block!(A, block, rows::UnitRange{Int}, cols::UnitRange{Int})
    copyto!(view(A, rows, cols), block)
    return nothing
end
@noinline function _copy_covariance_block!(A, block, rows::UnitRange{Int}, cols::UnitRange{Int}, pages::UnitRange{Int})
    copyto!(view(A, rows, cols, pages), block)
    return nothing
end
@noinline function _chain_gain_sigma_block!(H, dPdKSigma_c, dPdP_i, dPdKP_i, dPdSigma_c,
        rows::UnitRange{Int}, gain::UnitRange{Int}, cols::UnitRange{Int})
    H_dPdKSigma = view(H, rows, gain, cols)
    copyto!(dPdKSigma_c, H_dPdKSigma)
    contract_set_23_21!(Val(:123), H_dPdKSigma, dPdP_i, dPdKSigma_c)
    contract_add_32_31!(Val(:123), H_dPdKSigma, dPdKP_i, dPdSigma_c)
    return nothing
end
@noinline function _chain_gain_block!(J, dPdK_i, dPdK_c, dPdK, dPdP_i, rows, cols)
    J_dPdK = view(J, rows, cols)
    copyto!(dPdK_i, dPdK)
    copyto!(dPdK_c, J_dPdK)
    copyto!(J_dPdK, dPdK)
    mul!(J_dPdK, dPdP_i, dPdK_c, 1.0, 1.0)
    return nothing
end

Base.@constprop :none function replace!(J, D::_ExpansionBlocks, cache::FullCovarianceDerivativeCache, z::_BeliefKnotIndex)
    @unpack dSigmadx, dSigmadSigma, dSigmadu = cache
    @unpack dPdx, dPdSigma, dPdP, dPdu, dPdK = cache

    nx_all = z.nx_all
    idx_xnom = z.x_nominal
    idx_x_err_cov = z.x_err_cov
    idx_x_est_cov = z.x_est_cov
    idx_unom = z.u_nominal
    idx_u_gain = z.u_gain
    has_est_cov = !isempty(idx_x_est_cov)
    has_u_gain = !isempty(idx_u_gain)

    J_dxdx = @view J[idx_xnom, idx_xnom]
    J_dxdu = @view J[idx_xnom, nx_all.+idx_unom]

    J_dSigmadx = @view J[idx_x_err_cov, idx_xnom]
    J_dSigmadSigma = @view J[idx_x_err_cov, idx_x_err_cov]
    J_dSigmadu = @view J[idx_x_err_cov, nx_all.+idx_unom]

    copyto!(J_dxdx, D.fx)
    copyto!(J_dxdu, D.fu)
    copyto!(J_dSigmadx, dSigmadx)
    copyto!(J_dSigmadSigma, dSigmadSigma)
    copyto!(J_dSigmadu, dSigmadu)
    if has_est_cov
        J_dPdx = @view J[idx_x_est_cov, idx_xnom]
        J_dPdSigma = @view J[idx_x_est_cov, idx_x_err_cov]
        J_dPdP = @view J[idx_x_est_cov, idx_x_est_cov]
        J_dPdu = @view J[idx_x_est_cov, nx_all.+idx_unom]
        copyto!(J_dPdx, dPdx)
        copyto!(J_dPdSigma, dPdSigma)
        copyto!(J_dPdP, dPdP)
        copyto!(J_dPdu, dPdu)
        # Gain blocks through a function barrier: views created in these branches
        # of the large kernels would be heap-allocated.
        has_u_gain && _copy_covariance_block!(J, dPdK, idx_x_est_cov, nx_all .+ idx_u_gain)
    end
end

Base.@constprop :none function replace!(H, J, D::_ExpansionBlocks, cache::FullCovarianceDerivativeCache, z::_BeliefKnotIndex)
    replace!(J, D, cache, z)

    @unpack dSigmadxx, dSigmadxSigma, dSigmadSigmaSigma, dSigmadux, dSigmaduSigma, dSigmaduu = cache
    @unpack dPdxx, dPdxSigma, dPdSigmaSigma, dPdxP, dPdux, dPduSigma, dPduP, dPdKx, dPdKP, dPduu, dPdKu, dPdKK = cache

    nx_all = z.nx_all
    idx_xnom = z.x_nominal
    idx_x_err_cov = z.x_err_cov
    idx_x_est_cov = z.x_est_cov
    idx_unom = z.u_nominal
    idx_u_gain = z.u_gain
    has_est_cov = !isempty(idx_x_est_cov)
    has_u_gain = !isempty(idx_u_gain)

    H_dxdxx = @view H[idx_xnom, idx_xnom, idx_xnom]
    H_dxdux = @view H[idx_xnom, nx_all.+idx_unom, idx_xnom]
    H_dxduu = @view H[idx_xnom, nx_all.+idx_unom, nx_all.+idx_unom]

    H_dSigmadxx = @view H[idx_x_err_cov, idx_xnom, idx_xnom]
    H_dSigmadux = @view H[idx_x_err_cov, nx_all.+idx_unom, idx_xnom]
    H_dSigmaduu = @view H[idx_x_err_cov, nx_all.+idx_unom, nx_all.+idx_unom]
    H_dSigmadxSigma = @view H[idx_x_err_cov, idx_xnom, idx_x_err_cov]
    H_dSigmadSigmaSigma = @view H[idx_x_err_cov, idx_x_err_cov, idx_x_err_cov]
    H_dSigmaduSigma = @view H[idx_x_err_cov, nx_all.+idx_unom, idx_x_err_cov]

    copyto!(H_dxdxx, D.fxx)
    copyto!(H_dxdux, D.fux)
    copyto!(H_dxduu, D.fuu)

    copyto!(H_dSigmadxx, dSigmadxx)
    copyto!(H_dSigmadux, dSigmadux)
    copyto!(H_dSigmaduu, dSigmaduu)
    copyto!(H_dSigmadxSigma, dSigmadxSigma)
    copyto!(H_dSigmaduSigma, dSigmaduSigma)
    copyto!(H_dSigmadSigmaSigma, dSigmadSigmaSigma)

    if has_est_cov
        H_dPdxx = @view H[idx_x_est_cov, idx_xnom, idx_xnom]
        H_dPdux = @view H[idx_x_est_cov, nx_all.+idx_unom, idx_xnom]
        H_dPduu = @view H[idx_x_est_cov, nx_all.+idx_unom, nx_all.+idx_unom]
        H_dPdxSigma = @view H[idx_x_est_cov, idx_xnom, idx_x_err_cov]
        H_dPdSigmaSigma = @view H[idx_x_est_cov, idx_x_err_cov, idx_x_err_cov]
        H_dPduSigma = @view H[idx_x_est_cov, nx_all.+idx_unom, idx_x_err_cov]
        H_dPdxP = @view H[idx_x_est_cov, idx_xnom, idx_x_est_cov]
        H_dPduP = @view H[idx_x_est_cov, nx_all.+idx_unom, idx_x_est_cov]
        copyto!(H_dPdxx, dPdxx)
        copyto!(H_dPdux, dPdux)
        copyto!(H_dPduu, dPduu)
        copyto!(H_dPdxSigma, dPdxSigma)
        copyto!(H_dPdSigmaSigma, dPdSigmaSigma)
        copyto!(H_dPduSigma, dPduSigma)
        copyto!(H_dPdxP, dPdxP)
        copyto!(H_dPduP, dPduP)
        if has_u_gain  # through a barrier (see replace! above)
            gain = nx_all .+ idx_u_gain
            _copy_covariance_block!(H, dPdKx, idx_x_est_cov, gain, idx_xnom)
            _copy_covariance_block!(H, dPdKP, idx_x_est_cov, gain, idx_x_est_cov)
            _copy_covariance_block!(H, dPdKu, idx_x_est_cov, gain, nx_all .+ idx_unom)
            _copy_covariance_block!(H, dPdKK, idx_x_est_cov, gain, gain)
        end
    end
end

Base.@constprop :none function chainrule!(J, D::_ExpansionBlocks, cache::FullCovarianceDerivativeCache, z::_BeliefKnotIndex)
    @unpack dSigmadx, dSigmadSigma, dSigmadu = cache
    @unpack dPdx, dPdSigma, dPdP, dPdu, dPdK = cache
    dxdx_i, dxdu_i, dSigmadx_i, dSigmadSigma_i, dSigmadu_i = cache.results_cache_i.dxdx, cache.results_cache_i.dxdu, cache.results_cache_i.dSigmadx, cache.results_cache_i.dSigmadSigma, cache.results_cache_i.dSigmadu
    dPdx_i, dPdSigma_i, dPdP_i, dPdu_i, dPdK_i = cache.results_cache_i.dPdx, cache.results_cache_i.dPdSigma, cache.results_cache_i.dPdP, cache.results_cache_i.dPdu, cache.results_cache_i.dPdK
    dxdx_c, dxdu_c, dSigmadx_c, dSigmadSigma_c, dSigmadu_c = cache.results_cache_c.dxdx, cache.results_cache_c.dxdu, cache.results_cache_c.dSigmadx, cache.results_cache_c.dSigmadSigma, cache.results_cache_c.dSigmadu
    dPdx_c, dPdSigma_c, dPdP_c, dPdu_c, dPdK_c = cache.results_cache_c.dPdx, cache.results_cache_c.dPdSigma, cache.results_cache_c.dPdP, cache.results_cache_c.dPdu, cache.results_cache_c.dPdK

    nx_all = z.nx_all
    idx_xnom = z.x_nominal
    idx_x_err_cov = z.x_err_cov
    idx_x_est_cov = z.x_est_cov
    idx_unom = z.u_nominal
    idx_u_gain = z.u_gain
    has_est_cov = !isempty(idx_x_est_cov)
    has_u_gain = !isempty(idx_u_gain)

    J_dxdx = @view J[idx_xnom, idx_xnom]
    J_dxdu = @view J[idx_xnom, nx_all.+idx_unom]

    J_dSigmadx = @view J[idx_x_err_cov, idx_xnom]
    J_dSigmadSigma = @view J[idx_x_err_cov, idx_x_err_cov]
    J_dSigmadu = @view J[idx_x_err_cov, nx_all.+idx_unom]

    copyto!(dxdx_i, D.fx)
    copyto!(dxdu_i, D.fu)
    copyto!(dSigmadx_i, dSigmadx)
    copyto!(dSigmadSigma_i, dSigmadSigma)
    copyto!(dSigmadu_i, dSigmadu)

    copyto!(dxdx_c, J_dxdx)
    copyto!(dxdu_c, J_dxdu)
    copyto!(dSigmadx_c, J_dSigmadx)
    copyto!(dSigmadSigma_c, J_dSigmadSigma)
    copyto!(dSigmadu_c, J_dSigmadu)

    mul!(J_dxdx, dxdx_i, dxdx_c)
    copyto!(J_dxdu, dxdu_i)
    mul!(J_dxdu, dxdx_i, dxdu_c, 1.0, 1.0)

    mul!(J_dSigmadx, dSigmadx_i, dxdx_c)
    mul!(J_dSigmadx, dSigmadSigma_i, dSigmadx_c, 1.0, 1.0)

    mul!(J_dSigmadSigma, dSigmadSigma_i, dSigmadSigma_c)

    copyto!(J_dSigmadu, dSigmadu)
    mul!(J_dSigmadu, dSigmadSigma_i, dSigmadu_c, 1.0, 1.0)
    mul!(J_dSigmadu, dSigmadx_i, dxdu_c, 1.0, 1.0)

    if has_est_cov
        J_dPdx = @view J[idx_x_est_cov, idx_xnom]
        J_dPdSigma = @view J[idx_x_est_cov, idx_x_err_cov]
        J_dPdP = @view J[idx_x_est_cov, idx_x_est_cov]
        J_dPdu = @view J[idx_x_est_cov, nx_all.+idx_unom]

        copyto!(dPdx_i, dPdx)
        copyto!(dPdSigma_i, dPdSigma)
        copyto!(dPdP_i, dPdP)
        copyto!(dPdu_i, dPdu)
        copyto!(dPdx_c, J_dPdx)
        copyto!(dPdSigma_c, J_dPdSigma)
        copyto!(dPdP_c, J_dPdP)
        copyto!(dPdu_c, J_dPdu)

        mul!(J_dPdx, dPdx_i, dxdx_c)
        mul!(J_dPdx, dPdSigma_i, dSigmadx_c, 1.0, 1.0)
        mul!(J_dPdx, dPdP_i, dPdx_c, 1.0, 1.0)

        mul!(J_dPdSigma, dPdSigma_i, dSigmadSigma_c)
        mul!(J_dPdSigma, dPdP_i, dPdSigma_c, 1.0, 1.0)

        mul!(J_dPdP, dPdP_i, dPdP_c)

        copyto!(J_dPdu, dPdu)
        mul!(J_dPdu, dPdx_i, dxdu_c, 1.0, 1.0)
        mul!(J_dPdu, dPdSigma_i, dSigmadu_c, 1.0, 1.0)
        mul!(J_dPdu, dPdP_i, dPdu_c, 1.0, 1.0)

        # Through a barrier (see replace!).
        has_u_gain && _chain_gain_block!(J, dPdK_i, dPdK_c, dPdK, dPdP_i, idx_x_est_cov, nx_all .+ idx_u_gain)
    end
end

Base.@constprop :none function chainrule!(H, J, D::_ExpansionBlocks, cache::FullCovarianceDerivativeCache{T}, z::_BeliefKnotIndex) where {T}
    chainrule!(J, D, cache, z)

    @unpack dSigmadxx, dSigmadxSigma, dSigmadSigmaSigma, dSigmadux, dSigmaduSigma, dSigmaduu = cache
    @unpack dPdxx, dPdxSigma, dPdSigmaSigma, dPdxP, dPdux, dPduSigma, dPduP, dPdKx, dPdKP, dPduu, dPdKu, dPdKK = cache
    dxdx_i, dxdu_i, dSigmadx_i, dSigmadSigma_i, dSigmadu_i = cache.results_cache_i.dxdx, cache.results_cache_i.dxdu, cache.results_cache_i.dSigmadx, cache.results_cache_i.dSigmadSigma, cache.results_cache_i.dSigmadu
    dPdx_i, dPdSigma_i, dPdP_i, dPdu_i, dPdK_i = cache.results_cache_i.dPdx, cache.results_cache_i.dPdSigma, cache.results_cache_i.dPdP, cache.results_cache_i.dPdu, cache.results_cache_i.dPdK
    dxdx_c, dxdu_c, dSigmadx_c, dSigmadSigma_c, dSigmadu_c = cache.results_cache_c.dxdx, cache.results_cache_c.dxdu, cache.results_cache_c.dSigmadx, cache.results_cache_c.dSigmadSigma, cache.results_cache_c.dSigmadu
    dPdx_c, dPdSigma_c, dPdP_c, dPdu_c, dPdK_c = cache.results_cache_c.dPdx, cache.results_cache_c.dPdSigma, cache.results_cache_c.dPdP, cache.results_cache_c.dPdu, cache.results_cache_c.dPdK

    dxdxx_i, dxdux_i, dxduu_i, dSigmadxx_i, dSigmadux_i, dSigmaduu_i, dSigmadxSigma_i, dSigmaduSigma_i, dSigmadSigmaSigma_i,
    dPdxx_i, dPdux_i, dPduu_i, dPdxSigma_i, dPdSigmaSigma_i, dPduSigma_i, dPdxP_i, dPduP_i, dPdKx_i, dPdKP_i, dPdKu_i, dPdKK_i = cache.results_cache_i.dxdxx, cache.results_cache_i.dxdux, cache.results_cache_i.dxduu, cache.results_cache_i.dSigmadxx, cache.results_cache_i.dSigmadux, cache.results_cache_i.dSigmaduu, cache.results_cache_i.dSigmadxSigma, cache.results_cache_i.dSigmaduSigma, cache.results_cache_i.dSigmadSigmaSigma, cache.results_cache_i.dPdxx, cache.results_cache_i.dPdux, cache.results_cache_i.dPduu, cache.results_cache_i.dPdxSigma, cache.results_cache_i.dPdSigmaSigma, cache.results_cache_i.dPduSigma, cache.results_cache_i.dPdxP, cache.results_cache_i.dPduP, cache.results_cache_i.dPdKx, cache.results_cache_i.dPdKP, cache.results_cache_i.dPdKu, cache.results_cache_i.dPdKK
    dxdxx_c, dxdux_c, dxduu_c, dSigmadxx_c, dSigmadux_c, dSigmaduu_c, dSigmadxSigma_c, dSigmaduSigma_c, dSigmadSigmaSigma_c,
    dPdxx_c, dPdux_c, dPduu_c, dPdxSigma_c, dPdSigmaSigma_c, dPduSigma_c, dPdxP_c, dPduP_c, dPdKx_c, dPdKP_c, dPdKu_c, dPdKK_c = cache.results_cache_c.dxdxx, cache.results_cache_c.dxdux, cache.results_cache_c.dxduu, cache.results_cache_c.dSigmadxx, cache.results_cache_c.dSigmadux, cache.results_cache_c.dSigmaduu, cache.results_cache_c.dSigmadxSigma, cache.results_cache_c.dSigmaduSigma, cache.results_cache_c.dSigmadSigmaSigma, cache.results_cache_c.dPdxx, cache.results_cache_c.dPdux, cache.results_cache_c.dPduu, cache.results_cache_c.dPdxSigma, cache.results_cache_c.dPdSigmaSigma, cache.results_cache_c.dPduSigma, cache.results_cache_c.dPdxP, cache.results_cache_c.dPduP, cache.results_cache_c.dPdKx, cache.results_cache_c.dPdKP, cache.results_cache_c.dPdKu, cache.results_cache_c.dPdKK

    @unpack dxdxx_tmp, dxdux_tmp, dSigmadxx_tmp, dSigmadux_tmp, dSigmadxSigma_tmp, dSigmadSigmaSigma_tmp, dSigmaduSigma_tmp, dPdxx_tmp, dPdux_tmp, dPdxSigma_tmp, dPdSigmaSigma_tmp, dPduSigma_tmp, dPdxP_tmp, dPduP_tmp = cache

    nx_all = z.nx_all
    idx_xnom = z.x_nominal
    idx_x_err_cov = z.x_err_cov
    idx_x_est_cov = z.x_est_cov
    idx_unom = z.u_nominal
    idx_u_gain = z.u_gain
    has_est_cov = !isempty(idx_x_est_cov)
    has_u_gain = !isempty(idx_u_gain)

    H_dxdxx = @view H[idx_xnom, idx_xnom, idx_xnom]
    H_dxdux = @view H[idx_xnom, nx_all.+idx_unom, idx_xnom]
    H_dxduu = @view H[idx_xnom, nx_all.+idx_unom, nx_all.+idx_unom]

    H_dSigmadxx = @view H[idx_x_err_cov, idx_xnom, idx_xnom]
    H_dSigmadux = @view H[idx_x_err_cov, nx_all.+idx_unom, idx_xnom]
    H_dSigmaduu = @view H[idx_x_err_cov, nx_all.+idx_unom, nx_all.+idx_unom]
    H_dSigmadxSigma = @view H[idx_x_err_cov, idx_xnom, idx_x_err_cov]
    H_dSigmadSigmaSigma = @view H[idx_x_err_cov, idx_x_err_cov, idx_x_err_cov]
    H_dSigmaduSigma = @view H[idx_x_err_cov, nx_all.+idx_unom, idx_x_err_cov]

    copyto!(dxdxx_i, D.fxx)
    copyto!(dxdux_i, D.fux)
    copyto!(dxduu_i, D.fuu)

    copyto!(dSigmadxx_i, dSigmadxx)
    copyto!(dSigmadux_i, dSigmadux)
    copyto!(dSigmaduu_i, dSigmaduu)
    copyto!(dSigmadxSigma_i, dSigmadxSigma)
    copyto!(dSigmaduSigma_i, dSigmaduSigma)
    copyto!(dSigmadSigmaSigma_i, dSigmadSigmaSigma)

    copyto!(dxdxx_c, H_dxdxx)
    copyto!(dxdux_c, H_dxdux)
    copyto!(dxduu_c, H_dxduu)

    copyto!(dSigmadxx_c, H_dSigmadxx)
    copyto!(dSigmadux_c, H_dSigmadux)
    copyto!(dSigmaduu_c, H_dSigmaduu)
    copyto!(dSigmadxSigma_c, H_dSigmadxSigma)
    copyto!(dSigmaduSigma_c, H_dSigmaduSigma)
    copyto!(dSigmadSigmaSigma_c, H_dSigmadSigmaSigma)

    # ========= dxdxx ==========
    contract_set_32_21!(Val(:132), dxdxx_tmp, dxdxx_i, dxdx_c)
    contract_set_32_31!(Val(:123), H_dxdxx, dxdxx_tmp, dxdx_c)
    contract_add_23_21!(Val(:123), H_dxdxx, dxdx_i, dxdxx_c)

    # ========= dxdux ==========
    contract_set_32_21!(Val(:132), dxdux_tmp, dxdxx_i, dxdu_c)
    contract_set_32_31!(Val(:123), H_dxdux, dxdux_tmp, dxdx_c)
    contract_add_32_31!(Val(:123), H_dxdux, dxdux_i, dxdx_c)
    contract_add_23_21!(Val(:123), H_dxdux, dxdx_i, dxdux_c)

    # ========= dxduu ==========
    copyto!(H_dxduu, dxduu_i)
    contract_set_32_21!(Val(:132), dxdux_tmp, dxdxx_i, dxdu_c)
    contract_add_32_31!(Val(:123), H_dxduu, dxdux_tmp, dxdu_c)
    contract_add_32_31!(Val(:123), H_dxduu, dxdux_i, dxdu_c)
    contract_add_32_31!(Val(:132), H_dxduu, dxdux_i, dxdu_c)
    contract_add_23_21!(Val(:123), H_dxduu, dxdx_i, dxduu_c)

    # ========= dSigmadxx ==========
    contract_set_32_21!(Val(:132), dSigmadxx_tmp, dSigmadxx_i, dxdx_c)
    contract_set_32_31!(Val(:123), H_dSigmadxx, dSigmadxx_tmp, dxdx_c)
    contract_set_32_21!(Val(:132), dSigmadxSigma_tmp, dSigmadSigmaSigma_i, dSigmadx_c)
    contract_add_32_31!(Val(:123), H_dSigmadxx, dSigmadxSigma_tmp, dSigmadx_c)
    contract_set_32_21!(Val(:132), dSigmadxSigma_tmp, dSigmadxSigma_i, dxdx_c)
    contract_add_32_31!(Val(:123), H_dSigmadxx, dSigmadxSigma_tmp, dSigmadx_c)
    contract_add_32_31!(Val(:132), H_dSigmadxx, dSigmadxSigma_tmp, dSigmadx_c)
    contract_add_23_21!(Val(:123), H_dSigmadxx, dSigmadx_i, dxdxx_c)
    contract_add_23_21!(Val(:123), H_dSigmadxx, dSigmadSigma_i, dSigmadxx_c)

    # ========= dSigmadxSigma ==========
    contract_set_32_21!(Val(:132), dSigmadxSigma_tmp, dSigmadxSigma_i, dxdx_c)
    contract_set_32_31!(Val(:123), H_dSigmadxSigma, dSigmadxSigma_tmp, dSigmadSigma_c)
    contract_set_32_21!(Val(:132), dSigmadxSigma_tmp, dSigmadSigmaSigma_i, dSigmadx_c)
    contract_add_32_31!(Val(:123), H_dSigmadxSigma, dSigmadxSigma_tmp, dSigmadSigma_c)
    contract_add_23_21!(Val(:123), H_dSigmadxSigma, dSigmadSigma_i, dSigmadxSigma_c)

    # ========= dSigmadSigmaSigma ==========
    contract_set_32_21!(Val(:132), dSigmadSigmaSigma_tmp, dSigmadSigmaSigma_i, dSigmadSigma_c)
    contract_set_32_31!(Val(:123), H_dSigmadSigmaSigma, dSigmadSigmaSigma_tmp, dSigmadSigma_c)
    contract_add_23_21!(Val(:123), H_dSigmadSigmaSigma, dSigmadSigma_i, dSigmadSigmaSigma_c)

    # ========= dSigmadux ==========
    contract_set_32_21!(Val(:132), dSigmadux_tmp, dSigmadxx_i, dxdu_c)
    contract_set_32_31!(Val(:123), H_dSigmadux, dSigmadux_tmp, dxdx_c)
    contract_set_32_21!(Val(:132), dSigmaduSigma_tmp, dSigmadSigmaSigma_i, dSigmadu_c)
    contract_add_32_31!(Val(:123), H_dSigmadux, dSigmaduSigma_tmp, dSigmadx_c)
    contract_set_32_21!(Val(:132), dSigmaduSigma_tmp, dSigmadxSigma_i, dxdu_c)
    contract_add_32_31!(Val(:123), H_dSigmadux, dSigmaduSigma_tmp, dSigmadx_c)
    contract_set_32_21!(Val(:132), dSigmadxSigma_tmp, dSigmadxSigma_i, dxdx_c)
    contract_add_32_31!(Val(:132), H_dSigmadux, dSigmadxSigma_tmp, dSigmadu_c)
    contract_add_32_31!(Val(:123), H_dSigmadux, dSigmaduSigma_i, dSigmadx_c)
    contract_add_32_31!(Val(:123), H_dSigmadux, dSigmadux_i, dxdx_c)
    contract_add_23_21!(Val(:123), H_dSigmadux, dSigmadx_i, dxdux_c)
    contract_add_23_21!(Val(:123), H_dSigmadux, dSigmadSigma_i, dSigmadux_c)

    # ========= dSigmaduu ==========
    copyto!(H_dSigmaduu, dSigmaduu_i)
    contract_set_32_21!(Val(:132), dSigmadux_tmp, dSigmadxx_i, dxdu_c)
    contract_add_32_31!(Val(:123), H_dSigmaduu, dSigmadux_tmp, dxdu_c)
    contract_set_32_21!(Val(:132), dSigmaduSigma_tmp, dSigmadSigmaSigma_i, dSigmadu_c)
    contract_add_32_31!(Val(:123), H_dSigmaduu, dSigmaduSigma_tmp, dSigmadu_c)
    contract_set_32_21!(Val(:132), dSigmaduSigma_tmp, dSigmadxSigma_i, dxdu_c)
    contract_add_32_31!(Val(:123), H_dSigmaduu, dSigmaduSigma_tmp, dSigmadu_c)
    contract_add_32_31!(Val(:132), H_dSigmaduu, dSigmaduSigma_tmp, dSigmadu_c)
    contract_add_32_31!(Val(:123), H_dSigmaduu, dSigmaduSigma_i, dSigmadu_c)
    contract_add_32_31!(Val(:132), H_dSigmaduu, dSigmaduSigma_i, dSigmadu_c)
    contract_add_32_31!(Val(:123), H_dSigmaduu, dSigmadux_i, dxdu_c)
    contract_add_32_31!(Val(:132), H_dSigmaduu, dSigmadux_i, dxdu_c)
    contract_add_23_21!(Val(:123), H_dSigmaduu, dSigmadx_i, dxduu_c)
    contract_add_23_21!(Val(:123), H_dSigmaduu, dSigmadSigma_i, dSigmaduu_c)

    # ========= dSigmaduSigma ==========
    contract_set_32_21!(Val(:132), dSigmaduSigma_tmp, dSigmadxSigma_i, dxdu_c)
    contract_set_32_31!(Val(:123), H_dSigmaduSigma, dSigmaduSigma_tmp, dSigmadSigma_c)
    contract_set_32_21!(Val(:132), dSigmaduSigma_tmp, dSigmadSigmaSigma_i, dSigmadu_c)
    contract_add_32_31!(Val(:123), H_dSigmaduSigma, dSigmaduSigma_tmp, dSigmadSigma_c)
    contract_add_32_31!(Val(:123), H_dSigmaduSigma, dSigmaduSigma_i, dSigmadSigma_c)
    contract_add_23_21!(Val(:123), H_dSigmaduSigma, dSigmadSigma_i, dSigmaduSigma_c)

    if has_est_cov
        H_dPdxx = @view H[idx_x_est_cov, idx_xnom, idx_xnom]
        H_dPdux = @view H[idx_x_est_cov, nx_all.+idx_unom, idx_xnom]
        H_dPduu = @view H[idx_x_est_cov, nx_all.+idx_unom, nx_all.+idx_unom]
        H_dPdxSigma = @view H[idx_x_est_cov, idx_xnom, idx_x_err_cov]
        H_dPdSigmaSigma = @view H[idx_x_est_cov, idx_x_err_cov, idx_x_err_cov]
        H_dPduSigma = @view H[idx_x_est_cov, nx_all.+idx_unom, idx_x_err_cov]
        H_dPdxP = @view H[idx_x_est_cov, idx_xnom, idx_x_est_cov]
        H_dPduP = @view H[idx_x_est_cov, nx_all.+idx_unom, idx_x_est_cov]

        copyto!(dPdxx_i, dPdxx)
        copyto!(dPdux_i, dPdux)
        copyto!(dPduu_i, dPduu)
        copyto!(dPdxSigma_i, dPdxSigma)
        copyto!(dPdSigmaSigma_i, dPdSigmaSigma)
        copyto!(dPduSigma_i, dPduSigma)
        copyto!(dPdxP_i, dPdxP)
        copyto!(dPduP_i, dPduP)

        copyto!(dPdxx_c, H_dPdxx)
        copyto!(dPdux_c, H_dPdux)
        copyto!(dPduu_c, H_dPduu)
        copyto!(dPdxSigma_c, H_dPdxSigma)
        copyto!(dPdSigmaSigma_c, H_dPdSigmaSigma)
        copyto!(dPduSigma_c, H_dPduSigma)
        copyto!(dPdxP_c, H_dPdxP)
        copyto!(dPduP_c, H_dPduP)

        # ========= dPdxx ==========
        contract_set_32_21!(Val(:132), dPdxx_tmp, dPdxx_i, dxdx_c)
        contract_set_32_31!(Val(:123), H_dPdxx, dPdxx_tmp, dxdx_c)
        contract_set_32_21!(Val(:132), dPdxSigma_tmp, dPdSigmaSigma_i, dSigmadx_c)
        contract_add_32_31!(Val(:123), H_dPdxx, dPdxSigma_tmp, dSigmadx_c)
        contract_set_32_21!(Val(:132), dPdxSigma_tmp, dPdxSigma_i, dxdx_c)
        contract_add_32_31!(Val(:123), H_dPdxx, dPdxSigma_tmp, dSigmadx_c)
        contract_add_32_31!(Val(:132), H_dPdxx, dPdxSigma_tmp, dSigmadx_c)
        contract_set_32_21!(Val(:132), dPdxP_tmp, dPdxP_i, dxdx_c)
        contract_add_32_31!(Val(:123), H_dPdxx, dPdxP_tmp, dPdx_c)
        contract_add_32_31!(Val(:132), H_dPdxx, dPdxP_tmp, dPdx_c)
        contract_add_23_21!(Val(:123), H_dPdxx, dPdx_i, dxdxx_c)
        contract_add_23_21!(Val(:123), H_dPdxx, dPdSigma_i, dSigmadxx_c)
        contract_add_23_21!(Val(:123), H_dPdxx, dPdP_i, dPdxx_c)

        # ========= dPdxSigma ==========
        contract_set_32_21!(Val(:132), dPdxSigma_tmp, dPdxSigma_i, dxdx_c)
        contract_set_32_31!(Val(:123), H_dPdxSigma, dPdxSigma_tmp, dSigmadSigma_c)
        contract_set_32_21!(Val(:132), dPdxSigma_tmp, dPdSigmaSigma_i, dSigmadx_c)
        contract_add_32_31!(Val(:123), H_dPdxSigma, dPdxSigma_tmp, dSigmadSigma_c)
        contract_set_32_21!(Val(:132), dPdxP_tmp, dPdxP_i, dxdx_c)
        contract_add_32_31!(Val(:123), H_dPdxSigma, dPdxP_tmp, dPdSigma_c)
        contract_add_23_21!(Val(:123), H_dPdxSigma, dPdSigma_i, dSigmadxSigma_c)
        contract_add_23_21!(Val(:123), H_dPdxSigma, dPdP_i, dPdxSigma_c)

        # ========= dPdSigmaSigma ==========
        contract_set_32_21!(Val(:132), dPdSigmaSigma_tmp, dPdSigmaSigma_i, dSigmadSigma_c)
        contract_set_32_31!(Val(:123), H_dPdSigmaSigma, dPdSigmaSigma_tmp, dSigmadSigma_c)
        contract_add_23_21!(Val(:123), H_dPdSigmaSigma, dPdSigma_i, dSigmadSigmaSigma_c)
        contract_add_23_21!(Val(:123), H_dPdSigmaSigma, dPdP_i, dPdSigmaSigma_c)

        # ========= dPdxP ==========
        contract_set_32_21!(Val(:132), dPdxP_tmp, dPdxP_i, dxdx_c)
        contract_set_32_31!(Val(:123), H_dPdxP, dPdxP_tmp, dPdP_c)
        contract_add_23_21!(Val(:123), H_dPdxP, dPdP_i, dPdxP_c)

        # ========= dPdux ==========
        contract_set_32_21!(Val(:132), dPdux_tmp, dPdxx_i, dxdu_c)
        contract_set_32_31!(Val(:123), H_dPdux, dPdux_tmp, dxdx_c)
        contract_set_32_21!(Val(:132), dPduSigma_tmp, dPdSigmaSigma_i, dSigmadu_c)
        contract_add_32_31!(Val(:123), H_dPdux, dPduSigma_tmp, dSigmadx_c)
        contract_set_32_21!(Val(:132), dPduSigma_tmp, dPdxSigma_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPdux, dPduSigma_tmp, dSigmadx_c)
        contract_set_32_21!(Val(:132), dPdxSigma_tmp, dPdxSigma_i, dxdx_c)
        contract_add_32_31!(Val(:132), H_dPdux, dPdxSigma_tmp, dSigmadu_c)
        contract_set_32_21!(Val(:132), dPduP_tmp, dPdxP_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPdux, dPduP_tmp, dPdx_c)
        contract_set_32_21!(Val(:132), dPdxP_tmp, dPdxP_i, dxdx_c)
        contract_add_32_31!(Val(:132), H_dPdux, dPdxP_tmp, dPdu_c)
        contract_add_32_31!(Val(:123), H_dPdux, dPduSigma_i, dSigmadx_c)
        contract_add_32_31!(Val(:123), H_dPdux, dPdux_i, dxdx_c)
        contract_add_32_31!(Val(:123), H_dPdux, dPduP_i, dPdx_c)
        contract_add_23_21!(Val(:123), H_dPdux, dPdx_i, dxdux_c)
        contract_add_23_21!(Val(:123), H_dPdux, dPdSigma_i, dSigmadux_c)
        contract_add_23_21!(Val(:123), H_dPdux, dPdP_i, dPdux_c)

        # ========= dPduu ==========
        copyto!(H_dPduu, dPduu_i)
        contract_set_32_21!(Val(:132), dPdux_tmp, dPdxx_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPdux_tmp, dxdu_c)
        contract_set_32_21!(Val(:132), dPduSigma_tmp, dPdSigmaSigma_i, dSigmadu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPduSigma_tmp, dSigmadu_c)
        contract_set_32_21!(Val(:132), dPduSigma_tmp, dPdxSigma_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPduSigma_tmp, dSigmadu_c)
        contract_add_32_31!(Val(:132), H_dPduu, dPduSigma_tmp, dSigmadu_c)
        contract_set_32_21!(Val(:132), dPduP_tmp, dPdxP_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPduP_tmp, dPdu_c)
        contract_add_32_31!(Val(:132), H_dPduu, dPduP_tmp, dPdu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPduSigma_i, dSigmadu_c)
        contract_add_32_31!(Val(:132), H_dPduu, dPduSigma_i, dSigmadu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPdux_i, dxdu_c)
        contract_add_32_31!(Val(:132), H_dPduu, dPdux_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPduu, dPduP_i, dPdu_c)
        contract_add_32_31!(Val(:132), H_dPduu, dPduP_i, dPdu_c)
        contract_add_23_21!(Val(:123), H_dPduu, dPdx_i, dxduu_c)
        contract_add_23_21!(Val(:123), H_dPduu, dPdSigma_i, dSigmaduu_c)
        contract_add_23_21!(Val(:123), H_dPduu, dPdP_i, dPduu_c)

        # ========= dPduSigma ==========
        contract_set_32_21!(Val(:132), dPduSigma_tmp, dPdxSigma_i, dxdu_c)
        contract_set_32_31!(Val(:123), H_dPduSigma, dPduSigma_tmp, dSigmadSigma_c)
        contract_set_32_21!(Val(:132), dPduSigma_tmp, dPdSigmaSigma_i, dSigmadu_c)
        contract_add_32_31!(Val(:123), H_dPduSigma, dPduSigma_tmp, dSigmadSigma_c)
        contract_set_32_21!(Val(:132), dPduP_tmp, dPdxP_i, dxdu_c)
        contract_add_32_31!(Val(:123), H_dPduSigma, dPduP_tmp, dPdSigma_c)
        contract_add_32_31!(Val(:123), H_dPduSigma, dPduSigma_i, dSigmadSigma_c)
        contract_add_32_31!(Val(:123), H_dPduSigma, dPduP_i, dPdSigma_c)
        contract_add_23_21!(Val(:123), H_dPduSigma, dPdSigma_i, dSigmaduSigma_c)
        contract_add_23_21!(Val(:123), H_dPduSigma, dPdP_i, dPduSigma_c)

        # ========= dPduP ==========
        contract_set_32_21!(Val(:132), dPduP_tmp, dPdxP_i, dxdu_c)
        contract_set_32_31!(Val(:123), H_dPduP, dPduP_tmp, dPdP_c)
        contract_add_32_31!(Val(:123), H_dPduP, dPduP_i, dPdP_c)
        contract_add_23_21!(Val(:123), H_dPduP, dPdP_i, dPduP_c)

        if has_u_gain
            H_dPdKx = @view H[idx_x_est_cov, nx_all.+idx_u_gain, idx_xnom]
            H_dPdKP = @view H[idx_x_est_cov, nx_all.+idx_u_gain, idx_x_est_cov]
            H_dPdKu = @view H[idx_x_est_cov, nx_all.+idx_u_gain, nx_all.+idx_unom]
            H_dPdKK = @view H[idx_x_est_cov, nx_all.+idx_u_gain, nx_all.+idx_u_gain]
            copyto!(dPdKx_i, dPdKx)
            copyto!(dPdKP_i, dPdKP)
            copyto!(dPdKu_i, dPdKu)
            copyto!(dPdKK_i, dPdKK)
            copyto!(dPdKx_c, H_dPdKx)
            copyto!(dPdKP_c, H_dPdKP)
            copyto!(dPdKu_c, H_dPdKu)
            copyto!(dPdKK_c, H_dPdKK)

            # ========= dPdKx ==========
            contract_set_32_31!(Val(:123), H_dPdKx, dPdKx_i, dxdx_c)
            contract_add_32_31!(Val(:123), H_dPdKx, dPdKP_i, dPdx_c)
            contract_set_32_21!(Val(:132), dPdxP_tmp, dPdxP_i, dxdx_c)
            contract_add_32_31!(Val(:132), H_dPdKx, dPdxP_tmp, dPdK_c)
            contract_add_23_21!(Val(:123), H_dPdKx, dPdP_i, dPdKx_c)

            # ========= dPdKP ==========
            contract_set_23_21!(Val(:123), H_dPdKP, dPdP_i, dPdKP_c)
            contract_add_32_31!(Val(:123), H_dPdKP, dPdKP_i, dPdP_c)

            # ========= dPdKu ==========
            copyto!(H_dPdKu, dPdKu_i)
            contract_add_32_31!(Val(:123), H_dPdKu, dPdKx_i, dxdu_c)
            contract_add_32_31!(Val(:123), H_dPdKu, dPdKP_i, dPdu_c)
            contract_set_32_21!(Val(:132), dPduP_tmp, dPdxP_i, dxdu_c)
            contract_add_32_31!(Val(:132), H_dPdKu, dPduP_tmp, dPdK_c)
            contract_add_32_31!(Val(:132), H_dPdKu, dPduP_i, dPdK_c)
            contract_add_23_21!(Val(:123), H_dPdKu, dPdP_i, dPdKu_c)

            # ========= dPdKK ==========
            copyto!(H_dPdKK, dPdKK_i)
            contract_add_32_31!(Val(:123), H_dPdKK, dPdKP_i, dPdK_c)
            contract_add_32_31!(Val(:132), H_dPdKK, dPdKP_i, dPdK_c)
            contract_add_23_21!(Val(:123), H_dPdKK, dPdP_i, dPdKK_c)

            # ========= dPdKSigma ==========
            # Zero within one substep (P is linear in P and its gain and
            # covariance terms do not interact); across substeps the gain meets
            # the error covariance through the accumulated P. dPdKP_c is free
            # here and has the shape of this block.
            # Through a barrier: a view created here would be heap-allocated.
            _chain_gain_sigma_block!(H, dPdKP_c, dPdP_i, dPdKP_i, dPdSigma_c,
                idx_x_est_cov, nx_all .+ idx_u_gain, idx_x_err_cov)
        end
    end
end

Base.@constprop :none function jacobian_est_cov!(model::_FullCovKernelData{T}, z::_BeliefKnotIndex{T}, k::Int, cache::FullCovarianceDerivativeCache{T}) where {T}
    # Dimensions come from the arrays (see full_kernel_data.jl).
    Nx = size(first(model.Dn).fx, 1)
    Nu = size(first(model.Dn).fu, 2)
    Nw = size(first(model.Fn).F, 2)
    Nobs = length(model.ny)
    # intermediate tensors
    @unpack P, K = cache
    @unpack dP, PS, SdP, Sx, Su, PSx, PSu, dPdK, dPdKP, dPdKx, dPdKu, dPdKK = cache
    @unpack DuP, Dudelta, Sdelta = cache
    @unpack dPtmpdx, dPdSigma, dPtmpdu, dPtmpdxx, dPtmpdux, dPtmpduu, dPdxSigma, dPdSigmaSigma, dPduSigma = cache
    @unpack dSigmadx, dSigmadu, dSigmadxx, dSigmadux, dSigmaduu, dGammadx, dGammadu, dGammadxx, dGammadux, dGammaduu, dSigmapredx, dSigmapredu = cache
    @unpack LambdaDx, SigmanLambdaDx, DxLambda, DxLambdaSigman, dLambdadx, dLambdadu, dSigmadSigma, dLambdadSigma, dSigmadSigmaLambdaDx, dLambdadSigmaDx, dSigmadxLambdaDx, dLambdadxDx, LambdaDxx, dSigmaduLambdaDx, dLambdaduDx, LambdaDux, SigmandLambdadSigmaDx, SigmandLambdadxDx, SigmanLambdaDxx, SigmandLambdaduDx, SigmanLambdaDux, dSigmadSigmaSigma, dSigmadxSigma, dSigmaduSigma = cache
    @unpack DxxLambda, DuxLambda, DxxLambdaSigman, DuxLambdaSigman, DxdLambdadx, DxdLambdadu, DxdLambdadSigma, DxdLambdadxSigman, DxdLambdaduSigman, DxdLambdadSigmaSigman, DxLambdadSigmadx, DxLambdadSigmadu, DxLambdadSigmadSigma = cache
    @unpack dPdx, dPdP, dPdu, dPdxx, dPdux, dPduu, dPdxP, dPduP = cache

    # preparation
    P = model.P_hat_next[k]
    Sigmanext = model.P_tilde_next[k+1]
    S = model.S[k]
    D = model.Dn[k]
    copyto!(K, z.K) # feedback gain

    mul!(PS, P, S', 1.0, 0.0)
    contract_set_24_21!(Val(:1234), SdP, S, dP)

    Sx .= D.fxx
    @fastloop for i in axes(D.fux, 1), j in axes(D.fux, 2), k in axes(D.fux, 3)
        Su[i, k, j] = D.fux[i, j, k]
    end

    contract_add_32_21!(Val(:132), Sx, D.fux, K)
    contract_add_32_31!(Val(:132), Su, D.fuu, K)

    contract_set_23_22!(Val(:123), PSx, P, Sx)
    contract_set_23_22!(Val(:123), PSu, P, Su)

    outer_set_22!(Val(:1342), dPdK, D.fu, PS)
    outer_add_22!(Val(:4123), dPdK, PS, D.fu)

    @unpack dPtmpdx_, dPdSigma_, dPtmpdu_ = cache

    fill!(dPtmpdx, 0.0)
    fill!(dPdSigma, 0.0)
    fill!(dPtmpdu, 0.0)

    for j = 1:Nobs
        # No measurement means no estimate-covariance contribution. Derivative
        # scratch for this sensor may still contain a previous substep's values.
        model.obs_schedule.obs_available[k,j] || continue
        Gamma = model.Gamma[k][j]
        PXi = model.PXi[k][j]
        SigmaGamma = model.P_tilde_nGamma[k][j]

        PXiSigmaGamma = cache.PXiSigmaGamma[j]
        GammaPXi = cache.GammaPXi[j]
        dPXi = cache.dPXi[j]
        dGammatmpdx, dGammatmpdu = dGammadx[j], dGammadu[j]
        dSigmaGammadx = cache.dSigmaGammadx[j]
        dSigmaGammadu = cache.dSigmaGammadu[j]
        dSigmaGammadSigma = cache.dSigmaGammadSigma[j]
        PXidSigmaGammadSigma = cache.PXidSigmaGammadSigma[j]

        SigmaGammadPXi = cache.SigmaGammadPXi[j]
        mul!(PXiSigmaGamma, PXi, SigmaGamma', 1.0, 0.0)
        mul!(GammaPXi, Gamma, PXi, 1.0, 0.0)

        contract_set_32_21!(Val(:132), dSigmaGammadx, dSigmadx, Gamma)
        contract_add_23_21!(Val(:123), dSigmaGammadx, Sigmanext, dGammatmpdx)
        contract_set_32_21!(Val(:132), dSigmaGammadu, dSigmadu, Gamma)
        contract_add_23_21!(Val(:123), dSigmaGammadu, Sigmanext, dGammatmpdu)
        contract_set_42_21!(Val(:1342), dSigmaGammadSigma, dSigmadSigma, Gamma)

        contract_set_24_22!(Val(:1234), PXidSigmaGammadSigma, PXi, dSigmaGammadSigma)
        contract_set_24_21!(Val(:1234), SigmaGammadPXi, SigmaGamma, dPXi)

        contract_set_32_21!(Val(:132), dPtmpdx_, dSigmaGammadx, PXiSigmaGamma)
        contract_add_23_12!(Val(:123), dPtmpdx_, PXiSigmaGamma, dSigmaGammadx)

        contract_set_42_22!(Val(:1342), dPdSigma_, SigmaGammadPXi, SigmaGamma)
        contract_add_42_21!(Val(:1342), dPdSigma_, dSigmaGammadSigma, PXiSigmaGamma)
        contract_add_24_12!(Val(:2134), dPdSigma_, PXiSigmaGamma, dSigmaGammadSigma)
        sym4_first2!(dPdSigma_)

        contract_set_32_21!(Val(:132), dPtmpdu_, dSigmaGammadu, PXiSigmaGamma)
        contract_add_23_12!(Val(:123), dPtmpdu_, PXiSigmaGamma, dSigmaGammadu)

        dPtmpdx .+= dPtmpdx_
        dPdSigma .+= dPdSigma_
        dPtmpdu .+= dPtmpdu_
    end

    contract_set_32_21!(Val(:132), dPdx, Sx, PS)
    contract_add_23_12!(Val(:123), dPdx, PS, Sx)
    outer_set_22!(Val(:1324), dPdP, S, S)
    outer_add_22!(Val(:2314), dPdP, S, S)
    contract_set_32_21!(Val(:132), dPdu, Su, PS)
    contract_add_23_12!(Val(:123), dPdu, PS, Su)

    dPdP .*= 0.5
    dPdx .+= dPtmpdx
    dPdu .+= dPtmpdu
end

Base.@constprop :none function jacobian_derivative_est_cov!(model::_FullCovKernelData{T}, z::_BeliefKnotIndex{T}, k::Int, cache::FullCovarianceDerivativeCache{T}) where {T}
    # Dimensions come from the arrays (see full_kernel_data.jl).
    Nx = size(first(model.Dn).fx, 1)
    Nu = size(first(model.Dn).fu, 2)
    Nw = size(first(model.Fn).F, 2)
    Nobs = length(model.ny)
    # intermediate tensors
    @unpack P, K = cache
    @unpack dP, PS, SdP, Sx, Su, PSx, PSu, dPdK, dPdKP, dPdKx, dPdKu, dPdKK = cache
    @unpack DuP, Dudelta, Sdelta = cache
    @unpack dPtmpdx, dPdSigma, dPtmpdu, dPtmpdxx, dPtmpdux, dPtmpduu, dPdxSigma, dPdSigmaSigma, dPduSigma = cache
    @unpack dSigmadx, dSigmadu, dSigmadxx, dSigmadux, dSigmaduu, dGammadx, dGammadu, dGammadxx, dGammadux, dGammaduu, dSigmapredx, dSigmapredu = cache
    @unpack LambdaDx, SigmanLambdaDx, DxLambda, DxLambdaSigman, dLambdadx, dLambdadu, dSigmadSigma, dLambdadSigma, dSigmadSigmaLambdaDx, dLambdadSigmaDx, dSigmadxLambdaDx, dLambdadxDx, LambdaDxx, dSigmaduLambdaDx, dLambdaduDx, LambdaDux, SigmandLambdadSigmaDx, SigmandLambdadxDx, SigmanLambdaDxx, SigmandLambdaduDx, SigmanLambdaDux, dSigmadSigmaSigma, dSigmadxSigma, dSigmaduSigma = cache
    @unpack DxxLambda, DuxLambda, DxxLambdaSigman, DuxLambdaSigman, DxdLambdadx, DxdLambdadu, DxdLambdadSigma, DxdLambdadxSigman, DxdLambdaduSigman, DxdLambdadSigmaSigman, DxLambdadSigmadx, DxLambdadSigmadu, DxLambdadSigmadSigma = cache
    @unpack dPdx, dPdP, dPdu, dPdxx, dPdux, dPduu, dPdxP, dPduP = cache

    # preparation
    P = model.P_hat_next[k]
    Sigmanext = model.P_tilde_next[k+1]
    S = model.S[k]
    D = model.Dn[k]
    copyto!(K, z.K) # feedback gain

    outer_set_22!(Val(:1324), DuP, D.fu, P)
    outer_set_22!(Val(:1324), Dudelta, D.fu, model.Inx) # D.fu[a,c] * model.Inx[d,b]

    outer_set_42!(Val(:163425), dPdKK, DuP, D.fu)
    outer_add_42!(Val(:145623), dPdKK, DuP, D.fu)

    outer_set_42!(Val(:153426), dPdKP, Dudelta, S)
    outer_add_24!(Val(:152436), dPdKP, S, Dudelta)
    outer_add_42!(Val(:253416), dPdKP, Dudelta, S)
    outer_add_24!(Val(:251436), dPdKP, S, Dudelta)
    dPdKP .*= 0.5

    outer_set_32!(Val(:13542), dPdKx, D.fux, PS)
    outer_add_23!(Val(:13425), dPdKx, D.fu, PSx)
    outer_add_32!(Val(:41523), dPdKx, PSx, D.fu)
    outer_add_23!(Val(:41235), dPdKx, PS, D.fux)

    outer_set_32!(Val(:13542), dPdKu, D.fuu, PS)
    outer_add_23!(Val(:13425), dPdKu, D.fu, PSu)
    outer_add_32!(Val(:41523), dPdKu, PSu, D.fu)
    outer_add_23!(Val(:41235), dPdKu, PS, D.fuu)

    @unpack dPtmpdx_, dPdSigma_, dPtmpdu_, dPtmpdxx_, dPtmpdux_, dPtmpduu_, dPdxSigma_, dPdSigmaSigma_, dPduSigma_ = cache

    fill!(dPtmpdxx, 0.0)
    fill!(dPtmpdux, 0.0)
    fill!(dPtmpduu, 0.0)
    fill!(dPdxSigma, 0.0)
    fill!(dPdSigmaSigma, 0.0)
    fill!(dPduSigma, 0.0)

    for j = 1:Nobs
        model.obs_schedule.obs_available[k,j] || continue
        Gamma = model.Gamma[k][j]
        PXi = model.PXi[k][j]
        SigmaGamma = model.P_tilde_nGamma[k][j]

        PXiSigmaGamma = cache.PXiSigmaGamma[j]
        dPXi = cache.dPXi[j]
        dGammatmpdx, dGammatmpdu, dGammatmpdxx, dGammatmpdux, dGammatmpduu = dGammadx[j], dGammadu[j], dGammadxx[j], dGammadux[j], dGammaduu[j]
        dSigmaGammadx = cache.dSigmaGammadx[j]
        dSigmaGammadu = cache.dSigmaGammadu[j]
        dSigmaGammadxx = cache.dSigmaGammadxx[j]
        dSigmaGammadux = cache.dSigmaGammadux[j]
        dSigmaGammaduu = cache.dSigmaGammaduu[j]
        dSigmaGammadxSigma = cache.dSigmaGammadxSigma[j]
        dSigmaGammadSigmaSigma = cache.dSigmaGammadSigmaSigma[j]
        dSigmaGammaduSigma = cache.dSigmaGammaduSigma[j]
        dSigmaGammadSigma = cache.dSigmaGammadSigma[j]

        SigmaGammadPXi = cache.SigmaGammadPXi[j]
        dPXiSigmaGamma = cache.dPXiSigmaGamma[j]
        PXidSigmaGammadx = cache.PXidSigmaGammadx[j]
        PXidSigmaGammadu = cache.PXidSigmaGammadu[j]
        PXidSigmaGammadSigma = cache.PXidSigmaGammadSigma[j]

        contract_set_42_21!(Val(:1342), dSigmaGammadxx, dSigmadxx, Gamma)
        contract_add_33_21!(Val(:1324), dSigmaGammadxx, dSigmadx, dGammatmpdx)
        contract_add_33_21!(Val(:1423), dSigmaGammadxx, dSigmadx, dGammatmpdx)
        contract_add_24_21!(Val(:1234), dSigmaGammadxx, Sigmanext, dGammatmpdxx)

        contract_set_42_21!(Val(:1342), dSigmaGammadux, dSigmadux, Gamma)
        contract_add_33_21!(Val(:1324), dSigmaGammadux, dSigmadu, dGammatmpdx)
        contract_add_33_21!(Val(:1423), dSigmaGammadux, dSigmadx, dGammatmpdu)
        contract_add_24_21!(Val(:1234), dSigmaGammadux, Sigmanext, dGammatmpdux)

        contract_set_52_21!(Val(:13452), dSigmaGammadxSigma, dSigmadxSigma, Gamma)
        contract_add_43_21!(Val(:14523), dSigmaGammadxSigma, dSigmadSigma, dGammatmpdx)

        contract_set_52_21!(Val(:13452), dSigmaGammaduSigma, dSigmaduSigma, Gamma)
        contract_add_43_21!(Val(:14523), dSigmaGammaduSigma, dSigmadSigma, dGammatmpdu)

        contract_set_62_21!(Val(:134562), dSigmaGammadSigmaSigma, dSigmadSigmaSigma, Gamma)

        contract_set_42_21!(Val(:1342), dSigmaGammaduu, dSigmaduu, Gamma)
        contract_add_33_21!(Val(:1324), dSigmaGammaduu, dSigmadu, dGammatmpdu)
        contract_add_33_21!(Val(:1423), dSigmaGammaduu, dSigmadu, dGammatmpdu)
        contract_add_24_21!(Val(:1234), dSigmaGammaduu, Sigmanext, dGammatmpduu)

        contract_set_42_22!(Val(:1342), dPXiSigmaGamma, dPXi, SigmaGamma)
        contract_set_23_22!(Val(:123), PXidSigmaGammadx, PXi, dSigmaGammadx)
        contract_set_23_22!(Val(:123), PXidSigmaGammadu, PXi, dSigmaGammadu)

        # Assemble these Hessians directly; preceding contractions
        # of these same outputs would be overwritten in full.
        _rebuild_quadratic_covariance_hessians!(
            dPtmpdxx_, dPtmpdux_, dPtmpduu_,
            dSigmaGammadx, dSigmaGammadu, dSigmaGammadxx, dSigmaGammadux, dSigmaGammaduu,
            SigmaGamma, PXiSigmaGamma, PXidSigmaGammadx, PXidSigmaGammadu,
        )

        contract_set_52_21!(Val(:13452), dPdxSigma_, dSigmaGammadxSigma, PXiSigmaGamma)
        contract_add_34_21!(Val(:13245), dPdxSigma_, dSigmaGammadx, dPXiSigmaGamma)
        contract_add_34_12!(Val(:23145), dPdxSigma_, PXidSigmaGammadx, dSigmaGammadSigma)
        contract_add_43_21!(Val(:14523), dPdxSigma_, dSigmaGammadSigma, PXidSigmaGammadx)
        contract_add_43_22!(Val(:14523), dPdxSigma_, SigmaGammadPXi, dSigmaGammadx)
        contract_add_25_12!(Val(:21345), dPdxSigma_, PXiSigmaGamma, dSigmaGammadxSigma)
        sym5_first2!(dPdxSigma_)

        contract_set_52_21!(Val(:13452), dPduSigma_, dSigmaGammaduSigma, PXiSigmaGamma)
        contract_add_34_21!(Val(:13245), dPduSigma_, dSigmaGammadu, dPXiSigmaGamma)
        contract_add_34_12!(Val(:23145), dPduSigma_, PXidSigmaGammadu, dSigmaGammadSigma)
        contract_add_43_21!(Val(:14523), dPduSigma_, dSigmaGammadSigma, PXidSigmaGammadu)
        contract_add_43_22!(Val(:14523), dPduSigma_, SigmaGammadPXi, dSigmaGammadu)
        contract_add_25_12!(Val(:21345), dPduSigma_, PXiSigmaGamma, dSigmaGammaduSigma)
        sym5_first2!(dPduSigma_)

        contract_set_44_21!(Val(:156234), dPdSigmaSigma_, dSigmaGammadSigma, dPXiSigmaGamma)
        contract_add_44_22!(Val(:156234), dPdSigmaSigma_, SigmaGammadPXi, dSigmaGammadSigma)
        contract_add_62_21!(Val(:134562), dPdSigmaSigma_, dSigmaGammadSigmaSigma, PXiSigmaGamma)
        contract_add_44_21!(Val(:134256), dPdSigmaSigma_, dSigmaGammadSigma, dPXiSigmaGamma)
        contract_add_44_21!(Val(:134256), dPdSigmaSigma_, dSigmaGammadSigma, PXidSigmaGammadSigma)
        contract_add_44_22!(Val(:234156), dPdSigmaSigma_, SigmaGammadPXi, dSigmaGammadSigma)
        contract_add_44_12!(Val(:256134), dPdSigmaSigma_, PXidSigmaGammadSigma, dSigmaGammadSigma)
        contract_add_26_12!(Val(:213456), dPdSigmaSigma_, PXiSigmaGamma, dSigmaGammadSigmaSigma)
        sym6_first2!(dPdSigmaSigma_)

        dPtmpdxx .+= dPtmpdxx_
        dPtmpdux .+= dPtmpdux_
        dPtmpduu .+= dPtmpduu_
        dPdxSigma .+= dPdxSigma_
        dPdSigmaSigma .+= dPdSigmaSigma_
        dPduSigma .+= dPduSigma_

    end

    contract_set_33_21!(Val(:1324), dPdxx, Sx, PSx)
    contract_add_33_21!(Val(:1423), dPdxx, Sx, PSx)
    contract_set_33_21!(Val(:1324), dPdux, Su, PSx)
    contract_add_33_21!(Val(:1423), dPdux, Sx, PSu)
    contract_set_33_21!(Val(:1324), dPduu, Su, PSu)
    contract_add_33_21!(Val(:1423), dPduu, Su, PSu)

    outer_set_32!(Val(:14325), dPdxP, Sx, S)
    outer_add_23!(Val(:14253), dPdxP, S, Sx)
    outer_add_32!(Val(:24315), dPdxP, Sx, S)
    outer_add_23!(Val(:24153), dPdxP, S, Sx)
    outer_set_32!(Val(:14325), dPduP, Su, S)
    outer_add_23!(Val(:14253), dPduP, S, Su)
    outer_add_32!(Val(:24315), dPduP, Su, S)
    outer_add_23!(Val(:24153), dPduP, S, Su)

    dPdxP .*= 0.5
    dPduP .*= 0.5
    dPdxx .+= dPtmpdxx
    dPdux .+= dPtmpdux
    dPduu .+= dPtmpduu
end

Base.@constprop :none function jacobian_err_cov!(model::_FullCovKernelData{T}, z::_BeliefKnotIndex{T}, k::Int, cache::FullCovarianceDerivativeCache{T}) where {T}
    # Dimensions come from the arrays (see full_kernel_data.jl).
    Nx = size(first(model.Dn).fx, 1)
    Nu = size(first(model.Dn).fu, 2)
    Nw = size(first(model.Fn).F, 2)
    Nobs = length(model.ny)
    @unpack Sigma, dGdx_tmp, dGdu_tmp = cache
    @unpack dLambdadxSigmanext_tmp, dLambdaduSigmanext_tmp = cache
    @unpack LambdaDx, SigmanLambdaDx, DxLambda, DxLambdaSigman = cache
    @unpack dGamma1dx, dGamma1du, dGamma2dx, dGamma2du, dGamma3dx, dGamma3du, dGamma1dxx, dGamma1dux, dGamma1duu, dGamma2dxx, dGamma2dux, dGamma2duu, dGamma3dxx, dGamma3dux, dGamma3duu = cache
    @unpack dGdx, dGdu, dGdxx, dGdux, dGduu = cache
    @unpack dLambdadSigma = cache
    @unpack dGammadx, dGammadu, dGammadxx, dGammadux, dGammaduu = cache
    @unpack dSigmadx, dSigmadu, dSigmadSigma, dSigmadxx, dSigmadux, dSigmaduu = cache

    @unpack F2xDx, F2xDu, F2xxDx, F2xxDu = cache
    @unpack dG1dx, dG1du, dG2dx, dG2du, dG1dxx, dG1dux, dG1duu, dG2dxx, dG2dux, dG2duu = cache

    @unpack DxxSigma, DuxSigma, dSigmapredx, dSigmapredu, dSigmapredxLambda, dSigmapreduLambda, dLambdadx, dLambdadu, dLambdapostdx, dLambdapostdu, dSigmapredxx, dSigmapredux, dSigmapreduu, dLambdadxx, dLambdadux, dLambdaduu, dSigmaLambdapredxx, dSigmaLambdapredux, dSigmaLambdapreduu = cache
    @unpack DxF1, DxF1x, DxF1u, DxxF1, DuxF1, FxDx, FxDu = cache
    @unpack FxxDuDu, FxDuu, FxxDu, FxxDuDx, FxDux, FxxDx, FxxDxDx, FxDxx = cache
    @unpack dLambdadxSigmanext, dLambdaduSigmanext, dLambdadSigmaSigmanext, dLambdadxSigmanextdLambdadxSigmanext, dLambdaduSigmanextdLambdadxSigmanext, dLambdaduSigmanextdLambdaduSigmanext, dLambdadxxSigmanext, dLambdaduxSigmanext, dLambdaduuSigmanext = cache

    # preparation
    Sigma = model.P_tilde_next[k]
    Sigmanext = model.P_tilde_next[k+1]
    D = model.Dn[k]
    G = model.G[k]
    F1 = model.Fn[k]
    F2 = model.Fn[k+1]
    Lambdapre = model.Lambdapre[k]
    dt_sqrt = sqrt(model.obs_schedule.dts[k] / 2.0)
    ny = model.ny

    contract_set_32_31!(Val(:123), F2xDx, F2.Fx, D.fx)
    contract_set_32_31!(Val(:123), F2xDu, F2.Fx, D.fu)

    contract_set_32_21!(Val(:132), dG1dx, D.fxx, F1.F)
    contract_add_23_21!(Val(:123), dG1dx, D.fx, F1.Fx)

    contract_set_32_31!(Val(:132), dG1du, D.fux, F1.F)
    contract_add_23_21!(Val(:123), dG1du, D.fx, F1.Fu)

    contract_set_32_21!(Val(:123), DxxSigma, D.fxx, Sigma)
    contract_set_32_31!(Val(:123), DuxSigma, D.fux, Sigma)

    dG1dx .*= dt_sqrt
    dG1du .*= dt_sqrt

    dG2dx .= F2xDx .* dt_sqrt
    dG2du .= (F2xDu .+ F2.Fu) .* dt_sqrt

    @views selectdim(dGdx, 2, 1:Nw) .= dG1dx
    @views selectdim(dGdx, 2, Nw+1:2*Nw) .= dG2dx
    @views selectdim(dGdu, 2, 1:Nw) .= dG1du
    @views selectdim(dGdu, 2, Nw+1:2*Nw) .= dG2du

    contract_set_32_32!(Val(:132), dSigmapredx, DxxSigma, D.fx)
    contract_add_23_23!(Val(:123), dSigmapredx, D.fx, DxxSigma)
    contract_add_32_22!(Val(:132), dSigmapredx, dGdx, G)
    contract_add_23_22!(Val(:123), dSigmapredx, G, dGdx)

    contract_set_32_32!(Val(:132), dSigmapredu, DuxSigma, D.fx)
    contract_add_23_23!(Val(:123), dSigmapredu, D.fx, DuxSigma)
    contract_add_32_22!(Val(:132), dSigmapredu, dGdu, G)
    contract_add_23_22!(Val(:123), dSigmapredu, G, dGdu)

    contract_set_32_21!(Val(:132), dSigmapredxLambda, dSigmapredx, Lambdapre)
    contract_set_32_21!(Val(:132), dSigmapreduLambda, dSigmapredu, Lambdapre)

    contract_set_23_11!(Val(:123), dLambdadx, Lambdapre, dSigmapredxLambda; alpha=-1.0)
    contract_set_23_11!(Val(:123), dLambdadu, Lambdapre, dSigmapreduLambda; alpha=-1.0)

    # Each substep starts with the prediction derivative. Unobserved steps
    # must not reuse the previous observation's posterior derivative.
    copyto!(dLambdapostdx, dLambdadx)
    copyto!(dLambdapostdu, dLambdadu)

    for iobs = 1:Nobs
        if !model.obs_schedule.obs_available[k,iobs]
            continue
        end
        idx = model.obs_schedule.obs_indices[k,iobs]

        dU_bar_dx = cache.dU_bar_dx[iobs]
        dU_bar_du = cache.dU_bar_du[iobs]
        dGamma4dx = cache.dGamma4dx[iobs]
        dGamma4du = cache.dGamma4du[iobs]

        HxDx = cache.HxDx[iobs]
        HxDxx = cache.HxDxx[iobs]
        HxxDx = cache.HxxDx[iobs]
        HxxDxDx = cache.HxxDxDx[iobs]
        HxDux = cache.HxDux[iobs]
        HxxDu = cache.HxxDu[iobs]
        HxxDxDu = cache.HxxDxDu[iobs]
        RxDx = cache.RxDx[iobs]
        RxDu = cache.RxDu[iobs]

        WinvC = cache.WinvC[iobs]
        WinvRxDx = cache.WinvRxDx[iobs]
        WinvRxDu = cache.WinvRxDu[iobs]

        # 1st order
        dCdx = cache.dCdx[iobs]
        dCdu = cache.dCdu[iobs]
        dHdx = cache.dHdx[iobs]
        dHdu = cache.dHdu[iobs]
        dWdx = cache.dWdx[iobs]
        dWdu = cache.dWdu[iobs]

        ## intermediate tensor
        CWx = cache.CWx[iobs]
        CWu = cache.CWu[iobs]
        WinvHxDx = cache.WinvHxDx[iobs]
        WinvHxDxF1 = cache.WinvHxDxF1[iobs]
        HxDxF1 = cache.HxDxF1[iobs]
        WinvCHx = cache.WinvCHx[iobs]
        WinvChx = cache.WinvChx[iobs]
        Winvhx = cache.Winvhx[iobs]
        HxF = cache.HxF[iobs]
        WinvCHu = cache.WinvCHu[iobs]
        WinvCHxDx = cache.WinvCHxDx[iobs]
        WinvRsqrt = cache.WinvRsqrt[iobs]
        WinvCRsqrt_x = cache.WinvCRsqrt_x[iobs]
        WinvhxF = cache.WinvhxF[iobs]

        Rsqrt_x = cache.Rsqrt_x[iobs]

        Winv = cache.Winv[iobs]
        Rsqrt = cache.Rsqrt[iobs]

        H = model.Hs[iobs][idx]
        W = model.Rs[iobs][idx]

        _full_observation_noise_factors!(Winv, Rsqrt, W.R)

        C = H.hx

        for a = 1:Nx
            @views _chol_tangent_from_symmetric!(Rsqrt_x[:,:,a], Rsqrt, W.Rx[:,:,a])
        end

        ## intermediate tensor
        mul!(HxDx, H.hx, D.fx, 1.0, 0.0)
        mul!(WinvC, Winv, C, 1.0, 0.0)
        mul!(WinvHxDx, Winv, HxDx, 1.0, 0.0)
        mul!(WinvHxDxF1, WinvHxDx, F1.F, 1.0, 0.0)
        mul!(HxDxF1, HxDx, F1.F, 1.0, 0.0)
        mul!(DxF1, D.fx, F1.F, 1.0, 0.0)

        mul!(WinvChx, WinvC', H.hx, 1.0, 0.0)
        mul!(Winvhx, Winv, H.hx, 1.0, 0.0)
        mul!(WinvCHxDx, WinvC', HxDx, 1.0, 0.0)
        mul!(WinvRsqrt, Winv, Rsqrt, 1.0, 0.0)
        mul!(WinvhxF, Winvhx, F2.F, 1.0, 0.0)
        mul!(HxF, H.hx, F2.F, 1.0, 0.0)

        contract_set_23_21!(Val(:123), HxDxx, H.hx, D.fxx)
        contract_set_32_31!(Val(:123), HxxDx, H.hxx, D.fx)
        contract_set_32_31!(Val(:123), HxxDu, H.hxx, D.fu)
        contract_set_32_21!(Val(:123), HxxDxDx, HxxDx, D.fx)
        contract_set_23_21!(Val(:132), HxDux, H.hx, D.fux)
        contract_set_32_21!(Val(:132), HxxDxDu, HxxDu, D.fx)
        contract_set_32_31!(Val(:123), RxDx, W.Rx, D.fx)
        contract_set_32_31!(Val(:123), RxDu, W.Rx, D.fu)

        contract_set_23_21!(Val(:123), WinvRxDx, Winv, RxDx)
        contract_set_23_21!(Val(:123), WinvRxDu, Winv, RxDu)

        dCdx .= HxxDx
        dCdu .= HxxDu

        dHdx .= HxDxx .+ HxxDxDx
        dHdu .= HxDux .+ HxxDxDu

        contract_set_32_21!(Val(:132), dWdx, WinvRxDx, Winv; alpha=-1.0)
        contract_set_32_21!(Val(:132), dWdu, WinvRxDu, Winv; alpha=-1.0)

        ## intermediate tensor
        contract_set_23_11!(Val(:123), CWx, C, dWdx)
        contract_set_23_11!(Val(:123), CWu, C, dWdu)

        contract_set_23_11!(Val(:123), WinvCHx, WinvC, dHdx)
        contract_set_23_11!(Val(:123), WinvCHu, WinvC, dHdu)
        contract_set_32_21!(Val(:132), DxxF1, D.fxx, F1.F)
        contract_set_32_31!(Val(:123), DuxF1, D.fux, F1.F)

        contract_set_32_31!(Val(:123), FxDx, F2.Fx, D.fx)
        contract_set_32_31!(Val(:123), FxDu, F2.Fx, D.fu)
        # The end-of-substep noise F2(x⁺(z), u) also depends on the control directly.
        FxDu .+= F2.Fu
        contract_set_23_11!(Val(:123), WinvCRsqrt_x, WinvC, Rsqrt_x)

        # 1st order
        contract_set_32_11!(Val(:132), dU_bar_dx, dCdx, WinvC)
        contract_add_32_21!(Val(:132), dU_bar_dx, CWx, C)
        contract_add_23_11!(Val(:123), dU_bar_dx, WinvC, dCdx)

        contract_set_32_11!(Val(:132), dU_bar_du, dCdu, WinvC)
        contract_add_32_21!(Val(:132), dU_bar_du, CWu, C)
        contract_add_23_11!(Val(:123), dU_bar_du, WinvC, dCdu)

        contract_set_32_11!(Val(:132), dGamma1dx, dCdx, WinvHxDx)
        contract_add_32_21!(Val(:132), dGamma1dx, CWx, HxDx)
        contract_add_23_11!(Val(:123), dGamma1dx, WinvC, dHdx)

        contract_set_32_11!(Val(:132), dGamma1du, dCdu, WinvHxDx)
        contract_add_32_21!(Val(:132), dGamma1du, CWu, HxDx)
        contract_add_23_11!(Val(:123), dGamma1du, WinvC, dHdu)

        contract_set_32_11!(Val(:132), dGamma2dx, dCdx, WinvHxDxF1)
        contract_add_32_21!(Val(:132), dGamma2dx, CWx, HxDxF1)
        contract_add_32_21!(Val(:132), dGamma2dx, WinvCHx, F1.F)
        contract_add_23_21!(Val(:123), dGamma2dx, WinvCHxDx, F1.Fx)

        contract_set_32_11!(Val(:132), dGamma2du, dCdu, WinvHxDxF1)
        contract_add_32_21!(Val(:132), dGamma2du, CWu, HxDxF1)
        contract_add_32_21!(Val(:132), dGamma2du, WinvCHu, F1.F)
        contract_add_23_21!(Val(:123), dGamma2du, WinvCHxDx, F1.Fu)

        contract_set_23_11!(Val(:123), WinvCHx, WinvC, HxxDx)
        contract_set_23_11!(Val(:123), WinvCHu, WinvC, HxxDu)

        contract_set_32_11!(Val(:132), dGamma3dx, dCdx, WinvhxF)
        contract_add_32_21!(Val(:132), dGamma3dx, CWx, HxF)
        contract_add_32_21!(Val(:132), dGamma3dx, WinvCHx, F2.F)
        contract_add_23_21!(Val(:123), dGamma3dx, WinvChx, FxDx)

        contract_set_32_11!(Val(:132), dGamma3du, dCdu, WinvhxF)
        contract_add_32_21!(Val(:132), dGamma3du, CWu, HxF)
        contract_add_32_21!(Val(:132), dGamma3du, WinvCHu, F2.F)
        contract_add_23_21!(Val(:123), dGamma3du, WinvChx, FxDu)

        contract_set_32_11!(Val(:132), dGamma4dx, dCdx, WinvRsqrt)
        contract_add_32_21!(Val(:132), dGamma4dx, CWx, Rsqrt)
        contract_add_32_31!(Val(:123), dGamma4dx, WinvCRsqrt_x, D.fx)

        contract_set_32_11!(Val(:132), dGamma4du, dCdu, WinvRsqrt)
        contract_add_32_21!(Val(:132), dGamma4du, CWu, Rsqrt)
        contract_add_32_31!(Val(:123), dGamma4du, WinvCRsqrt_x, D.fu)

        dGamma2dx .*= dt_sqrt
        dGamma2du .*= dt_sqrt
        dGamma3dx .*= dt_sqrt
        dGamma3du .*= dt_sqrt

        dLambdapostdx .+= dU_bar_dx
        dLambdapostdu .+= dU_bar_du
        @views selectdim(dGammadx[iobs], 2, 1:Nx) .= dGamma1dx
        @views selectdim(dGammadx[iobs], 2, Nx+1:Nx+Nw) .= dGamma2dx
        @views selectdim(dGammadx[iobs], 2, Nx+Nw+1:Nx+2*Nw) .= dGamma3dx
        @views selectdim(dGammadx[iobs], 2, Nx+2*Nw+1:Nx+2*Nw+ny[iobs]) .= dGamma4dx
        @views selectdim(dGammadu[iobs], 2, 1:Nx) .= dGamma1du
        @views selectdim(dGammadu[iobs], 2, Nx+1:Nx+Nw) .= dGamma2du
        @views selectdim(dGammadu[iobs], 2, Nx+Nw+1:Nx+2*Nw) .= dGamma3du
        @views selectdim(dGammadu[iobs], 2, Nx+2*Nw+1:Nx+2*Nw+ny[iobs]) .= dGamma4du
    end
    if model.planning
        @views _combine_observation_signals!(dGammadx, model.obs_schedule.obs_available[k,:], Nx+2*Nw)
        @views _combine_observation_signals!(dGammadu, model.obs_schedule.obs_available[k,:], Nx+2*Nw)
    end

    mul!(LambdaDx, Lambdapre, D.fx, 1.0, 0.0)
    mul!(SigmanLambdaDx, Sigmanext, LambdaDx, 1.0, 0.0)
    mul!(DxLambda, D.fx', Lambdapre, 1.0, 0.0)
    mul!(DxLambdaSigman, DxLambda, Sigmanext, 1.0, 0.0)

    outer_set_22!(Val(:1432), dSigmadSigma, SigmanLambdaDx, DxLambdaSigman)
    outer_add_22!(Val(:2431), dSigmadSigma, SigmanLambdaDx, DxLambdaSigman)
    dSigmadSigma .*= 0.5

    #intermediate tensors
    outer_set_22!(Val(:1342), dLambdadSigma, LambdaDx, DxLambda)
    outer_add_22!(Val(:2341), dLambdadSigma, LambdaDx, DxLambda)
    dLambdadSigma .*= -0.5

    contract_set_32_21!(Val(:132), dLambdadxSigmanext, dLambdapostdx, Sigmanext)
    contract_set_32_21!(Val(:132), dLambdaduSigmanext, dLambdapostdu, Sigmanext)

    contract_set_23_21!(Val(:123), dSigmadx, Sigmanext, dLambdadxSigmanext; alpha=-1.0)
    contract_set_23_21!(Val(:123), dSigmadu, Sigmanext, dLambdaduSigmanext; alpha=-1.0)
end

Base.@constprop :none function jacobian_derivative_err_cov!(model::_FullCovKernelData{T}, z::_BeliefKnotIndex{T}, k::Int, cache::FullCovarianceDerivativeCache{T}) where {T}
    # Dimensions come from the arrays (see full_kernel_data.jl).
    Nx = size(first(model.Dn).fx, 1)
    Nu = size(first(model.Dn).fu, 2)
    Nw = size(first(model.Fn).F, 2)
    Nobs = length(model.ny)
    @unpack Sigma, dGdx_tmp, dGdu_tmp = cache
    @unpack dLambdadxSigmanext_tmp, dLambdaduSigmanext_tmp = cache
    @unpack LambdaDx, SigmanLambdaDx, DxLambda, DxLambdaSigman = cache
    @unpack dGamma1dx, dGamma1du, dGamma2dx, dGamma2du, dGamma3dx, dGamma3du, dGamma1dxx, dGamma1dux, dGamma1duu, dGamma2dxx, dGamma2dux, dGamma2duu, dGamma3dxx, dGamma3dux, dGamma3duu = cache
    @unpack dGdx, dGdu, dGdxx, dGdux, dGduu = cache
    @unpack dLambdadSigma = cache
    @unpack dGammadx, dGammadu, dGammadxx, dGammadux, dGammaduu = cache
    @unpack dSigmadx, dSigmadu, dSigmadxx, dSigmadux, dSigmaduu = cache

    @unpack F2xDx, F2xDu, F2xxDx, F2xxDu = cache
    @unpack dG1dx, dG1du, dG2dx, dG2du, dG1dxx, dG1dux, dG1duu, dG2dxx, dG2dux, dG2duu = cache

    @unpack DxxSigma, DuxSigma, dSigmapredx, dSigmapredu, dSigmapredxLambda, dSigmapreduLambda, dLambdadx, dLambdadu, dSigmapredxx, dSigmapredux, dSigmapreduu, dLambdadxx, dLambdadux, dLambdaduu, dSigmaLambdapredxx, dSigmaLambdapredux, dSigmaLambdapreduu = cache
    @unpack DxF1, DxF1x, DxF1u, DxxF1, DuxF1, FxDx, FxDu = cache
    @unpack FxxDuDu, FxDuu, FxxDu, FxxDuDx, FxDux, FxxDx, FxxDxDx, FxDxx = cache
    @unpack dLambdadxSigmanext, dLambdaduSigmanext, dLambdadSigmaSigmanext, dLambdadxSigmanextdLambdadxSigmanext, dLambdaduSigmanextdLambdadxSigmanext, dLambdaduSigmanextdLambdaduSigmanext, dLambdadxxSigmanext, dLambdaduxSigmanext, dLambdaduuSigmanext = cache
    @unpack LambdaDx, SigmanLambdaDx, DxLambda, DxLambdaSigman, dLambdadx, dLambdadu, dSigmadSigma, dLambdadSigma, dSigmadSigmaLambdaDx, dLambdadSigmaDx, dSigmadxLambdaDx, dLambdadxDx, LambdaDxx, dSigmaduLambdaDx, dLambdaduDx, LambdaDux, SigmandLambdadSigmaDx, SigmandLambdadxDx, SigmanLambdaDxx, SigmandLambdaduDx, SigmanLambdaDux, dSigmadSigmaSigma, dSigmadxSigma, dSigmaduSigma = cache
    @unpack DxxLambda, DuxLambda, DxxLambdaSigman, DuxLambdaSigman, DxdLambdadx, DxdLambdadu, DxdLambdadSigma, DxdLambdadxSigman, DxdLambdaduSigman, DxdLambdadSigmaSigman, DxLambdadSigmadx, DxLambdadSigmadu, DxLambdadSigmadSigma = cache

    # preparation
    Sigma = model.P_tilde_next[k]
    Sigmanext = model.P_tilde_next[k+1]
    D = model.Dn[k]
    G = model.G[k]
    F1 = model.Fn[k]
    F2 = model.Fn[k+1]
    Lambdapre = model.Lambdapre[k]
    dt_sqrt = sqrt(model.obs_schedule.dts[k] / 2.0)
    ny = model.ny

    # Second derivatives of G1 = f_x * F(x, u) and
    # G2 = F(f(x, u), u). Third derivatives of f are intentionally omitted.
    @inbounds for a in 1:Nx, w in 1:Nw, p in 1:Nx, q in 1:Nx
        value_g1 = zero(eltype(dG1dxx))
        value_g2 = zero(eltype(dG2dxx))
        for i in 1:Nx
            value_g1 += D.fxx[a, i, p] * F1.Fx[i, w, q]
            value_g1 += D.fxx[a, i, q] * F1.Fx[i, w, p]
            value_g1 += D.fx[a, i] * F1.Fxx[i, w, p, q]
            value_g2 += F2.Fx[a, w, i] * D.fxx[i, p, q]
            for j in 1:Nx
                value_g2 += F2.Fxx[a, w, i, j] * D.fx[i, p] * D.fx[j, q]
            end
        end
        dG1dxx[a, w, p, q] = value_g1
        dG2dxx[a, w, p, q] = value_g2
    end

    @inbounds for a in 1:Nx, w in 1:Nw, r in 1:Nu, p in 1:Nx
        value_g1 = zero(eltype(dG1dux))
        value_g2 = zero(eltype(dG2dux))
        for i in 1:Nx
            value_g1 += D.fux[a, r, i] * F1.Fx[i, w, p]
            value_g1 += D.fxx[a, i, p] * F1.Fu[i, w, r]
            value_g1 += D.fx[a, i] * F1.Fux[i, w, r, p]
            value_g2 += F2.Fux[a, w, r, i] * D.fx[i, p]
            value_g2 += F2.Fx[a, w, i] * D.fux[i, r, p]
            for j in 1:Nx
                value_g2 += F2.Fxx[a, w, i, j] * D.fu[i, r] * D.fx[j, p]
            end
        end
        dG1dux[a, w, r, p] = value_g1
        dG2dux[a, w, r, p] = value_g2
    end

    @inbounds for a in 1:Nx, w in 1:Nw, r in 1:Nu, s in 1:Nu
        value_g1 = zero(eltype(dG1duu))
        value_g2 = F2.Fuu[a, w, r, s]
        for i in 1:Nx
            value_g1 += D.fux[a, r, i] * F1.Fu[i, w, s]
            value_g1 += D.fux[a, s, i] * F1.Fu[i, w, r]
            value_g1 += D.fx[a, i] * F1.Fuu[i, w, r, s]
            value_g2 += F2.Fux[a, w, s, i] * D.fu[i, r]
            value_g2 += F2.Fux[a, w, r, i] * D.fu[i, s]
            value_g2 += F2.Fx[a, w, i] * D.fuu[i, r, s]
            for j in 1:Nx
                value_g2 += F2.Fxx[a, w, i, j] * D.fu[i, r] * D.fu[j, s]
            end
        end
        dG1duu[a, w, r, s] = value_g1
        dG2duu[a, w, r, s] = value_g2
    end

    dG1dxx .*= dt_sqrt
    dG1dux .*= dt_sqrt
    dG1duu .*= dt_sqrt
    dG2dxx .*= dt_sqrt
    dG2dux .*= dt_sqrt
    dG2duu .*= dt_sqrt

    @views selectdim(dGdxx, 2, 1:Nw) .= dG1dxx
    @views selectdim(dGdxx, 2, Nw+1:2*Nw) .= dG2dxx
    @views selectdim(dGdux, 2, 1:Nw) .= dG1dux
    @views selectdim(dGdux, 2, Nw+1:2*Nw) .= dG2dux
    @views selectdim(dGduu, 2, 1:Nw) .= dG1duu
    @views selectdim(dGduu, 2, Nw+1:2*Nw) .= dG2duu

    copyto!(dGdx_tmp, dGdx)
    copyto!(dGdu_tmp, dGdu)

    contract_set_33_32!(Val(:1423), dSigmapredxx, DxxSigma, D.fxx)
    contract_add_33_32!(Val(:1324), dSigmapredxx, DxxSigma, D.fxx)
    contract_add_42_22!(Val(:1342), dSigmapredxx, dGdxx, G)
    contract_add_33_22!(Val(:1423), dSigmapredxx, dGdx_tmp, dGdx)
    contract_add_33_22!(Val(:1324), dSigmapredxx, dGdx_tmp, dGdx)
    contract_add_24_22!(Val(:1234), dSigmapredxx, G, dGdxx)

    contract_set_33_33!(Val(:1423), dSigmapredux, D.fxx, DuxSigma)
    contract_add_33_32!(Val(:1324), dSigmapredux, DuxSigma, D.fxx)
    contract_add_42_22!(Val(:1342), dSigmapredux, dGdux, G)
    contract_add_33_22!(Val(:1324), dSigmapredux, dGdu, dGdx)
    contract_add_33_22!(Val(:1423), dSigmapredux, dGdx, dGdu)
    contract_add_24_22!(Val(:1234), dSigmapredux, G, dGdux)

    contract_set_33_33!(Val(:1324), dSigmapreduu, DuxSigma, D.fux)
    contract_add_33_33!(Val(:1423), dSigmapreduu, DuxSigma, D.fux)
    contract_add_42_22!(Val(:1342), dSigmapreduu, dGduu, G)
    contract_add_33_22!(Val(:1423), dSigmapreduu, dGdu_tmp, dGdu)
    contract_add_33_22!(Val(:1324), dSigmapreduu, dGdu_tmp, dGdu)
    contract_add_24_22!(Val(:1234), dSigmapreduu, G, dGduu)

    contract_set_42_21!(Val(:1342), dSigmaLambdapredxx, dSigmapredxx, Lambdapre)
    contract_set_42_21!(Val(:1342), dSigmaLambdapredux, dSigmapredux, Lambdapre)
    contract_set_42_21!(Val(:1342), dSigmaLambdapreduu, dSigmapreduu, Lambdapre)

    contract_set_24_11!(Val(:1234), dLambdadxx, Lambdapre, dSigmaLambdapredxx; alpha=-1.0)
    contract_add_33_21!(Val(:1324), dLambdadxx, dLambdadx, dSigmapredxLambda; alpha=-1.0)
    contract_add_33_21!(Val(:1423), dLambdadxx, dLambdadx, dSigmapredxLambda; alpha=-1.0)

    contract_set_24_11!(Val(:1234), dLambdadux, Lambdapre, dSigmaLambdapredux; alpha=-1.0)
    contract_add_33_21!(Val(:1324), dLambdadux, dLambdadu, dSigmapredxLambda; alpha=-1.0)
    contract_add_33_21!(Val(:1423), dLambdadux, dLambdadx, dSigmapreduLambda; alpha=-1.0)

    contract_set_24_11!(Val(:1234), dLambdaduu, Lambdapre, dSigmaLambdapreduu; alpha=-1.0)
    contract_add_33_21!(Val(:1324), dLambdaduu, dLambdadu, dSigmapreduLambda; alpha=-1.0)
    contract_add_33_21!(Val(:1423), dLambdaduu, dLambdadu, dSigmapreduLambda; alpha=-1.0)

    for iobs = 1:Nobs
        if !model.obs_schedule.obs_available[k,iobs]
            continue
        end
        idx = model.obs_schedule.obs_indices[k,iobs]

        dU_bar_dx = cache.dU_bar_dx[iobs]
        dU_bar_du = cache.dU_bar_du[iobs]
        dU_bar_dxx = cache.dU_bar_dxx[iobs]
        dU_bar_dux = cache.dU_bar_dux[iobs]
        dU_bar_duu = cache.dU_bar_duu[iobs]
        dGamma4dxx = cache.dGamma4dxx[iobs]
        dGamma4dux = cache.dGamma4dux[iobs]
        dGamma4duu = cache.dGamma4duu[iobs]

        HxDx = cache.HxDx[iobs]
        HxDxx = cache.HxDxx[iobs]
        HxxDx = cache.HxxDx[iobs]
        HxxDxDx = cache.HxxDxDx[iobs]
        HxDux = cache.HxDux[iobs]
        HxxDu = cache.HxxDu[iobs]
        HxxDxDu = cache.HxxDxDu[iobs]

        WinvC = cache.WinvC[iobs]
        WinvRxDx = cache.WinvRxDx[iobs]
        WinvRxDu = cache.WinvRxDu[iobs]

        # 1st order
        dCdx = cache.dCdx[iobs]
        dCdu = cache.dCdu[iobs]
        dHdx = cache.dHdx[iobs]
        dHdu = cache.dHdu[iobs]
        dWdx = cache.dWdx[iobs]
        dWdu = cache.dWdu[iobs]

        ## intermediate tensor
        CWx = cache.CWx[iobs]
        CWu = cache.CWu[iobs]
        WinvHxDx = cache.WinvHxDx[iobs]
        WinvHxDxF1 = cache.WinvHxDxF1[iobs]
        HxDxF1 = cache.HxDxF1[iobs]
        WinvCHx = cache.WinvCHx[iobs]
        WinvChx = cache.WinvChx[iobs]
        Winvhx = cache.Winvhx[iobs]
        HxF = cache.HxF[iobs]
        WinvCHu = cache.WinvCHu[iobs]
        WinvCHxDx = cache.WinvCHxDx[iobs]
        WinvRsqrt = cache.WinvRsqrt[iobs]
        WinvCRsqrt_x = cache.WinvCRsqrt_x[iobs]
        WinvhxF = cache.WinvhxF[iobs]

        ## intermediate tensor
        WinvHxDxF1x = cache.WinvHxDxF1x[iobs]
        HxxDxx = cache.HxxDxx[iobs]
        HxxDux = cache.HxxDux[iobs]
        HxxDuu = cache.HxxDuu[iobs]

        dCdxx = cache.dCdxx[iobs]
        dCdux = cache.dCdux[iobs]
        dCduu = cache.dCduu[iobs]

        dHdxx = cache.dHdxx[iobs]
        dHdux = cache.dHdux[iobs]
        dHduu = cache.dHduu[iobs]

        WinvRx = cache.WinvRx[iobs]
        WinvRxx = cache.WinvRxx[iobs]
        WinvRxxDx = cache.WinvRxxDx[iobs]
        WinvRxxDu = cache.WinvRxxDu[iobs]
        WinvRxxDxDx = cache.WinvRxxDxDx[iobs]
        WinvRxxDuDx = cache.WinvRxxDuDx[iobs]
        WinvRxxDuDu = cache.WinvRxxDuDu[iobs]
        WinvRxDxx = cache.WinvRxDxx[iobs]
        WinvRxDux = cache.WinvRxDux[iobs]
        WinvRxDuu = cache.WinvRxDuu[iobs]
        WinvRxDxWinv = cache.WinvRxDxWinv[iobs]
        WinvRxDuWinv = cache.WinvRxDuWinv[iobs]

        dWdxx = cache.dWdxx[iobs]
        dWdux = cache.dWdux[iobs]
        dWduu = cache.dWduu[iobs]

        CxWx = cache.CxWx[iobs]
        CxWu = cache.CxWu[iobs]
        CxWinv = cache.CxWinv[iobs]
        CWxx = cache.CWxx[iobs]
        CuWx = cache.CuWx[iobs]
        CuWu = cache.CuWu[iobs]
        CuWinv = cache.CuWinv[iobs]
        CWux = cache.CWux[iobs]
        CWuu = cache.CWuu[iobs]

        CxWinvhx = cache.CxWinvhx[iobs]
        dHdxDx = cache.dHdxDx[iobs]
        CuWinvhx = cache.CuWinvhx[iobs]
        dHduDx = cache.dHduDx[iobs]

        dHdxF1 = cache.dHdxF1[iobs]
        HxDxF1x = cache.HxDxF1x[iobs]
        HxDxF1u = cache.HxDxF1u[iobs]
        hxDxxF1 = cache.hxDxxF1[iobs]
        WinvCdHdx = cache.WinvCdHdx[iobs]
        CxWinvhx = cache.CxWinvhx[iobs]
        WinvChxDxx = cache.WinvChxDxx[iobs]
        WinvCdHdxx = cache.WinvCdHdxx[iobs]
        WinvHxDxF1u = cache.WinvHxDxF1u[iobs]
        dHduF1 = cache.dHduF1[iobs]
        WinvCdHdux = cache.WinvCdHdux[iobs]
        hxDuxF1 = cache.hxDuxF1[iobs]
        WinvChxDux = cache.WinvChxDux[iobs]
        WinvCdHdu = cache.WinvCdHdu[iobs]
        WinvCdHduu = cache.WinvCdHduu[iobs]

        dHdxF = cache.dHdxF[iobs]
        HxFxDx = cache.HxFxDx[iobs]
        CWxHx = cache.CWxHx[iobs]
        dHduF = cache.dHduF[iobs]
        HxFxDu = cache.HxFxDu[iobs]

        Rsqrt_x = cache.Rsqrt_x[iobs]
        Rsqrt_xx = cache.Rsqrt_xx[iobs]
        Rsqrt_xDx = cache.Rsqrt_xDx[iobs]
        Rsqrt_xDu = cache.Rsqrt_xDu[iobs]
        Rsqrt_xxDx = cache.Rsqrt_xxDx[iobs]
        Rsqrt_xxDu = cache.Rsqrt_xxDu[iobs]
        Rsqrt_xxDxDx = cache.Rsqrt_xxDxDx[iobs]
        Rsqrt_xxDuDx = cache.Rsqrt_xxDuDx[iobs]
        Rsqrt_xxDuDu = cache.Rsqrt_xxDuDu[iobs]

        Winv = cache.Winv[iobs]
        Rsqrt = cache.Rsqrt[iobs]

        H = model.Hs[iobs][idx]
        W = model.Rs[iobs][idx]

        C = H.hx

        for a = 1:Nx, b = 1:Nx
            # This workspace is overwritten by Winv*Rxx below.
            rhs = @view WinvRxx[:,:,a,b]
            @views _obs_covariance_tangent!(rhs, Rsqrt_x[:,:,a], Rsqrt_x[:,:,b])
            @views rhs .= W.Rxx[:,:,a,b] .- rhs
            @views _chol_tangent_from_symmetric!(Rsqrt_xx[:,:,a,b], Rsqrt, rhs)
        end

        ## intermediate tensor
        contract_set_23_11!(Val(:123), WinvCHx, WinvC, dHdx)
        contract_set_23_11!(Val(:123), WinvCHu, WinvC, dHdu)
        contract_set_23_21!(Val(:123), WinvHxDxF1x, WinvHxDx, F1.Fx)
        contract_set_33_21!(Val(:1234), HxxDxx, H.hxx, D.fxx)
        contract_set_33_21!(Val(:1234), HxxDux, H.hxx, D.fux)
        contract_set_33_21!(Val(:1234), HxxDuu, H.hxx, D.fuu)

        dCdxx .= HxxDxx
        dCdux .= HxxDux
        dCduu .= HxxDuu

        contract_set_42_21!(Val(:1234), dHdxx, HxxDxx, D.fx)
        contract_add_42_21!(Val(:1324), dHdxx, HxxDxx, D.fx)
        contract_add_33_21!(Val(:1324), dHdxx, HxxDx, D.fxx)

        contract_set_42_21!(Val(:1324), dHdux, HxxDux, D.fx)
        contract_add_42_21!(Val(:1342), dHdux, HxxDux, D.fx)
        contract_add_33_21!(Val(:1324), dHdux, HxxDu, D.fxx)

        contract_set_42_21!(Val(:1324), dHduu, HxxDux, D.fu)
        contract_add_42_21!(Val(:1342), dHduu, HxxDuu, D.fx)
        contract_add_33_21!(Val(:1342), dHduu, HxxDu, D.fux)

        #intermediate tensors
        contract_set_23_21!(Val(:123), WinvRx, Winv, W.Rx)
        contract_set_24_21!(Val(:1234), WinvRxx, Winv, W.Rxx)
        contract_set_42_31!(Val(:1243), WinvRxxDx, WinvRxx, D.fx)
        contract_set_42_31!(Val(:1243), WinvRxxDu, WinvRxx, D.fu)
        contract_set_42_41!(Val(:1234), WinvRxxDxDx, WinvRxxDx, D.fx)
        contract_set_42_41!(Val(:1234), WinvRxxDuDx, WinvRxxDu, D.fx)
        contract_set_42_41!(Val(:1234), WinvRxxDuDu, WinvRxxDu, D.fu)
        contract_set_33_31!(Val(:1234), WinvRxDxx, WinvRx, D.fxx)
        contract_set_33_31!(Val(:1234), WinvRxDux, WinvRx, D.fux)
        contract_set_33_31!(Val(:1234), WinvRxDuu, WinvRx, D.fuu)
        contract_set_32_21!(Val(:132), WinvRxDxWinv, WinvRxDx, Winv)
        contract_set_32_21!(Val(:132), WinvRxDuWinv, WinvRxDu, Winv)

        contract_set_42_21!(Val(:1342), dWdxx, WinvRxxDxDx, Winv; alpha=-1.0)
        contract_add_33_21!(Val(:1324), dWdxx, WinvRxDx, WinvRxDxWinv)
        contract_add_33_21!(Val(:1423), dWdxx, WinvRxDx, WinvRxDxWinv)
        contract_add_42_21!(Val(:1342), dWdxx, WinvRxDxx, Winv; alpha=-1.0)

        contract_set_42_21!(Val(:1342), dWdux, WinvRxxDuDx, Winv; alpha=-1.0)
        contract_add_33_21!(Val(:1324), dWdux, WinvRxDu, WinvRxDxWinv)
        contract_add_33_21!(Val(:1423), dWdux, WinvRxDx, WinvRxDuWinv)
        contract_add_42_21!(Val(:1342), dWdux, WinvRxDux, Winv; alpha=-1.0)

        contract_set_42_21!(Val(:1342), dWduu, WinvRxxDuDu, Winv; alpha=-1.0)
        contract_add_33_21!(Val(:1324), dWduu, WinvRxDu, WinvRxDuWinv)
        contract_add_33_21!(Val(:1423), dWduu, WinvRxDu, WinvRxDuWinv)
        contract_add_42_21!(Val(:1342), dWduu, WinvRxDuu, Winv; alpha=-1.0)

        contract_set_33_11!(Val(:1324), CxWx, dCdx, dWdx)
        contract_set_33_11!(Val(:1423), CxWu, dCdx, dWdu)
        contract_set_32_11!(Val(:132), CxWinv, dCdx, Winv)
        contract_set_24_11!(Val(:1234), CWxx, C, dWdxx)
        contract_set_33_11!(Val(:1324), CuWx, dCdu, dWdx)
        contract_set_33_11!(Val(:1324), CuWu, dCdu, dWdu)
        contract_set_32_11!(Val(:132), CuWinv, dCdu, Winv)
        contract_set_24_11!(Val(:1234), CWux, C, dWdux)
        contract_set_24_11!(Val(:1234), CWuu, C, dWduu)

        contract_set_42_11!(Val(:1342), dU_bar_dxx, dCdxx, WinvC)
        contract_add_42_21!(Val(:1342), dU_bar_dxx, CxWx, C)
        contract_add_33_21!(Val(:1324), dU_bar_dxx, CxWinv, dCdx)
        contract_add_42_21!(Val(:1432), dU_bar_dxx, CxWx, C)
        contract_add_42_21!(Val(:1342), dU_bar_dxx, CWxx, C)
        contract_add_33_21!(Val(:1324), dU_bar_dxx, CWx, dCdx)
        contract_add_33_21!(Val(:1423), dU_bar_dxx, CxWinv, dCdx)
        contract_add_33_21!(Val(:1423), dU_bar_dxx, CWx, dCdx)
        contract_add_24_11!(Val(:1234), dU_bar_dxx, WinvC, dCdxx)

        contract_set_42_11!(Val(:1342), dU_bar_dux, dCdux, WinvC)
        contract_add_42_21!(Val(:1342), dU_bar_dux, CuWx, C)
        contract_add_33_21!(Val(:1324), dU_bar_dux, CuWinv, dCdx)
        contract_add_42_21!(Val(:1342), dU_bar_dux, CxWu, C)
        contract_add_42_21!(Val(:1342), dU_bar_dux, CWux, C)
        contract_add_33_21!(Val(:1324), dU_bar_dux, CWu, dCdx)
        contract_add_33_21!(Val(:1423), dU_bar_dux, CxWinv, dCdu)
        contract_add_33_21!(Val(:1423), dU_bar_dux, CWx, dCdu)
        contract_add_24_11!(Val(:1234), dU_bar_dux, WinvC, dCdux)

        contract_set_42_11!(Val(:1342), dU_bar_duu, dCduu, WinvC)
        contract_add_42_21!(Val(:1342), dU_bar_duu, CuWu, C)
        contract_add_33_21!(Val(:1324), dU_bar_duu, CuWinv, dCdu)
        contract_add_42_21!(Val(:1432), dU_bar_duu, CuWu, C)
        contract_add_42_21!(Val(:1342), dU_bar_duu, CWuu, C)
        contract_add_33_21!(Val(:1324), dU_bar_duu, CWu, dCdu)
        contract_add_33_21!(Val(:1423), dU_bar_duu, CuWinv, dCdu)
        contract_add_33_21!(Val(:1423), dU_bar_duu, CWu, dCdu)
        contract_add_24_11!(Val(:1234), dU_bar_duu, WinvC, dCduu)

        contract_set_32_11!(Val(:231), CxWinvhx, dCdx, Winvhx)
        contract_set_32_21!(Val(:132), dHdxDx, dHdx, D.fx)
        contract_set_32_11!(Val(:231), CuWinvhx, dCdu, Winvhx)
        contract_set_32_21!(Val(:132), dHduDx, dHdu, D.fx)

        contract_set_32_21!(Val(:132), dHdxF1, dHdx, F1.F)
        contract_set_23_21!(Val(:123), HxDxF1x, HxDx, F1.Fx)
        contract_set_23_21!(Val(:123), HxDxF1u, HxDx, F1.Fu)
        contract_set_23_21!(Val(:123), hxDxxF1, H.hx, DxxF1)
        contract_set_23_11!(Val(:123), WinvCdHdx, WinvC, dHdx)
        contract_set_23_21!(Val(:123), DxF1x, D.fx, F1.Fx)

        contract_set_32_11!(Val(:132), CxWinvhx, dCdx, Winvhx)
        contract_set_23_11!(Val(:123), WinvChxDxx, WinvChx, D.fxx)
        contract_set_24_11!(Val(:1234), WinvCdHdxx, WinvC, dHdxx)
        contract_set_23_21!(Val(:123), WinvHxDxF1u, WinvHxDx, F1.Fu)
        contract_set_23_21!(Val(:123), DxF1u, D.fx, F1.Fu)
        contract_set_32_21!(Val(:123), dHduF1, dHdu, F1.F)

        contract_set_24_11!(Val(:1234), WinvCdHdux, WinvC, dHdux)
        contract_set_23_21!(Val(:123), hxDuxF1, H.hx, DuxF1)
        contract_set_23_11!(Val(:123), WinvChxDux, WinvChx, D.fux)
        contract_set_23_11!(Val(:123), WinvCdHdu, WinvC, dHdu)
        contract_set_24_11!(Val(:1234), WinvCdHduu, WinvC, dHduu)

        dHdx .= HxxDx
        dHdu .= HxxDu
        dHdxx .= HxxDxx
        dHdux .= HxxDux
        dHduu .= HxxDuu

        contract_set_23_11!(Val(:123), WinvCHx, WinvC, HxxDx)
        contract_set_23_11!(Val(:123), WinvCHu, WinvC, HxxDu)
        contract_set_24_11!(Val(:1234), WinvCdHdxx, WinvC, dHdxx)
        contract_set_24_11!(Val(:1234), WinvCdHdux, WinvC, dHdux)
        contract_set_24_11!(Val(:1234), WinvCdHduu, WinvC, dHduu)

        contract_set_32_21!(Val(:132), dHdxF, dHdx, F2.F)
        contract_set_23_21!(Val(:123), HxFxDx, H.hx, FxDx)
        contract_set_42_31!(Val(:1243), FxxDx, F2.Fxx, D.fx)
        contract_set_42_41!(Val(:1234), FxxDxDx, FxxDx, D.fx)
        contract_set_33_31!(Val(:1234), FxDxx, F2.Fx, D.fxx)
        contract_set_32_21!(Val(:132), CWxHx, CWx, H.hx)

        contract_set_42_31!(Val(:1243), FxxDu, F2.Fxx, D.fu)
        contract_set_42_41!(Val(:1234), FxxDuDx, FxxDu, D.fx)
        contract_set_33_31!(Val(:1234), FxDux, F2.Fx, D.fux)
        contract_set_32_21!(Val(:132), dHduF, dHdu, F2.F)
        contract_set_23_21!(Val(:123), HxFxDu, H.hx, FxDu)
        contract_set_42_41!(Val(:1234), FxxDuDu, FxxDu, D.fu)
        contract_set_33_31!(Val(:1234), FxDuu, F2.Fx, D.fuu)
        # Γ3 = hxᵀ R⁻¹ hx F2 (scaled by sqrt(dt/2) below), evaluated directly by
        # _gamma3_second_derivatives!.
        _gamma3_second_derivatives!(dGamma3dxx, dGamma3dux, dGamma3duu, H.hx, H.hxx, W.R, W.Rx, W.Rxx, F2, D,
            cache.gamma3)

        contract_set_32_31!(Val(:123), Rsqrt_xDx, Rsqrt_x, D.fx)
        contract_set_32_31!(Val(:123), Rsqrt_xDu, Rsqrt_x, D.fu)
        contract_set_42_31!(Val(:1243), Rsqrt_xxDx, Rsqrt_xx, D.fx)
        contract_set_42_31!(Val(:1243), Rsqrt_xxDu, Rsqrt_xx, D.fu)
        contract_set_42_41!(Val(:1234), Rsqrt_xxDxDx, Rsqrt_xxDx, D.fx)
        contract_set_42_41!(Val(:1234), Rsqrt_xxDuDx, Rsqrt_xxDu, D.fx)
        contract_set_42_41!(Val(:1234), Rsqrt_xxDuDu, Rsqrt_xxDu, D.fu)

        #─── dGamma4dxx ───
        contract_set_42_11!(Val(:1342), dGamma4dxx, dCdxx, WinvRsqrt)
        contract_add_42_21!(Val(:1342), dGamma4dxx, CxWx, Rsqrt)
        contract_add_33_21!(Val(:1324), dGamma4dxx, CxWinv, Rsqrt_xDx)
        contract_add_42_21!(Val(:1432), dGamma4dxx, CxWx, Rsqrt)
        contract_add_42_21!(Val(:1342), dGamma4dxx, CWxx, Rsqrt)
        contract_add_33_21!(Val(:1324), dGamma4dxx, CWx, Rsqrt_xDx)
        contract_add_33_21!(Val(:1423), dGamma4dxx, CxWinv, Rsqrt_xDx)
        contract_add_33_21!(Val(:1423), dGamma4dxx, CWx, Rsqrt_xDx)
        contract_add_24_11!(Val(:1234), dGamma4dxx, WinvC, Rsqrt_xxDxDx)
        contract_add_33_31!(Val(:1234), dGamma4dxx, WinvCRsqrt_x, D.fxx)

        #─── dGamma4dux ───
        contract_set_42_11!(Val(:1342), dGamma4dux, dCdux, WinvRsqrt)
        contract_add_42_21!(Val(:1342), dGamma4dux, CuWx, Rsqrt)
        contract_add_33_21!(Val(:1324), dGamma4dux, CuWinv, Rsqrt_xDx)
        contract_add_42_21!(Val(:1342), dGamma4dux, CxWu, Rsqrt)
        contract_add_42_21!(Val(:1342), dGamma4dux, CWux, Rsqrt)
        contract_add_33_21!(Val(:1324), dGamma4dux, CWu, Rsqrt_xDx)
        contract_add_33_21!(Val(:1423), dGamma4dux, CxWinv, Rsqrt_xDu)
        contract_add_33_21!(Val(:1423), dGamma4dux, CWx, Rsqrt_xDu)
        contract_add_24_11!(Val(:1234), dGamma4dux, WinvC, Rsqrt_xxDuDx)
        contract_add_33_31!(Val(:1234), dGamma4dux, WinvCRsqrt_x, D.fux)

        #─── dGamma4duu ───
        contract_set_42_11!(Val(:1342), dGamma4duu, dCduu, WinvRsqrt)
        contract_add_42_21!(Val(:1342), dGamma4duu, CuWu, Rsqrt)
        contract_add_33_21!(Val(:1324), dGamma4duu, CuWinv, Rsqrt_xDu)
        contract_add_42_21!(Val(:1432), dGamma4duu, CuWu, Rsqrt)
        contract_add_42_21!(Val(:1342), dGamma4duu, CWuu, Rsqrt)
        contract_add_33_21!(Val(:1324), dGamma4duu, CWu, Rsqrt_xDu)
        contract_add_33_21!(Val(:1423), dGamma4duu, CuWinv, Rsqrt_xDu)
        contract_add_33_21!(Val(:1423), dGamma4duu, CWu, Rsqrt_xDu)
        contract_add_24_11!(Val(:1234), dGamma4duu, WinvC, Rsqrt_xxDuDu)
        contract_add_33_31!(Val(:1234), dGamma4duu, WinvCRsqrt_x, D.fuu)

        _rebuild_information_gain_hessians!(
            dGamma1dxx, dGamma1dux, dGamma1duu,
            dGamma2dxx, dGamma2dux, dGamma2duu,
            dU_bar_dx, dU_bar_du, dU_bar_dxx, dU_bar_dux, dU_bar_duu,
            model.U_bar[k][iobs], D, F1,
        )

        dGamma2dxx .*= dt_sqrt
        dGamma2dux .*= dt_sqrt
        dGamma2duu .*= dt_sqrt
        dGamma3dxx .*= dt_sqrt
        dGamma3dux .*= dt_sqrt
        dGamma3duu .*= dt_sqrt

        dLambdadxx .+= dU_bar_dxx
        dLambdadux .+= dU_bar_dux
        dLambdaduu .+= dU_bar_duu

        @views selectdim(dGammadxx[iobs], 2, 1:Nx) .= dGamma1dxx
        @views selectdim(dGammadxx[iobs], 2, Nx+1:Nx+Nw) .= dGamma2dxx
        @views selectdim(dGammadxx[iobs], 2, Nx+Nw+1:Nx+2*Nw) .= dGamma3dxx
        @views selectdim(dGammadxx[iobs], 2, Nx+2*Nw+1:Nx+2*Nw+ny[iobs]) .= dGamma4dxx
        @views selectdim(dGammadux[iobs], 2, 1:Nx) .= dGamma1dux
        @views selectdim(dGammadux[iobs], 2, Nx+1:Nx+Nw) .= dGamma2dux
        @views selectdim(dGammadux[iobs], 2, Nx+Nw+1:Nx+2*Nw) .= dGamma3dux
        @views selectdim(dGammadux[iobs], 2, Nx+2*Nw+1:Nx+2*Nw+ny[iobs]) .= dGamma4dux
        @views selectdim(dGammaduu[iobs], 2, 1:Nx) .= dGamma1duu
        @views selectdim(dGammaduu[iobs], 2, Nx+1:Nx+Nw) .= dGamma2duu
        @views selectdim(dGammaduu[iobs], 2, Nx+Nw+1:Nx+2*Nw) .= dGamma3duu
        @views selectdim(dGammaduu[iobs], 2, Nx+2*Nw+1:Nx+2*Nw+ny[iobs]) .= dGamma4duu
    end
    if model.planning
        @views _combine_observation_signals!(dGammadxx, model.obs_schedule.obs_available[k,:], Nx+2*Nw)
        @views _combine_observation_signals!(dGammadux, model.obs_schedule.obs_available[k,:], Nx+2*Nw)
        @views _combine_observation_signals!(dGammaduu, model.obs_schedule.obs_available[k,:], Nx+2*Nw)
    end

    contract_set_42_21!(Val(:1342), dLambdadSigmaSigmanext, dLambdadSigma, Sigmanext)

    copyto!(dLambdadxSigmanext_tmp, dLambdadxSigmanext)
    copyto!(dLambdaduSigmanext_tmp, dLambdaduSigmanext)

    contract_set_33_21!(Val(:1324), dLambdadxSigmanextdLambdadxSigmanext, dLambdadxSigmanext_tmp, dLambdadxSigmanext)
    contract_set_33_21!(Val(:1324), dLambdaduSigmanextdLambdaduSigmanext, dLambdaduSigmanext_tmp, dLambdaduSigmanext)

    contract_set_42_21!(Val(:1342), dLambdadxxSigmanext, dLambdadxx, Sigmanext)
    contract_set_42_21!(Val(:1342), dLambdaduxSigmanext, dLambdadux, Sigmanext)
    contract_set_42_21!(Val(:1342), dLambdaduuSigmanext, dLambdaduu, Sigmanext)

    contract_set_24_21!(Val(:1234), dSigmadxx, Sigmanext, dLambdadxxSigmanext; alpha=-1.0)
    contract_set_33_21!(Val(:1324), dLambdadxSigmanextdLambdadxSigmanext, dLambdadxSigmanext_tmp, dLambdadxSigmanext)
    contract_add_24_21!(Val(:1234), dSigmadxx, Sigmanext, dLambdadxSigmanextdLambdadxSigmanext)
    contract_set_33_21!(Val(:1423), dLambdadxSigmanextdLambdadxSigmanext, dLambdadxSigmanext_tmp, dLambdadxSigmanext)
    contract_add_24_21!(Val(:1234), dSigmadxx, Sigmanext, dLambdadxSigmanextdLambdadxSigmanext)

    contract_set_24_21!(Val(:1234), dSigmadux, Sigmanext, dLambdaduxSigmanext; alpha=-1.0)
    contract_set_33_21!(Val(:1324), dLambdaduSigmanextdLambdadxSigmanext, dLambdaduSigmanext, dLambdadxSigmanext)
    contract_add_24_21!(Val(:1234), dSigmadux, Sigmanext, dLambdaduSigmanextdLambdadxSigmanext)
    contract_set_33_21!(Val(:1423), dLambdaduSigmanextdLambdadxSigmanext, dLambdadxSigmanext, dLambdaduSigmanext)
    contract_add_24_21!(Val(:1234), dSigmadux, Sigmanext, dLambdaduSigmanextdLambdadxSigmanext)

    # Both orderings of the product, as for the x-x and u-x blocks (they differ
    # because the matrix products do not commute).
    contract_set_24_21!(Val(:1234), dSigmaduu, Sigmanext, dLambdaduuSigmanext; alpha=-1.0)
    contract_set_33_21!(Val(:1324), dLambdaduSigmanextdLambdaduSigmanext, dLambdaduSigmanext_tmp, dLambdaduSigmanext)
    contract_add_24_21!(Val(:1234), dSigmaduu, Sigmanext, dLambdaduSigmanextdLambdaduSigmanext)
    contract_set_33_21!(Val(:1423), dLambdaduSigmanextdLambdaduSigmanext, dLambdaduSigmanext_tmp, dLambdaduSigmanext)
    contract_add_24_21!(Val(:1234), dSigmaduu, Sigmanext, dLambdaduSigmanextdLambdaduSigmanext)

    contract_set_42_21!(Val(:1342), dSigmadSigmaLambdaDx, dSigmadSigma, LambdaDx)
    contract_set_42_21!(Val(:1342), dLambdadSigmaDx, dLambdadSigma, D.fx)
    contract_set_32_21!(Val(:123), dSigmadxLambdaDx, dSigmadx, LambdaDx)
    contract_set_32_21!(Val(:123), dLambdadxDx, dLambdadx, D.fx)
    contract_set_23_21!(Val(:123), LambdaDxx, Lambdapre, D.fxx)
    contract_set_32_21!(Val(:123), dSigmaduLambdaDx, dSigmadu, LambdaDx)
    contract_set_32_21!(Val(:123), dLambdaduDx, dLambdadu, D.fx)
    contract_set_23_21!(Val(:123), LambdaDux, Lambdapre, D.fux)
    contract_set_24_21!(Val(:1234), SigmandLambdadSigmaDx, Sigmanext, dLambdadSigmaDx)
    contract_set_23_21!(Val(:123), SigmandLambdadxDx, Sigmanext, dLambdadxDx)
    contract_set_23_21!(Val(:123), SigmanLambdaDxx, Sigmanext, LambdaDxx)
    contract_set_23_21!(Val(:123), SigmandLambdaduDx, Sigmanext, dLambdaduDx)
    contract_set_23_21!(Val(:123), SigmanLambdaDux, Sigmanext, LambdaDux)

    contract_set_32_11!(Val(:231), DxxLambda, D.fxx, Lambdapre)
    contract_set_32_11!(Val(:231), DuxLambda, D.fux, Lambdapre)
    contract_set_32_11!(Val(:231), DxxLambdaSigman, DxxLambda, Sigmanext)
    contract_set_32_11!(Val(:231), DuxLambdaSigman, DuxLambda, Sigmanext)
    contract_set_23_11!(Val(:123), DxdLambdadx, D.fx, dLambdadx)
    contract_set_23_11!(Val(:123), DxdLambdadu, D.fx, dLambdadu)
    contract_set_24_11!(Val(:1234), DxdLambdadSigma, D.fx, dLambdadSigma)
    contract_set_32_21!(Val(:132), DxdLambdadxSigman, DxdLambdadx, Sigmanext)
    contract_set_32_21!(Val(:132), DxdLambdaduSigman, DxdLambdadu, Sigmanext)
    contract_set_42_21!(Val(:1342), DxdLambdadSigmaSigman, DxdLambdadSigma, Sigmanext)
    contract_set_23_21!(Val(:123), DxLambdadSigmadx, DxLambda, dSigmadx)
    contract_set_23_21!(Val(:123), DxLambdadSigmadu, DxLambda, dSigmadu)
    contract_set_24_21!(Val(:1234), DxLambdadSigmadSigma, DxLambda, dSigmadSigma)

    outer_set_32!(Val(:13542), dSigmadxSigma, dSigmadxLambdaDx, DxLambdaSigman)
    outer_add_32!(Val(:13542), dSigmadxSigma, SigmandLambdadxDx, DxLambdaSigman)
    outer_add_32!(Val(:13542), dSigmadxSigma, SigmanLambdaDxx, DxLambdaSigman)
    outer_add_23!(Val(:15234), dSigmadxSigma, SigmanLambdaDx, DxxLambdaSigman)
    outer_add_23!(Val(:15423), dSigmadxSigma, SigmanLambdaDx, DxdLambdadxSigman)
    outer_add_23!(Val(:15423), dSigmadxSigma, SigmanLambdaDx, DxLambdadSigmadx)
    sym5_first2!(dSigmadxSigma)

    outer_set_32!(Val(:13542), dSigmaduSigma, dSigmaduLambdaDx, DxLambdaSigman)
    outer_add_32!(Val(:13542), dSigmaduSigma, SigmandLambdaduDx, DxLambdaSigman)
    outer_add_32!(Val(:13542), dSigmaduSigma, SigmanLambdaDux, DxLambdaSigman)
    outer_add_23!(Val(:15234), dSigmaduSigma, SigmanLambdaDx, DuxLambdaSigman)
    outer_add_23!(Val(:15423), dSigmaduSigma, SigmanLambdaDx, DxdLambdaduSigman)
    outer_add_23!(Val(:15423), dSigmaduSigma, SigmanLambdaDx, DxLambdadSigmadu)
    sym5_first2!(dSigmaduSigma)

    outer_set_42!(Val(:145632), dSigmadSigmaSigma, dSigmadSigmaLambdaDx, DxLambdaSigman)
    outer_add_42!(Val(:145632), dSigmadSigmaSigma, SigmandLambdadSigmaDx, DxLambdaSigman)
    outer_add_24!(Val(:143256), dSigmadSigmaSigma, SigmanLambdaDx, DxdLambdadSigmaSigman)
    outer_add_24!(Val(:143256), dSigmadSigmaSigma, SigmanLambdaDx, DxLambdadSigmadSigma)
    sym6_first2!(dSigmadSigmaSigma)
end
