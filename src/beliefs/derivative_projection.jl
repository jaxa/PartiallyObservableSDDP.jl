@inline function _symmetrize_covariance_input_columns!(J, indices, n::Int)
    @inbounds for col in 1:n, row in col+1:n
        ia = indices[row + (col - 1) * n]
        ib = indices[col + (row - 1) * n]
        @fastloop for out in axes(J, 1)
            value = (J[out, ia] + J[out, ib]) / 2
            J[out, ia] = value
            J[out, ib] = value
        end
    end
    return nothing
end

@inline function _symmetrize_covariance_input_axes!(H, indices, n::Int)
    @inbounds for col in 1:n, row in col+1:n
        ia = indices[row + (col - 1) * n]
        ib = indices[col + (row - 1) * n]
        @fastloop for input2 in axes(H, 3), out in axes(H, 1)
            value = (H[out, ia, input2] + H[out, ib, input2]) / 2
            H[out, ia, input2] = value
            H[out, ib, input2] = value
        end
        @fastloop for input1 in axes(H, 2), out in axes(H, 1)
            value = (H[out, input1, ia] + H[out, input1, ib]) / 2
            H[out, input1, ia] = value
            H[out, input1, ib] = value
        end
    end
    return nothing
end

# The derivative kernels store each mixed second derivative between two
# different belief components once, as H[:, x, Σ], H[:, x, P] and H[:, K, u]
# (the chain rule over observation substeps relies on this). The solver
# contracts the full state-state and control-control blocks, so the transposed
# blocks H[:, Σ, x], H[:, P, x] and H[:, u, K] are filled in once the expansion
# is complete.
function _mirror_mixed_blocks!(H, z)  # z::_BeliefKnotIndex (defined later)
    nx = z.nx_all
    _mirror_block!(H, z.x_nominal, z.x_err_cov)
    _mirror_block!(H, z.x_nominal, z.x_est_cov)
    _mirror_block!(H, nx .+ z.u_gain, nx .+ z.u_nominal)
    return nothing
end

function _mirror_block!(H, a, b)
    @inbounds for j in b, i in a
        @fastloop for out in axes(H, 1)
            H[out, j, i] = H[out, i, j]
        end
    end
    return nothing
end

# The keys are spelled out: a loop over a tuple of Symbols makes `Val(key)` a
# run-time value, and each call through it a runtime dispatch.
@inline function _project_symmetric_covariance_inputs!(J, z::ComponentKnotPoint, n::Int)
    _symmetrize_covariance_input_columns_of!(J, getstateindex(z, Val(:error_covariance)), n)
    _symmetrize_covariance_input_columns_of!(J, getstateindex(z, Val(:estimated_state_covariance)), n)
    return nothing
end

@inline function _project_symmetric_covariance_inputs!(H, J, z::ComponentKnotPoint, n::Int)
    _project_symmetric_covariance_inputs!(J, z, n)
    _symmetrize_covariance_input_axes_of!(H, getstateindex(z, Val(:error_covariance)), n)
    _symmetrize_covariance_input_axes_of!(H, getstateindex(z, Val(:estimated_state_covariance)), n)
    return nothing
end
@inline _symmetrize_covariance_input_columns_of!(J, indices, n) =
    isempty(indices) || _symmetrize_covariance_input_columns!(J, indices, n)
@inline _symmetrize_covariance_input_axes_of!(H, indices, n) =
    isempty(indices) || _symmetrize_covariance_input_axes!(H, indices, n)

# Second derivatives over z = (x, u) of the observation-noise block of the
# information gain, Γ3 = hxᵀ R⁻¹ hx F2 (before its sqrt(dt/2) factor), with hx and
# R evaluated at the substep end x⁺ = f(z) and the noise matrix F2 at (x⁺, u).
# With M = hxᵀ R⁻¹ hx and subscripts for derivatives along z,
#   Γ3_ij = M_ij F2 + M_i F2_j + M_j F2_i + M F2_ij,
# where M_i = M_c y_i, M_ij = M_cd y_i y_j + M_c y_ij (y = x⁺) and
# F2_i = F2_c y_i + F2_u, F2_ij = F2_cd y_i y_j + F2_c y_ij + F2_uc y_i + F2_uc y_j + F2_uu.
# The third derivatives of h are omitted (second-order closure). Finite
# differences of the first-order kernels check it.
#
# Every product and sum is formed into preallocated workspace; `a * b * c` is
# evaluated as (a * b) * c, and longer products and sums fold left.
_gamma3_second_derivatives!(dxx, dux, duu, H, W, F2, D) =
    _gamma3_second_derivatives!(dxx, dux, duu, H, W, F2, D, _Gamma3Workspace{eltype(dxx)}[])

_gamma3_second_derivatives!(dxx, dux, duu, H, W, F2, D, workspaces::Vector{_Gamma3Workspace{T}}) where {T} =
    _gamma3_second_derivatives!(dxx, dux, duu, H.hx, H.hxx, W.R, W.Rx, W.Rxx, F2, D, workspaces)

# The observation blocks as arrays: the expansion containers are stored without
# their dimension parameters, and a call taking them dispatches at run time and
# boxes the immutable F2 and D.
function _gamma3_second_derivatives!(dxx, dux, duu, hx::AbstractMatrix, hxx, R, Rx, Rxx, F2, D,
        workspaces::Vector{_Gamma3Workspace{T}}) where {T}
    F = F2.F
    ny, n = size(hx)
    m = size(D.fu, 2)
    p = n + m
    ws = _gamma3_workspace!(workspaces, n, ny, m, size(F, 2))
    Ri = _gamma3_symmetric_inverse!(ws, R)
    fz = @view D.jac_f[1:n, 1:p]
    fzz = @view D.hess_f[1:n, 1:p, 1:p]
    hc, hd, Rc, Rd = ws.hc, ws.hd, ws.Rc, ws.Rd
    t1, t2 = ws.left1, ws.left2
    y1, y2, y3 = ws.obs1, ws.obs2, ws.obs3
    xa, xb, xc = ws.state1, ws.state2, ws.state3
    RiRx, Mc, M = ws.RiRx, ws.Mc, ws.M
    for c in 1:n
        copyto!(Rc, view(Rx, :, :, c))
        mul!(y1, Ri, Rc)
        mul!(RiRx[c], y1, Ri)
    end
    hxRi = mul!(ws.hxRi, hx', Ri)
    mul!(M, hxRi, hx)
    for c in 1:n
        copyto!(hc, view(hxx, :, :, c))
        mul!(t1, hc', Ri)
        mul!(xa, t1, hx)
        mul!(xb, hxRi, hc)
        mul!(t1, hx', RiRx[c])
        mul!(xc, t1, hx)
        Mc[c] .= xa .+ xb .- xc
    end
    for d in 1:n, c in 1:d
        A = ws.Mcd[_gamma3_pair(c, d)]
        copyto!(hc, view(hxx, :, :, c))
        copyto!(hd, view(hxx, :, :, d))
        copyto!(Rc, view(Rx, :, :, c))
        copyto!(Rd, view(Rx, :, :, d))
        copyto!(ws.Rcd, view(Rxx, :, :, c, d))
        mul!(t1, hc', Ri); mul!(xa, t1, hd)
        mul!(t1, hd', Ri); mul!(xb, t1, hc)
        A .= xa .+ xb
        mul!(t1, hc', RiRx[d]); mul!(xa, t1, hx)
        mul!(t1, hd', RiRx[c]); mul!(xb, t1, hx)
        A .-= xa .+ xb
        mul!(t1, hx', RiRx[d]); mul!(xa, t1, hc)
        mul!(t1, hx', RiRx[c]); mul!(xb, t1, hd)
        A .-= xa .+ xb
        mul!(y1, RiRx[c], Rd); mul!(y2, y1, Ri)
        mul!(y1, RiRx[d], Rc); mul!(y3, y1, Ri)
        y1 .= y2 .+ y3
        mul!(t1, hx', y1); mul!(xa, t1, hx)
        A .+= xa
        mul!(t1, hxRi, ws.Rcd); mul!(t2, t1, Ri); mul!(xa, t2, hx)
        A .-= xa
    end
    for i in 1:p
        Mi = ws.Mi[i]
        Mi .= Mc[1] .* fz[1, i]
        for c in 2:n
            Mi .+= Mc[c] .* fz[c, i]
        end
        Fi = ws.Fi[i]
        Fi .= view(F2.Fx, :, :, 1) .* fz[1, i]
        for c in 2:n
            Fi .+= view(F2.Fx, :, :, c) .* fz[c, i]
        end
        if i > n
            Fi .+= view(F2.Fu, :, :, i - n)
        else
            Fi .+= zero(T)
        end
    end
    Mij, Msum, Fij, Fsum = ws.Mij, ws.Msum, ws.Fij, ws.Fsum
    for j in 1:p, i in 1:j
        Mij .= ws.Mcd[1] .* (fz[1, i] * fz[1, j])
        Fij .= view(F2.Fxx, :, :, 1, 1) .* (fz[1, i] * fz[1, j])
        for d in 1:n, c in 1:n
            c == d == 1 && continue
            s = fz[c, i] * fz[d, j]
            Mij .+= ws.Mcd[_gamma3_pair(c, d)] .* s
            Fij .+= view(F2.Fxx, :, :, c, d) .* s
        end
        Msum .= Mc[1] .* fzz[1, i, j]
        Fsum .= view(F2.Fx, :, :, 1) .* fzz[1, i, j]
        for c in 2:n
            Msum .+= Mc[c] .* fzz[c, i, j]
            Fsum .+= view(F2.Fx, :, :, c) .* fzz[c, i, j]
        end
        Mij .+= Msum
        Fij .+= Fsum
        if j > n
            _gamma3_control_sum!(Fsum, F2.Fux, j - n, fz, i, n)
            Fij .+= Fsum
        end
        if i > n
            _gamma3_control_sum!(Fsum, F2.Fux, i - n, fz, j, n)
            Fij .+= Fsum
        end
        i > n && j > n && (Fij .+= view(F2.Fuu, :, :, i - n, j - n))
        G = mul!(ws.G1, Mij, F)
        mul!(ws.G2, ws.Mi[i], ws.Fi[j])
        mul!(ws.G3, ws.Mi[j], ws.Fi[i])
        mul!(ws.G4, M, Fij)
        G .= G .+ ws.G2 .+ ws.G3 .+ ws.G4
        if j <= n
            dxx[:, :, i, j] .= G
            dxx[:, :, j, i] .= G
        elseif i <= n
            dux[:, :, j-n, i] .= G
        else
            duu[:, :, i-n, j-n] .= G
            duu[:, :, j-n, i-n] .= G
        end
    end
    return nothing
end

# Index of the pair {c, d} among c <= d.
@inline _gamma3_pair(c, d) = (lo = min(c, d); hi = max(c, d); div(hi * (hi - 1), 2) + lo)

# out = Σ_c F2_u[r]c y_c,col, summed in order c = 1, ..., n.
function _gamma3_control_sum!(out, Fux, r, fz, col, n)
    out .= view(Fux, :, :, r, 1) .* fz[1, col]
    for c in 2:n
        out .+= view(Fux, :, :, r, c) .* fz[c, col]
    end
    return out
end

# R⁻¹ as `inv(Symmetric(Matrix(R)))` forms it: the LU inverse of R with its
# upper triangle mirrored, the upper triangle then averaged with the lower.
function _gamma3_symmetric_inverse!(ws::_Gamma3Workspace{Float64}, R::AbstractMatrix{Float64})
    B = ws.Rinv
    copyto!(B, R)
    LinearAlgebra.copytri!(B, 'U')
    _, _, info = LinearAlgebra.LAPACK.getrf!(B, ws.ipiv)
    info == 0 || throw(LinearAlgebra.SingularException(info))
    _lapack_getri!(B, ws.ipiv, ws.inverse_work)
    nb = size(B, 1)
    @inbounds for i in 1:nb, j in i:nb
        B[i, j] = (B[i, j] + B[j, i]) / 2
    end
    return Symmetric(B, :U)
end
function _gamma3_symmetric_inverse!(ws::_Gamma3Workspace{T}, R) where {T}
    copyto!(ws.Rinv, parent(inv(Symmetric(Matrix{T}(R)))))
    return Symmetric(ws.Rinv, :U)
end

# LAPACK dgetri with caller work (`LAPACK.getri!` allocates its own).
function _lapack_getri!(A::Matrix{Float64}, ipiv::Vector{LinearAlgebra.BlasInt}, work::Vector{Float64})
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(dgetri_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
        (Ref{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt},
         Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt}),
        size(A, 1), A, max(1, stride(A, 2)), ipiv, work, length(work), info)
    LinearAlgebra.LAPACK.chklapackerror(info[])
    return A
end

function _rebuild_information_gain_hessians!(
    Gamma1xx, Gamma1ux, Gamma1uu, Gamma2xx, Gamma2ux, Gamma2uu,
    Ux, Uu, Uxx, Uux, Uuu, U, D, F,
)
    nx = size(U, 1)
    nu = size(D.fu, 2)
    nw = size(F.F, 2)

    @inbounds for a in 1:nx, b in 1:nx, p in 1:nx, q in 1:nx
        value = zero(eltype(Gamma1xx))
        for i in 1:nx
            value += Uxx[a, i, p, q] * D.fx[i, b]
            value += Ux[a, i, p] * D.fxx[i, b, q]
            value += Ux[a, i, q] * D.fxx[i, b, p]
        end
        Gamma1xx[a, b, p, q] = value
    end

    @inbounds for a in 1:nx, b in 1:nx, r in 1:nu, p in 1:nx
        value = zero(eltype(Gamma1ux))
        for i in 1:nx
            value += Uux[a, i, r, p] * D.fx[i, b]
            value += Uu[a, i, r] * D.fxx[i, b, p]
            value += Ux[a, i, p] * D.fux[i, r, b]
        end
        Gamma1ux[a, b, r, p] = value
    end

    @inbounds for a in 1:nx, b in 1:nx, r in 1:nu, s in 1:nu
        value = zero(eltype(Gamma1uu))
        for i in 1:nx
            value += Uuu[a, i, r, s] * D.fx[i, b]
            value += Uu[a, i, r] * D.fux[i, s, b]
            value += Uu[a, i, s] * D.fux[i, r, b]
        end
        Gamma1uu[a, b, r, s] = value
    end

    @inbounds for a in 1:nx, w in 1:nw, p in 1:nx, q in 1:nx
        value = zero(eltype(Gamma2xx))
        for i in 1:nx, j in 1:nx
            B = D.fx[i, j] * F.F[j, w]
            Bp = D.fxx[i, j, p] * F.F[j, w] + D.fx[i, j] * F.Fx[j, w, p]
            Bq = D.fxx[i, j, q] * F.F[j, w] + D.fx[i, j] * F.Fx[j, w, q]
            Bpq = D.fxx[i, j, p] * F.Fx[j, w, q]
            Bpq += D.fxx[i, j, q] * F.Fx[j, w, p]
            Bpq += D.fx[i, j] * F.Fxx[j, w, p, q]
            value += Uxx[a, i, p, q] * B
            value += Ux[a, i, p] * Bq
            value += Ux[a, i, q] * Bp
            value += U[a, i] * Bpq
        end
        Gamma2xx[a, w, p, q] = value
    end

    @inbounds for a in 1:nx, w in 1:nw, r in 1:nu, p in 1:nx
        value = zero(eltype(Gamma2ux))
        for i in 1:nx, j in 1:nx
            B = D.fx[i, j] * F.F[j, w]
            Bp = D.fxx[i, j, p] * F.F[j, w] + D.fx[i, j] * F.Fx[j, w, p]
            Br = D.fux[i, r, j] * F.F[j, w] + D.fx[i, j] * F.Fu[j, w, r]
            Brp = D.fux[i, r, j] * F.Fx[j, w, p]
            Brp += D.fxx[i, j, p] * F.Fu[j, w, r]
            Brp += D.fx[i, j] * F.Fux[j, w, r, p]
            value += Uux[a, i, r, p] * B
            value += Uu[a, i, r] * Bp
            value += Ux[a, i, p] * Br
            value += U[a, i] * Brp
        end
        Gamma2ux[a, w, r, p] = value
    end

    @inbounds for a in 1:nx, w in 1:nw, r in 1:nu, s in 1:nu
        value = zero(eltype(Gamma2uu))
        for i in 1:nx, j in 1:nx
            B = D.fx[i, j] * F.F[j, w]
            Br = D.fux[i, r, j] * F.F[j, w] + D.fx[i, j] * F.Fu[j, w, r]
            Bs = D.fux[i, s, j] * F.F[j, w] + D.fx[i, j] * F.Fu[j, w, s]
            Brs = D.fux[i, r, j] * F.Fu[j, w, s]
            Brs += D.fux[i, s, j] * F.Fu[j, w, r]
            Brs += D.fx[i, j] * F.Fuu[j, w, r, s]
            value += Uuu[a, i, r, s] * B
            value += Uu[a, i, r] * Bs
            value += Uu[a, i, s] * Br
            value += U[a, i] * Brs
        end
        Gamma2uu[a, w, r, s] = value
    end
    return nothing
end

function _rebuild_quadratic_covariance_hessians!(
    Pxx, Pux, Puu, Yx, Yu, Yxx, Yux, Yuu, Y, PY, PYx, PYu,
)
    nx = size(Y, 1)
    nd = size(Y, 2)
    nu = size(Yu, 3)

    @inbounds for a in 1:nx, b in 1:nx, p in 1:nx, q in 1:nx
        value = zero(eltype(Pxx))
        for i in 1:nd
            value += Yxx[a, i, p, q] * PY[i, b]
            value += Yx[a, i, p] * PYx[i, b, q]
            value += Yx[a, i, q] * PYx[i, b, p]
            value += PY[i, a] * Yxx[b, i, p, q]
        end
        Pxx[a, b, p, q] = value
    end

    @inbounds for a in 1:nx, b in 1:nx, r in 1:nu, p in 1:nx
        value = zero(eltype(Pux))
        for i in 1:nd
            value += Yux[a, i, r, p] * PY[i, b]
            value += Yu[a, i, r] * PYx[i, b, p]
            value += Yx[a, i, p] * PYu[i, b, r]
            value += PY[i, a] * Yux[b, i, r, p]
        end
        Pux[a, b, r, p] = value
    end

    @inbounds for a in 1:nx, b in 1:nx, r in 1:nu, s in 1:nu
        value = zero(eltype(Puu))
        for i in 1:nd
            value += Yuu[a, i, r, s] * PY[i, b]
            value += Yu[a, i, r] * PYu[i, b, s]
            value += Yu[a, i, s] * PYu[i, b, r]
            value += PY[i, a] * Yuu[b, i, r, s]
        end
        Puu[a, b, r, s] = value
    end
    return nothing
end

# An impulse acts at the start of the knot interval only. Every substep after
# the first and the process noise at the end of every substep are evaluated with
# the impulse zeroed (jacobian_computation!), so their derivatives with respect
# to the input slot do not reach the knot's input and are dropped. The
# estimated-state propagation S = f_x + f_u K then applies the feedback once, at
# the impulse, and the kernels need no separate impulsive form.
function _drop_input_derivatives!(D::DynamicsExpansion, n::Int)
    @views fill!(D.jac_f[:, n+1:end], 0)
    if !isempty(D.hess_f)
        @views fill!(D.hess_f[:, n+1:end, :], 0)
        @views fill!(D.hess_f[:, :, n+1:end], 0)
    end
    return D
end
function _drop_input_derivatives!(F::DynamicsNoiseExpansion, n::Int)
    @views fill!(F.jac_F[:, :, n+1:end], 0)
    if !isempty(F.hess_F)
        @views fill!(F.hess_F[:, :, n+1:end, :], 0)
        @views fill!(F.hess_F[:, :, :, n+1:end], 0)
    end
    return F
end
