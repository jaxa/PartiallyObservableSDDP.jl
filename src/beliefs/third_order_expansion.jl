# Third-order completion of the second-order belief expansion.
#
# The second-order kernels use the first and second derivatives of the nominal
# map f and of the observation function h (a second-order closure). The exact
# second derivative of the covariance update also contains their third
# derivatives, ∂Σ⁺/∂(f_z) : f_zzz and ∂Σ⁺/∂(h_x) : h_xxx (the noise models F and
# R enter without differentiation, and their second derivatives are already
# used). The first-order kernels are linear in (f_zz, h_xx, F_z, R_x) with
# exactly these sensitivities as coefficients. Evaluating them with (f_zz, h_xx)
# replaced by their derivatives along one input z_j and (F_z, R_x) set to zero
# therefore yields column j of the missing term, which is added to the
# substep's local second derivatives before the chain rule over substeps. The
# third derivatives of the nominal map and the observation function come from
# nested single-direction duals (`_third_derivative`).
#
# On by default. The paper omits these terms; `THIRD_ORDER_EXPANSION[] = false`
# drops them (with them a solver iteration of the Earth-to-Mars and CRTBP
# examples takes two to three times as long).
const THIRD_ORDER_EXPANSION = Ref(true)
_third_order_applies(model) = THIRD_ORDER_EXPANSION[]

# Third derivatives T[a, i, j, k] = ∂³f_a/∂v_i∂v_j∂v_k by nested duals with one
# partial each: f at v + εA e_i + εB e_j + εC e_k carries
# the entry as its εA εB εC coefficient. Each unordered triple i ≤ j ≤ k is
# evaluated once (p(p+1)(p+2)/6 evaluations rather than p³), and the input is a
# static vector built in place, so nothing is allocated besides T. The three
# levels have tags of their own so their directions are not confused.
struct _ThirdOrderDirectionA end
struct _ThirdOrderDirectionB end
struct _ThirdOrderDirectionC end
const _ThirdTagC = ForwardDiff.Tag{_ThirdOrderDirectionC,Float64}
const _ThirdTagB = ForwardDiff.Tag{_ThirdOrderDirectionB,ForwardDiff.Dual{_ThirdTagC,Float64,1}}
const _ThirdTagA = ForwardDiff.Tag{_ThirdOrderDirectionA,
    ForwardDiff.Dual{_ThirdTagB,ForwardDiff.Dual{_ThirdTagC,Float64,1},1}}

# The order of the tags follows their nesting (C inside B inside A). ForwardDiff
# orders tags by the count of their first compilation (`tagcount`), which
# depends on the code that meets them first and need not follow the nesting,
# and code that combines duals of different tags nests them by that order. An
# order that disagrees with the nesting would build values with the levels
# swapped, which then cannot be converted back to Float64 (e.g. in the Vern7
# integration of the CRTBP example). Tags created elsewhere keep ForwardDiff's
# order.
ForwardDiff.:≺(::Type{_ThirdTagC}, ::Type{_ThirdTagB}) = true
ForwardDiff.:≺(::Type{_ThirdTagB}, ::Type{_ThirdTagC}) = false
ForwardDiff.:≺(::Type{_ThirdTagC}, ::Type{_ThirdTagA}) = true
ForwardDiff.:≺(::Type{_ThirdTagA}, ::Type{_ThirdTagC}) = false
ForwardDiff.:≺(::Type{_ThirdTagB}, ::Type{_ThirdTagA}) = true
ForwardDiff.:≺(::Type{_ThirdTagA}, ::Type{_ThirdTagB}) = false

@inline function _third_order_seed(value::Float64, l::Int, i::Int, j::Int, k::Int)
    e(c) = ifelse(c, 1.0, 0.0)
    C(a, b) = ForwardDiff.Dual{_ThirdTagC}(a, b)
    B(a, b) = ForwardDiff.Dual{_ThirdTagB}(a, b)
    return ForwardDiff.Dual{_ThirdTagA}(B(C(value, e(l == k)), C(e(l == j), 0.0)),
        B(C(e(l == i), 0.0), C(0.0, 0.0)))
end

@inline _third_order_coefficient(y) =
    ForwardDiff.partials(ForwardDiff.partials(ForwardDiff.partials(y, 1), 1), 1)

_third_derivative(f, v::SVector{p,Float64}) where {p} = _third_derivative!(zeros(length(f(v)), p, p, p), f, v)

# Into `T` (rows: the outputs of f).
function _third_derivative!(T::Array{Float64,4}, f::F, v::SVector{p,Float64}) where {F,p}
    for k in 1:p, j in 1:k, i in 1:j
        y = f(SVector{p}(ntuple(l -> _third_order_seed(v[l], l, i, j, k), Val(p))))
        for a in axes(T, 1)
            c = _third_order_coefficient(y[a])
            T[a, i, j, k] = c; T[a, i, k, j] = c; T[a, j, i, k] = c
            T[a, j, k, i] = c; T[a, k, i, j] = c; T[a, k, j, i] = c
        end
    end
    return T
end

# The functions differentiated three times. They are callable structs with the
# nominal dimensions as type parameters, so `SVector{n}` is built from a
# compile-time `n`, and they store the substep time instead of capturing it (the
# substep loop reassigns it, so a closure would box it). The nested-dual
# evaluations therefore dispatch statically and do not allocate.
struct _NominalSubstep{n,m,M,T}
    nominal::M
    t::T
    dt::T
end
_NominalSubstep{n,m}(nominal, t, dt) where {n,m} =
    _NominalSubstep{n,m,typeof(nominal),typeof(t)}(nominal, t, dt)
function (f::_NominalSubstep{n,m})(v) where {n,m}
    x = SVector{n}(ntuple(i -> v[i], Val(n)))
    u = SVector{m}(ntuple(i -> v[n+i], Val(m)))
    return discrete_dynamics(f.nominal, KnotPoint(x, u, f.t, f.dt))
end

struct _ObservationAt{n,O,T}
    observation::O
    t::T
end
_ObservationAt{n}(observation, t) where {n} = _ObservationAt{n,typeof(observation),typeof(t)}(observation, t)
(h::_ObservationAt{n})(v) where {n} = evaluate(h.observation, SVector{n}(ntuple(i -> v[i], Val(n))), h.t)

# Third derivatives of the nominal map at the start of every substep and of the
# scheduled observations at its end, at the points jacobian_computation! uses,
# into the workspace (see `_ThirdOrderWorkspace`; `observations[k]` lists the
# scheduled observations of substep k). After an impulse the substeps see the
# zeroed impulse and have no input.
_substep_third_derivatives(model, z) = _substep_third_derivatives!(_ThirdOrderWorkspace(), model, z)

# With scratch lent by `pool`; return it with `_return_third_order_workspace!`.
_lend_third_order_workspace!(pool, model, z) =
    _substep_third_derivatives!(_borrow_third_order_workspace(pool), model, z)

# The nominal dimensions become type parameters (they are constants of the
# nominal map's type, so this dispatch is usually static).
function _substep_third_derivatives!(ws::_ThirdOrderWorkspace, model, z)
    nominal = model.model_dyn_nominal
    return _substep_third_derivatives!(ws, model, z, Val(state_dim(nominal)), Val(control_dim(nominal)))
end

function _substep_third_derivatives!(ws::_ThirdOrderWorkspace, model, z, ::Val{n}, ::Val{m}) where {n,m}
    cov = model.model_dyn_cov
    schedule = cov.obs_schedule
    nominal = model.model_dyn_nominal
    p = n + m
    nsub = length(schedule.dts)
    nobs = size(schedule.obs_available, 2)
    xz, uz = state(z, Val(:nominal)), control(z, Val(:nominal))
    length(xz) == n && length(uz) == m ||
        throw(DimensionMismatch("the nominal state and control of the knot point do not match the nominal map"))
    x = SVector{n}(ntuple(i -> Float64(xz[i]), Val(n)))
    u = SVector{m}(ntuple(i -> Float64(uz[i]), Val(m)))
    t = Float64(time(z))
    _third_order_reserve!(ws.dynamics, nsub)
    _third_order_reserve_lists!(ws.observation_tensors, nsub)
    _third_order_reserve_lists!(ws.observations, nsub)
    length(ws.x) == n || resize!(ws.x, n)
    for k in 1:nsub
        dt = Float64(schedule.dts[k])
        T3 = ws.dynamics[k] = _third_order_sized(ws.dynamics[k], (n, p, p, p))
        _third_derivative!(T3, _NominalSubstep{n,m}(nominal, t, dt), vcat(x, u))
        if model.is_impulsive && k > 1
            # After the impulse the substep has no input (_drop_input_derivatives!).
            T3[:, n+1:end, :, :] .= 0
            T3[:, :, n+1:end, :] .= 0
            T3[:, :, :, n+1:end] .= 0
        end
        f = cov.Dn[k].f
        x = SVector{n}(ntuple(i -> Float64(f[i]), Val(n)))
        model.is_impulsive && (u = SVector{m}(substep_control(nominal, u, false)))
        t += dt
        tensors = _third_order_reserve!(ws.observation_tensors[k], nobs)
        scheduled = ws.observations[k]
        empty!(scheduled)
        # The point crosses the dispatch on the observation type in the workspace.
        copyto!(ws.x, x)
        ws.t = t
        _scheduled_observation_third_derivatives!(ws, tensors, scheduled, schedule, k, model.model_obs, 1, Val(n))
    end
    return ws
end

# The scheduled observations of substep k, the tuple of observation models
# traversed by recursion (indexing a tuple of different types at run time boxes it).
@inline function _scheduled_observation_third_derivatives!(ws, tensors, scheduled, schedule, k, observations::Tuple,
        j::Int, ::Val{n}) where {n}
    if schedule.obs_available[k, j]
        H3 = _observation_third_derivative!(ws, tensors, j, first(observations), Val(n))
        push!(scheduled, (j, schedule.obs_indices[k, j]) => H3)
    end
    return _scheduled_observation_third_derivatives!(ws, tensors, scheduled, schedule, k, Base.tail(observations), j + 1, Val(n))
end
@inline _scheduled_observation_third_derivatives!(ws, tensors, scheduled, schedule, k, ::Tuple{}, j::Int, ::Val) = nothing

function _observation_third_derivative!(ws::_ThirdOrderWorkspace, tensors, j, observation, ::Val{n}) where {n}
    x = SVector{n}(ntuple(i -> ws.x[i], Val(n)))
    H3 = tensors[j] = _third_order_sized(tensors[j], (output_dim(observation), n, n, n))
    return _third_derivative!(H3, _ObservationAt{n}(observation, ws.t), x)
end

# The expansion blocks the columns overwrite, saved into the workspace and
# restored afterwards.
@inline _third_order_copy!(destination::Array{Float64,N}, source::AbstractArray{<:Any,N}) where {N} =
    copyto!(_third_order_sized(destination, size(source)), source)

function _save_third_order_blocks!(ws::_ThirdOrderWorkspace, D, F1, F2, cov, scheduled)
    ws.saved_hess = _third_order_copy!(ws.saved_hess, D.hess_f)
    ws.saved_noise_first = _third_order_copy!(ws.saved_noise_first, F1.jac_F)
    ws.saved_noise_second = _third_order_copy!(ws.saved_noise_second, F2.jac_F)
    # Indexed by observation (the scheduled ones change between substeps, and
    # so would the shapes at a position in that list).
    _third_order_reserve!(ws.saved_hxx, length(cov.Hs))
    _third_order_reserve!(ws.saved_Rx, length(cov.Rs))
    for ((j, idx), _) in scheduled
        ws.saved_hxx[j] = _third_order_copy!(ws.saved_hxx[j], cov.Hs[j][idx].hxx)
        ws.saved_Rx[j] = _third_order_copy!(ws.saved_Rx[j], cov.Rs[j][idx].Rx)
    end
    return nothing
end

function _restore_third_order_blocks!(ws::_ThirdOrderWorkspace, D, F1, F2, cov, scheduled)
    copyto!(D.hess_f, ws.saved_hess)
    copyto!(F1.jac_F, ws.saved_noise_first)
    copyto!(F2.jac_F, ws.saved_noise_second)
    for ((j, idx), _) in scheduled
        copyto!(cov.Hs[j][idx].hxx, ws.saved_hxx[j])
        copyto!(cov.Rs[j][idx].Rx, ws.saved_Rx[j])
    end
    return nothing
end

# The noise and observation-noise derivatives are zero while forming columns.
function _clear_third_order_noise!(F1, F2, cov, scheduled)
    fill!(F1.jac_F, 0)
    fill!(F2.jac_F, 0)
    for ((j, idx), _) in scheduled
        fill!(cov.Rs[j][idx].Rx, 0)
    end
    return nothing
end

# Column `col` of the substituted second derivatives: f_zz ← ∂f_zz/∂z_col, and
# h is evaluated at the substep end, x⁺ = f(z): ∂h_xx/∂z_col = h_xxx · f_z[:, col].
function _third_order_substitute!(D, cov, T3, scheduled, n, col)
    # hess_f has p rows (persistent inputs below the state); the state rows carry f.
    @views D.hess_f[1:n, :, :] .= T3[:, :, :, col]
    for ((j, idx), H3) in scheduled
        hxx = cov.Hs[j][idx].hxx
        fill!(hxx, 0)
        for c in 1:n
            @views hxx .+= H3[:, :, :, c] .* D.jac_f[c, col]
        end
    end
    return nothing
end

# Column j of the missing term for substep k, from the first-order kernels.
function _third_order_columns(kcov, zi, k, cache, third::_ThirdOrderWorkspace)
    D = kcov.Dn[k]
    F1, F2 = kcov.Fn[k], kcov.Fn[k+1]
    n, m = size(D.fx, 1), size(D.fu, 2)
    p = n + m
    has_P = kcov.planning && !isempty(zi.x_est_cov)
    T3 = third.dynamics[k]
    scheduled = third.observations[k]
    _save_third_order_blocks!(third, D, F1, F2, kcov, scheduled)
    dSigma3 = third.columns_first = _third_order_sized(third.columns_first, (n^2, p, p))
    dP3 = third.columns_second = _third_order_sized(third.columns_second, (n^2, p, p))
    fill!(dSigma3, 0)
    fill!(dP3, 0)
    try
        _clear_third_order_noise!(F1, F2, kcov, scheduled)
        for j in 1:p
            _third_order_substitute!(D, kcov, T3, scheduled, n, j)
            jacobian_err_cov!(kcov, zi, k, cache)
            has_P && jacobian_est_cov!(kcov, zi, k, cache)
            # The cache stores covariance outputs as n x n matrices; copying them
            # in column-major order gives the n^2 rows of the column.
            copyto!(view(dSigma3, :, 1:n, j), cache.dSigmadx)
            copyto!(view(dSigma3, :, n+1:p, j), cache.dSigmadu)
            if has_P
                copyto!(view(dP3, :, 1:n, j), cache.dPdx)
                copyto!(view(dP3, :, n+1:p, j), cache.dPdu)
            end
        end
    finally
        _restore_third_order_blocks!(third, D, F1, F2, kcov, scheduled)
    end
    return dSigma3, dP3, has_P
end

# Add the symmetrized missing terms to the substep's local second derivatives.
function _add_third_order_terms!(cache, dSigma3, dP3, has_P, n, m)
    _add_third_order_block!(cache.dSigmadxx, cache.dSigmadux, cache.dSigmaduu, dSigma3, n, m)
    has_P && _add_third_order_block!(cache.dPdxx, cache.dPdux, cache.dPduu, dP3, n, m)
    return nothing
end

# The blocks have n^2 leading rows in column-major order, as (n^2, ., .) or
# (n, n, ., .) arrays; linear indices serve both ranks (a reshape would
# allocate an array header). Column c (zero-based) of a block starts at N*c.
function _add_third_order_block!(xx, ux, uu, d3, n, m)
    N, p = n^2, n + m
    length(xx) == N * n * n && length(ux) == N * m * n && length(uu) == N * m * m &&
        size(d3) == (N, p, p) || throw(DimensionMismatch("third-order columns and second-order blocks differ"))
    for j in 1:n, i in 1:n
        _add_symmetrized_column!(xx, (i - 1) + n * (j - 1), d3, (i - 1) + p * (j - 1), (j - 1) + p * (i - 1), N)
    end
    for i in 1:n, r in 1:m
        _add_symmetrized_column!(ux, (r - 1) + m * (i - 1), d3, (n + r - 1) + p * (i - 1), (i - 1) + p * (n + r - 1), N)
    end
    for s in 1:m, r in 1:m
        _add_symmetrized_column!(uu, (r - 1) + m * (s - 1), d3, (n + r - 1) + p * (n + s - 1), (n + s - 1) + p * (n + r - 1), N)
    end
    return nothing
end

# dest column `c` += (d3 column `c1` + d3 column `c2`) / 2, columns of length N.
@inline function _add_symmetrized_column!(dest, c, d3, c1, c2, N)
    @inbounds for row in 1:N
        dest[N * c + row] += (d3[N * c1 + row] + d3[N * c2 + row]) / 2
    end
    return dest
end
