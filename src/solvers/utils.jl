@enum(TrustRegionStatus, TR_UNSOLVED, TR_ILL_CONDITION, TR_CHOLESKY_FAIL, TR_MAX_ITERATIONS, TR_SOLVED)
"""
    trqp(H, g, Delta, D)

Solve the trust-region subproblem

    minimize    0.5 * x' * H * x + g' * x
    subject to  ||D * x|| <= Delta

Returns `(x, H_shifted, status)` where:
- `x` is the minimizer in x-space,
- `H_shifted` is `H + λ_factor * (D' * D)`, stabilized for feedback solves;
  its factorization shift can exceed the trust-region multiplier without
  changing the primal step. A positive-definite Newton step within the trust
  region returns the original Hessian unchanged,
- `status` is the solver status.
"""
struct TRQPCache{T}
    Dinv      :: Matrix{T}  # D^{-1}
    tildeH    :: Matrix{T}  # D^{-T} * H * D^{-1}
    Hnew      :: Matrix{T}  # tildeH + lambda I
    Hsym      :: Matrix{T}  # (Hnew + Hnew') / 2 (in-place)
    tildeg    :: Vector{T}  # D^{-1} * g
    lams      :: Vector{T}  # eigenvalues of tildeH
    evecs     :: Matrix{T}  # eigenvectors of tildeH
    y         :: Vector{T}  # current step in scaled space
    w         :: Vector{T}  # helper vector for lambda-update (L \ y)

    Tfull      :: Matrix{T}   # (nu × nu)
    d_T        :: Vector{T}   # (nu)      projected step
    Quu_T      :: Matrix{T}   # (nu × nu) tmp
    Quu_reg_T  :: Matrix{T}   # (nu × nu) T*Quu_reg*T'
    H_T        :: Matrix{T}   # (nu × nu)  T*Q[k].uu*T'
    g_T        :: Vector{T}   # (nu)      T*Q[k].u
    Tux        :: Matrix{T}   # (nu × nx) T*Q[k].ux
    Dscale_T   :: Matrix{T}   # (nu × nu) T*Dscale*T'
    Ktmp       :: Matrix{T}

    idx_free   :: Vector{Int}
    idx_active :: Vector{Int}
    Hreg_free  :: Matrix{T}
    d_free     :: Vector{T}
    x_work     :: Vector{T}
    x_clamp    :: Vector{T}
    g_free     :: Vector{T}
    H_free     :: Matrix{T}
    D_free     :: Matrix{T}
    is_active  :: BitVector

    # Preallocated LAPACK dsyevr workspace for the eigendecomposition in
    # trqp!, so that it does not allocate on every call. Only used when
    # T === Float64; other eltypes use eigen().
    eig_A      :: Matrix{T}
    eig_w      :: Vector{T}
    eig_Z      :: Matrix{T}
    eig_isuppz :: Vector{LinearAlgebra.BLAS.BlasInt}
    eig_work   :: Vector{T}
    eig_iwork  :: Vector{LinearAlgebra.BLAS.BlasInt}
end

function TRQPCache(T::Type, nx::Integer, nu::Integer)
    lwork, liwork = T === Float64 ? _syevr_workspace_sizes(nu) : (1, 1)
    TRQPCache{T}(
        Matrix{T}(undef, nu, nu),  # Dinv
        Matrix{T}(undef, nu, nu),  # tildeH
        Matrix{T}(undef, nu, nu),  # Hnew
        Matrix{T}(undef, nu, nu),  # Hsym
        Vector{T}(undef, nu),     # tildeg
        Vector{T}(undef, nu),     # lams
        Matrix{T}(undef, nu, nu),  # evecs
        Vector{T}(undef, nu),     # y
        Vector{T}(undef, nu),     # w

        Matrix{T}(undef, nu, nu),
        Vector{T}(undef, nu),
        Matrix{T}(undef, nu, nu),
        Matrix{T}(undef, nu, nu),
        Matrix{T}(undef, nu, nu),
        Vector{T}(undef, nu),
        Matrix{T}(undef, nu, nx),
        Matrix{T}(undef, nu, nu),
        Matrix{T}(undef, nu, nx),
        zeros(Int, nu),
        zeros(Int, nu),
        Matrix{T}(undef, nu, nu),
        Vector{T}(undef, nu),
        Vector{T}(undef, nu),
        Vector{T}(undef, nu),
        Vector{T}(undef, nu),
        Matrix{T}(undef, nu, nu),
        Matrix{T}(undef, nu, nu),
        falses(nu),

        Matrix{T}(undef, nu, nu),                              # eig_A
        Vector{T}(undef, nu),                                  # eig_w
        Matrix{T}(undef, nu, nu),                              # eig_Z
        Vector{LinearAlgebra.BLAS.BlasInt}(undef, 2 * max(nu, 1)),  # eig_isuppz
        Vector{T}(undef, lwork),                               # eig_work
        Vector{LinearAlgebra.BLAS.BlasInt}(undef, liwork),     # eig_iwork
    )
end

# dsyevr workspace-size query at the cache's maximum dimension, floored at
# the LAPACK documented minima so smaller runtime `n` are always covered.
function _syevr_workspace_sizes(nu::Integer)
    n = max(Int(nu), 1)
    A = zeros(Float64, n, n)
    w = Vector{Float64}(undef, n)
    Z = Matrix{Float64}(undef, n, n)
    isuppz = Vector{LinearAlgebra.BLAS.BlasInt}(undef, 2n)
    m = Ref{LinearAlgebra.BLAS.BlasInt}()
    info = Ref{LinearAlgebra.BLAS.BlasInt}()
    work_query = Vector{Float64}(undef, 1)
    iwork_query = Vector{LinearAlgebra.BLAS.BlasInt}(undef, 1)
    ccall(
        (LinearAlgebra.BLAS.@blasfunc(dsyevr_), LinearAlgebra.BLAS.libblastrampoline),
        Cvoid,
        (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{Float64}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ref{Float64}, Ref{Float64},
         Ref{LinearAlgebra.BLAS.BlasInt}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ref{Float64}, Ptr{LinearAlgebra.BLAS.BlasInt},
         Ptr{Float64}, Ptr{Float64}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{LinearAlgebra.BLAS.BlasInt},
         Ptr{Float64}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{LinearAlgebra.BLAS.BlasInt}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{LinearAlgebra.BLAS.BlasInt}, Clong, Clong, Clong),
        'V', 'A', 'U', n, A, n, 0.0, 0.0, 0, 0, -1.0,
        m, w, Z, n, isuppz, work_query, -1, iwork_query, -1, info, 1, 1, 1,
    )
    info[] == 0 || throw(LinearAlgebra.LAPACKException(info[]))
    lwork = max(Int(work_query[1]), 26n)
    liwork = max(Int(iwork_query[1]), 10n)
    return lwork, liwork
end

"""
    _symmetric_eigen_cached!(lams, evecs, tildeH, nH, cache)

Eigendecomposition of the upper triangle of `tildeH[1:nH, 1:nH]` into the
`lams`/`evecs` views, matching `eigen(Symmetric(tildeH))` bit for bit: the
same LAPACK routine (`dsyevr`, jobz='V', range='A', uplo='U', abstol=-1)
on the same values, in the same ascending order — only the workspace and
output buffers come from the cache instead of being allocated per call.
Non-Float64 eltypes keep the plain `eigen` path.
"""
function _symmetric_eigen_cached!(
        lams, evecs, tildeH, nH::Integer, cache::TRQPCache{Float64})
    n = Int(nH)
    A = cache.eig_A
    @inbounds for j in 1:n, i in 1:n
        A[i, j] = tildeH[i, j]
    end
    _symmetric_eigen_workspace!(A, cache.eig_w, cache.eig_Z,
        cache.eig_isuppz, cache.eig_work, cache.eig_iwork, n, true)
    @inbounds for i in 1:n
        lams[i] = cache.eig_w[i]
    end
    @inbounds for j in 1:n, i in 1:n
        evecs[i, j] = cache.eig_Z[i, j]
    end
    return nothing
end

# Destructive LAPACK call used by the cached TRQP eigendecomposition.
# The leading n-by-n block can be smaller than the allocated capacity.
# `vectors=false` keeps jobz='N' for eigenvalue-only use: requesting
# eigenvectors can change rounding near zero.
function _symmetric_eigen_workspace!(A::Matrix{Float64}, w::Vector{Float64},
        Z::Matrix{Float64}, isuppz::Vector{LinearAlgebra.BLAS.BlasInt},
        work::Vector{Float64}, iwork::Vector{LinearAlgebra.BLAS.BlasInt},
        n::Int, vectors::Bool)
    n == 0 && return nothing
    m = Ref{LinearAlgebra.BLAS.BlasInt}()
    info = Ref{LinearAlgebra.BLAS.BlasInt}()
    ccall(
        (LinearAlgebra.BLAS.@blasfunc(dsyevr_), LinearAlgebra.BLAS.libblastrampoline),
        Cvoid,
        (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{Float64}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ref{Float64}, Ref{Float64},
         Ref{LinearAlgebra.BLAS.BlasInt}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ref{Float64}, Ptr{LinearAlgebra.BLAS.BlasInt},
         Ptr{Float64}, Ptr{Float64}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{LinearAlgebra.BLAS.BlasInt},
         Ptr{Float64}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{LinearAlgebra.BLAS.BlasInt}, Ref{LinearAlgebra.BLAS.BlasInt},
         Ptr{LinearAlgebra.BLAS.BlasInt}, Clong, Clong, Clong),
        vectors ? 'V' : 'N', 'A', 'U', n, A, max(1, size(A, 1)), 0.0, 0.0, 0, 0, -1.0,
        m, w, Z, max(1, size(Z, 1)),
        isuppz, work, length(work), iwork, length(iwork), info, 1, 1, 1,
    )
    info[] == 0 || throw(LinearAlgebra.LAPACKException(info[]))
    return nothing
end

@inline function _control_trust_region_scale_block!(
        dest, base, hessian, control, indices, lower, upper)
    T = eltype(dest)
    block_dimension = length(indices)
    block_dimension == 0 && return nothing

    magnitude_squared = zero(T)
    @inbounds for index in indices
        magnitude_squared += abs2(control[index])
    end
    # Near zero, measure the block step by its RMS value. Away from zero,
    # measure a relative block step. This prevents a matrix-valued control
    # from consuming the trust region merely because it has more entries.
    block_reference = max(sqrt(T(block_dimension)), sqrt(magnitude_squared))

    @inbounds for index in indices
        curvature = sqrt(max(abs(hessian[index, index]), eps(T)))
        scale = base[index, index] * curvature / block_reference
        dest[index, index] = clamp(scale, lower, upper)
    end
    return nothing
end

@inline _control_scaling_range(block::LayoutBlock) = block.indices

# The index ranges of `storage_blocks(values; role=:control)` (consecutive
# ranges with the lengths of the top-level components, in key order) from the
# axis type, or `nothing` when the axis does not list them. Building the
# blocks at run time would allocate in every stage of every backward pass.
@generated function _component_block_ranges(::Type{CA}) where {CA<:ComponentVector}
    axes = ComponentArrays.getaxes(CA)
    length(axes) == 1 || return nothing
    index = ComponentArrays.indexmap(axes[1])
    index isa NamedTuple || return nothing
    offset = 0
    ranges = UnitRange{Int}[]
    for key in keys(index)
        entry = index[key]
        indices = entry isa Integer ? entry : ComponentArrays.viewindex(entry)
        count = indices isa Integer ? 1 : length(indices)
        push!(ranges, offset + 1:offset + count)
        offset += count
    end
    return Tuple(ranges)
end
_component_block_ranges(::Type) = nothing

function _control_scaling_ranges(control, blocks, strategy::Symbol)
    if blocks === nothing && automatic_control_scaling(control)
        ranges = _component_block_ranges(typeof(control))
        if ranges !== nothing
            sum(length, ranges; init=0) == length(control) ||
                throw(DimensionMismatch("storage blocks do not cover vector"))
            return ranges
        end
    end
    if blocks === nothing
        if automatic_control_scaling(control)
            blocks = storage_blocks(control; role=:control)
        elseif strategy === :block_relative
            # Automatic scaling is disabled for this storage and no numerical
            # block policy was declared: the block-relative metric treats every
            # entry as its own scalar block.
            return Tuple(index:index for index in eachindex(control))
        else
            return (firstindex(control):lastindex(control),)
        end
    end
    ranges = Tuple(_control_scaling_range(block) for block in blocks)
    next_index = firstindex(control)
    for indices in ranges
        first(indices) == next_index || throw(DimensionMismatch(
            "control scaling blocks must cover the control in order without gaps or overlaps"))
        next_index += length(indices)
    end
    next_index == lastindex(control) + 1 || throw(DimensionMismatch(
        "control scaling blocks do not cover the control vector"))
    return ranges
end

@inline _declared_control_scaling_blocks(model) =
    get(model_layout(model).defaults, :control_scaling_blocks, nothing)

# Numerical control-scaling partition declared by a stage model, resolved once
# at solver construction. `model_layout` is rebuilt on every call for most
# maps, so the backward passes read the stored ranges instead of re-resolving
# the layout per stage and iteration.
const _ControlScalingBlocks = Union{Nothing,Tuple{Vararg{UnitRange{Int}}}}

function _resolved_control_scaling_blocks(model)::_ControlScalingBlocks
    blocks = _declared_control_scaling_blocks(model)
    blocks === nothing && return nothing
    return Tuple(UnitRange{Int}(_control_scaling_range(block)) for block in blocks)
end

_resolved_control_scaling_blocks(models::AbstractVector) =
    _ControlScalingBlocks[_resolved_control_scaling_blocks(model) for model in models]

function _control_trust_region_scale_blocks!(
        dest, base, hessian, control::AbstractVector, lower, upper; blocks=nothing)
    for indices in _control_scaling_ranges(control, blocks, :block_relative)
        _control_trust_region_scale_block!(
            dest, base, hessian, control, indices, lower, upper)
    end
    return dest
end

"""
    control_trust_region_scale!(dest, base, hessian, control, enabled; blocks=nothing)

Build the diagonal control metric used by the trust-region constraint. `base` is
always retained as a multiplicative user scale. Curvature contributes
`sqrt(abs(hessian[i, i]))`.

For a `ComponentVector`, every top-level component is treated as one block `B`
and its entries are divided by
`max(sqrt(length(B)), norm(control[B]))`. Thus the trust region measures an RMS
block step near zero and a relative block step away from zero, without allowing
large matrix-valued controls to dominate solely because of their dimension.

The `enabled` setting has three modes:

- `nothing`: enable scaling only for `ComponentVector` controls;
- `true`: enable scaling for all controls;
- `false`: return `base` unchanged.

Explicit `blocks` accepts public layout blocks or consecutive index ranges.
It fixes the same numerical partition for any vector storage, without changing
the automatic enable setting.
"""
function control_trust_region_scale!(
        dest, base, hessian, control, enabled::Union{Nothing,Bool}; blocks=nothing)
    apply_scaling = _automatic_control_scaling_enabled(control, enabled)
    apply_scaling || return base

    dimension = length(control)
    size(dest) == (dimension, dimension) || throw(DimensionMismatch(
        "dest must have size ($(dimension), $(dimension)); got $(size(dest))."))
    size(base) == size(dest) || throw(DimensionMismatch(
        "base must have size $(size(dest)); got $(size(base))."))
    size(hessian) == size(dest) || throw(DimensionMismatch(
        "hessian must have size $(size(dest)); got $(size(hessian))."))

    T = eltype(dest)
    fill!(dest, zero(T))
    lower = sqrt(eps(T))
    upper = inv(lower)
    return _control_trust_region_scale_blocks!(
        dest, base, hessian, control, lower, upper; blocks)
end

@inline _automatic_control_scaling_enabled(control, enabled::Union{Nothing,Bool}) =
    enabled === true || (enabled === nothing && automatic_control_scaling(control))

@inline function _multiply_diagonal_metrics!(destination, right)
    @inbounds for index in axes(destination, 1)
        destination[index, index] *= right[index, index]
    end
    return destination
end

function _jacobi_geomean_control_metric!(
        destination, physical_base, step_base, hessian,
        power, lower, upper)
    dimension = LinearAlgebra.checksquare(hessian)
    size(destination) == (dimension, dimension) || throw(DimensionMismatch(
        "destination must have size ($(dimension), $(dimension)).",
    ))
    size(physical_base) == size(destination) || throw(DimensionMismatch(
        "physical_base must have size $(size(destination)).",
    ))
    size(step_base) == size(destination) || throw(DimensionMismatch(
        "step_base must have size $(size(destination)).",
    ))
    T = eltype(destination)
    fill!(destination, zero(T))
    dimension == 0 && return destination

    maximum_diagonal = zero(T)
    @inbounds for index in 1:dimension
        diagonal = abs(hessian[index, index])
        isfinite(diagonal) || throw(DomainError(
            diagonal, "control Hessian diagonal must be finite",
        ))
        maximum_diagonal = max(maximum_diagonal, diagonal)
    end
    curvature_floor = max(eps(T) * maximum_diagonal, eps(T)^2)
    log_sum = zero(T)
    @inbounds for index in 1:dimension
        curvature = sqrt(max(abs(hessian[index, index]), curvature_floor))
        log_sum += log(curvature)
    end
    reference = exp(log_sum / T(dimension))
    @inbounds for index in 1:dimension
        curvature = sqrt(max(abs(hessian[index, index]), curvature_floor))
        coordinate_scale = clamp(
            (reference / curvature)^power, lower, upper,
        )
        destination[index, index] =
            physical_base[index, index] * step_base[index, index] /
            coordinate_scale
    end
    return destination
end

function _jacobi_block_geomean_control_metric!(
        destination, physical_base, step_base, hessian,
        control::AbstractVector, power, lower, upper; blocks=nothing)
    dimension = LinearAlgebra.checksquare(hessian)
    length(control) == dimension || throw(DimensionMismatch(
        "control must have length $dimension; got $(length(control))",
    ))
    size(destination) == (dimension, dimension) || throw(DimensionMismatch(
        "destination must have size ($(dimension), $(dimension)).",
    ))
    size(physical_base) == size(destination) || throw(DimensionMismatch(
        "physical_base must have size $(size(destination)).",
    ))
    size(step_base) == size(destination) || throw(DimensionMismatch(
        "step_base must have size $(size(destination)).",
    ))
    fill!(destination, zero(eltype(destination)))

    for indices in _control_scaling_ranges(control, blocks, :jacobi_block_geomean)
        _jacobi_geomean_control_metric_block!(
            destination, physical_base, step_base, hessian,
            indices, power, lower, upper,
        )
    end
    return destination
end

"""
    control_trust_region_scale!(destination, physical_base, step_base,
                                hessian, control, enabled, strategy,
                                power, lower, upper)

Build the feedforward trust-region metric. `strategy=:block_relative` uses the
block-relative automatic metric of
`control_trust_region_scale!(dest, base, hessian, control, true)`.
`strategy=:jacobi_geomean` uses one global geometric reference, while
`strategy=:jacobi_block_geomean` uses an independent reference for each
top-level `ComponentVector` block. Both Jacobi strategies use the diagonal
coordinate map

    delta_u = U * delta_ubar,
    U[i,i] = clamp((geomean(c) / c[i])^power, lower, upper),
    c[i] = sqrt(abs(hessian[i,i])).

The returned physical metric is `physical_base * step_base * inv(U)`. The
geometric normalization keeps the global trust-region radius unchanged while
equilibrating relative control directions. `step_base` is deliberately
separate from `physical_base` so an opt-in feedforward-only policy can change
the step radius without changing the feedback regularization.
"""
function control_trust_region_scale!(
        destination, physical_base, step_base, hessian, control,
        enabled::Union{Nothing,Bool}, strategy::Symbol,
        power::Real, lower::Real, upper::Real; blocks=nothing)
    _automatic_control_scaling_enabled(control, enabled) || return physical_base
    if strategy === :block_relative
        metric = control_trust_region_scale!(
            destination, physical_base, hessian, control, true; blocks,
        )
        return _multiply_diagonal_metrics!(metric, step_base)
    elseif strategy === :jacobi_geomean
        return _jacobi_geomean_control_metric!(
            destination, physical_base, step_base, hessian,
            power, lower, upper,
        )
    elseif strategy === :jacobi_block_geomean
        return _jacobi_block_geomean_control_metric!(
            destination, physical_base, step_base, hessian, control,
            power, lower, upper; blocks,
        )
    end
    throw(ArgumentError(
        "control scaling strategy must be :block_relative, :jacobi_geomean, or " *
        ":jacobi_block_geomean; " *
        "got $(repr(strategy))",
    ))
end

function _trqp_has_negative_curvature(lams::AbstractVector{T}) where T
    # An eigensolver roundoff allowance, not the much larger floor used to
    # condition a Cholesky factorization. In particular, a stiff positive
    # mode must not hide resolvable negative curvature in another direction.
    tolerance = T(length(lams)) * eps(T) * maximum(abs, lams)
    return minimum(lams) < -tolerance
end

function _trqp_factorization_shift(lams::AbstractVector{T}) where T
    floor = sqrt(eps(T)) * max(one(T), maximum(abs, lams))
    return max(zero(T), -minimum(lams) + floor)
end

function _trqp_spectral_step_norm!(step, gradient, lams, lower, offset)
    T = eltype(step)
    step_norm = zero(T)
    @inbounds for i in eachindex(step)
        # Form the distance above the PSD boundary separately. Adding a tiny
        # offset to a large multiplier first would lose near-hard-case roots.
        denominator = max(zero(T), lams[i] + lower) + offset
        step[i] = iszero(denominator) && iszero(gradient[i]) ?
            zero(T) : -gradient[i] / denominator
        step_norm = hypot(step_norm, step[i])
    end
    return step_norm
end

function _trqp_spectral_step!(step, gradient, lams, radius)
    T = eltype(step)
    negative_curvature = _trqp_has_negative_curvature(lams)
    lower = negative_curvature ? -minimum(lams) : zero(T)
    step_norm = _trqp_spectral_step_norm!(
        step, gradient, lams, lower, zero(T))
    if step_norm <= radius
        if negative_curvature
            # Hard case: the gradient is orthogonal to the minimum-eigenvalue
            # eigenspace. Complete the minimum-norm solution to the boundary.
            index = argmin(lams)
            step[index] = sqrt(max(zero(T),
                (radius - step_norm) * (radius + step_norm)))
        end
        return lower, TR_SOLVED
    end

    # The secular equation ||(H + lambda I)^-1 g|| = radius has a unique
    # root above the PSD boundary. Its upper bracket is feasible by construction.
    lo = zero(T)
    hi = norm(gradient) / radius
    isfinite(hi) && hi > zero(T) || return lower, TR_ILL_CONDITION
    # Roundoff in the norm and division can put the analytical upper bound
    # one ulp outside the ball. Establish a genuinely feasible endpoint before
    # updating either side of the bracket.
    while _trqp_spectral_step_norm!(step, gradient, lams, lower, hi) > radius
        hi *= T(2)
        isfinite(hi) || return lower, TR_ILL_CONDITION
    end
    offset = hi
    tolerance = sqrt(eps(T))
    for _ in 1:100
        step_norm = _trqp_spectral_step_norm!(step, gradient, lams, lower, offset)
        if step_norm <= radius
            hi = offset
            step_norm >= (one(T) - tolerance) * radius &&
                return lower + offset, TR_SOLVED
        else
            lo = offset
        end

        # Safeguarded Newton step for the reciprocal norm. Normalize the
        # weights to avoid squaring large steps near the PSD boundary.
        derivative = zero(T)
        if isfinite(step_norm) && step_norm > zero(T)
            @inbounds for i in eachindex(step)
                denominator = max(zero(T), lams[i] + lower) + offset
                derivative += (step[i] / step_norm)^2 / denominator
            end
        end
        candidate = offset + (step_norm / radius - one(T)) / derivative
        if !isfinite(candidate) || !(lo < candidate < hi)
            candidate = lo + (hi - lo) / T(2)
        end
        if candidate == lo || candidate == hi
            break
        end
        offset = candidate
    end
    step_norm = _trqp_spectral_step_norm!(step, gradient, lams, lower, hi)
    status = (one(T) - tolerance) * radius <= step_norm <= radius ?
        TR_SOLVED : TR_MAX_ITERATIONS
    return lower + hi, status
end

function trqp!(x, Hreg, H::AbstractMatrix{T}, g::AbstractVector{T}, Delta::T, D::AbstractMatrix{T}, cache::TRQPCache{T}) where T
    nH = size(H, 1)
    @assert size(H, 2) == nH
    @assert length(g) == nH
    @assert size(D, 1) == size(D, 2) == nH

    if nH == 0
        fill!(x, zero(T))
        fill!(Hreg, zero(T))
        return TR_SOLVED
    end
    isfinite(Delta) && Delta > zero(T) && all(isfinite, H) && all(isfinite, g) ||
        return TR_ILL_CONDITION

    Dinv   = @view cache.Dinv[1:nH,1:nH]
    tildeH = @view cache.tildeH[1:nH,1:nH]
    Hnew   = @view cache.Hnew[1:nH,1:nH]
    Hsym   = @view cache.Hsym[1:nH,1:nH]
    tildeg = @view cache.tildeg[1:nH]
    lams   = @view cache.lams[1:nH]
    evecs  = @view cache.evecs[1:nH,1:nH]
    y      = @view cache.y[1:nH]
    w      = @view cache.w[1:nH]

    @inbounds for i in 1:nH
        isfinite(D[i, i]) && D[i, i] > zero(T) || return TR_ILL_CONDITION
        for j in 1:nH
            Dinv[i, j] = i == j ? inv(D[i, i]) : zero(T)
        end
    end
    mul!(Hnew, H, Dinv)
    mul!(tildeH, Dinv', Hnew)
    mul!(tildeg, Dinv, g)
    all(isfinite, tildeH) && all(isfinite, tildeg) || return TR_ILL_CONDITION
    try
        _symmetric_eigen_cached!(lams, evecs, tildeH, nH, cache)
    catch error
        error isa LinearAlgebra.LAPACKException || rethrow()
        return TR_CHOLESKY_FAIL
    end
    all(isfinite, lams) || return TR_ILL_CONDITION

    # Preserve the accurate unshifted Cholesky solve for a positive-definite
    # interior model. A small eigenvalue alone does not justify damping its step.
    interior = false
    if minimum(lams) > zero(T)
        copyto!(Hsym, tildeH)
        factor = cholesky!(Symmetric(Hsym); check=false)
        if issuccess(factor)
            @inbounds for i in 1:nH
                y[i] = -tildeg[i]
            end
            ldiv!(factor, y)
            interior = all(isfinite, y) && norm(y) <= Delta
        end
    end
    trust_shift = zero(T)
    status = TR_SOLVED
    if !interior
        mul!(w, evecs', tildeg)
        trust_shift, status = _trqp_spectral_step!(y, w, lams, Delta)
        # y holds eigenbasis coordinates here. tildeg is not needed as a
        # gradient after this point and supplies the nonaliasing product
        # workspace.
        mul!(tildeg, evecs, y)
        copyto!(y, tildeg)
    end
    mul!(x, Dinv, y)

    # A successful unshifted Cholesky solve already established positive
    # definiteness for this feasible Newton step. Keep feedback on the same
    # model instead of damping weak positive directions with an eigenvalue floor.
    if interior
        copyto!(Hreg, H)
        return status
    end

    # Feedback factorizations need a strictly positive-definite matrix even
    # for PSD interior solutions and indefinite hard cases. This extra shift
    # does not enter the primal secular equation or its completion decision.
    factor_shift = max(trust_shift, _trqp_factorization_shift(lams))
    @inbounds for j in 1:nH, i in 1:nH
        Hreg[i, j] = H[i, j]
        if i == j
            Hreg[i, i] += factor_shift * D[i, i]^2
        end
    end
    return status
end

