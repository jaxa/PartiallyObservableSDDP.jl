"""
    _ThirdOrderWorkspace

Scratch of the third-order completion of the second-order belief expansion
(third_order_expansion.jl): the third derivatives of the nominal map per
substep and of the scheduled observations, the expansion blocks it overwrites
and restores, and the columns of the missing term. Arrays are replaced only
when a map of another shape uses the workspace, so repeated expansions of one
map allocate nothing. Pools lend these alongside their derivative caches.
"""
mutable struct _ThirdOrderWorkspace
    # Third derivatives: n × p × p × p per substep (p = n + m) and ny × n × n × n
    # per substep and observation; `observations[k]` pairs the scheduled ones
    # with their expansion indices.
    dynamics::Vector{Array{Float64,4}}
    observation_tensors::Vector{Vector{Array{Float64,4}}}
    observations::Vector{Vector{Pair{Tuple{Int,Int},Array{Float64,4}}}}
    # Point of the derivatives, read across the dispatch on an observation type
    # (an isbits argument of a dynamic call would be boxed).
    x::Vector{Float64}
    t::Float64
    # Blocks overwritten while forming the columns, and the columns.
    saved_hess::Array{Float64,3}
    saved_noise_first::Array{Float64,3}
    saved_noise_second::Array{Float64,3}
    saved_hxx::Vector{Array{Float64,3}}
    saved_Rx::Vector{Array{Float64,3}}
    columns_first::Array{Float64,3}
    columns_second::Array{Float64,3}
end
_ThirdOrderWorkspace() = _ThirdOrderWorkspace(Array{Float64,4}[], Vector{Array{Float64,4}}[],
    Vector{Pair{Tuple{Int,Int},Array{Float64,4}}}[], Float64[], 0.0,
    zeros(0, 0, 0), zeros(0, 0, 0), zeros(0, 0, 0), Array{Float64,3}[], Array{Float64,3}[],
    zeros(0, 0, 0), zeros(0, 0, 0))

# `array` if it has the size `dims`, a new array otherwise.
@inline _third_order_sized(array::Array{Float64,N}, dims::NTuple{N,Int}) where {N} =
    size(array) == dims ? array : Array{Float64,N}(undef, dims)

# Grow `arrays` to at least `count` entries (new entries empty).
function _third_order_reserve!(arrays::Vector{Array{Float64,N}}, count::Integer) where {N}
    while length(arrays) < count
        push!(arrays, Array{Float64,N}(undef, ntuple(_ -> 0, Val(N))))
    end
    return arrays
end
function _third_order_reserve_lists!(lists::Vector{Vector{T}}, count::Integer) where {T}
    while length(lists) < count
        push!(lists, T[])
    end
    return lists
end

"""
    _FullCovKernelViews{T}

Storage of the dimension-free views of a full-covariance update map
(`_FullCovKernelData`, kernel_data.jl), refilled from the map at every
derivative evaluation: they only collect references, so they always hold the
arrays the map currently owns, and refilling allocates nothing once the
vectors have their lengths. The feedback gain of the knot point
(`_BeliefKnotIndex`) is copied here as well.
"""
mutable struct _FullCovKernelViews{T}
    Dn::Vector{_ExpansionBlocks{T}}
    Fn::Vector{_NoiseExpansionBlocks{T}}
    Hs::Vector{Vector{ObservationsExpansion{T}}}
    Rs::Vector{Vector{ObservationsNoiseExpansion{T}}}
    dts::Vector{T}
    obs_available::Matrix{Bool}
    obs_indices::Matrix{Int}
    U_bar::Vector{Vector{Matrix{T}}}
    Gamma::Vector{Vector{Matrix{T}}}
    PXi::Vector{Vector{Matrix{T}}}
    P_tilde_nGamma::Vector{Vector{Matrix{T}}}
    K::Matrix{T}
end
_FullCovKernelViews{T}() where {T} = _FullCovKernelViews{T}(_ExpansionBlocks{T}[], _NoiseExpansionBlocks{T}[],
    Vector{ObservationsExpansion{T}}[], Vector{ObservationsNoiseExpansion{T}}[], T[],
    Matrix{Bool}(undef, 0, 0), Matrix{Int}(undef, 0, 0), Vector{Matrix{T}}[], Vector{Matrix{T}}[],
    Vector{Matrix{T}}[], Vector{Matrix{T}}[], Matrix{T}(undef, 0, 0))

"""
    _Gamma3Workspace{T}

Scratch of `_gamma3_second_derivatives!` for one shape: n states, ny
observations, m controls and nw noise inputs (`dims`). The derivative caches
keep one per shape they meet.
"""
mutable struct _Gamma3Workspace{T}
    dims::NTuple{4,Int}
    # R⁻¹ (its LU pivots and the work LAPACK asks for) and R⁻¹ R_c R⁻¹.
    Rinv::Matrix{T}
    ipiv::Vector{LinearAlgebra.BlasInt}
    inverse_work::Vector{T}
    RiRx::Vector{Matrix{T}}
    # Slices of hxx, Rx and Rxx, products with n x ny, ny x ny and n x n shapes.
    hc::Matrix{T}
    hd::Matrix{T}
    Rc::Matrix{T}
    Rd::Matrix{T}
    Rcd::Matrix{T}
    hxRi::Matrix{T}
    left1::Matrix{T}
    left2::Matrix{T}
    obs1::Matrix{T}
    obs2::Matrix{T}
    obs3::Matrix{T}
    state1::Matrix{T}
    state2::Matrix{T}
    state3::Matrix{T}
    # M = hxᵀ R⁻¹ hx, its derivatives M_c and M_cd (c <= d), M_i, F2_i, and the
    # terms of one Γ3_ij.
    M::Matrix{T}
    Mc::Vector{Matrix{T}}
    Mcd::Vector{Matrix{T}}
    Mi::Vector{Matrix{T}}
    Fi::Vector{Matrix{T}}
    Mij::Matrix{T}
    Msum::Matrix{T}
    Fij::Matrix{T}
    Fsum::Matrix{T}
    G1::Matrix{T}
    G2::Matrix{T}
    G3::Matrix{T}
    G4::Matrix{T}
end
function _Gamma3Workspace{T}(n::Int, ny::Int, m::Int, nw::Int) where {T}
    p = n + m
    matrices(count, rows, cols) = [zeros(T, rows, cols) for _ in 1:count]
    return _Gamma3Workspace{T}((n, ny, m, nw),
        zeros(T, ny, ny), zeros(LinearAlgebra.BlasInt, ny), zeros(T, _getri_work_length(T, ny)),
        matrices(n, ny, ny),
        zeros(T, ny, n), zeros(T, ny, n), zeros(T, ny, ny), zeros(T, ny, ny), zeros(T, ny, ny),
        zeros(T, n, ny), zeros(T, n, ny), zeros(T, n, ny),
        zeros(T, ny, ny), zeros(T, ny, ny), zeros(T, ny, ny),
        zeros(T, n, n), zeros(T, n, n), zeros(T, n, n),
        zeros(T, n, n), matrices(n, n, n), matrices(div(n * (n + 1), 2), n, n),
        matrices(p, n, n), matrices(p, n, nw),
        zeros(T, n, n), zeros(T, n, n), zeros(T, n, nw), zeros(T, n, nw),
        zeros(T, n, nw), zeros(T, n, nw), zeros(T, n, nw), zeros(T, n, nw))
end

function _gamma3_workspace!(workspaces::Vector{_Gamma3Workspace{T}}, n, ny, m, nw) where {T}
    dims = (Int(n), Int(ny), Int(m), Int(nw))
    for workspace in workspaces
        workspace.dims == dims && return workspace
    end
    workspace = _Gamma3Workspace{T}(dims...)
    push!(workspaces, workspace)
    return workspace
end

# The work length dgetri asks for (`LAPACK.getri!` queries it on every call;
# the blocked and unblocked inverses differ in rounding).
function _getri_work_length(::Type{Float64}, n::Int)
    n == 0 && return 1
    A = Matrix{Float64}(LinearAlgebra.I, n, n)
    ipiv = collect(LinearAlgebra.BlasInt, 1:n)
    work = zeros(1)
    info = Ref{LinearAlgebra.BlasInt}()
    ccall((LinearAlgebra.BLAS.@blasfunc(dgetri_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
        (Ref{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt},
         Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt}),
        n, A, n, ipiv, work, -1, info)
    LinearAlgebra.LAPACK.chklapackerror(info[])
    return max(1, Int(work[1]))
end
_getri_work_length(::Type, n::Int) = 0

"""
    CovarianceWorkspacePool{C}

Exclusive, lazily allocated derivative scratch of type `C` for belief maps.

Every belief map owns a pool. Maps prepared by one `copy_models` call share a
pool; a standalone `copy` gets its own. An evaluation borrows one workspace
for its duration and returns it, so the number of workspaces grows with the
number of concurrent evaluations, not with the number of threads or stages.
The workspaces hold scratch only; results retained between evaluations live
in the maps.
"""
struct CovarianceWorkspacePool{C}
    observation_dimensions::Vector{Int}
    derivative_order::Int
    # (Nx, Nu, Nw); workspace types carry only the element type, so the pool
    # supplies the dimensions.
    dimensions::NTuple{3,Int}
    available::Vector{C}
    # Scratch of the third-order completion, lent like the derivative caches.
    third_order::Vector{_ThirdOrderWorkspace}
    guard::ReentrantLock
end
CovarianceWorkspacePool(::Type{C}, ny, order; dimensions=(0, 0, 0)) where C =
    CovarianceWorkspacePool{C}(collect(Int, ny), order, NTuple{3,Int}(dimensions), C[],
        _ThirdOrderWorkspace[], ReentrantLock())

"An empty pool with the same workspace shape (private to its new owner)."
_private_workspace_pool(pool::CovarianceWorkspacePool{C}; derivative_order=pool.derivative_order) where C =
    CovarianceWorkspacePool(C, pool.observation_dimensions, derivative_order; dimensions=pool.dimensions)

"The pool shared by one model-copy batch for workspaces of this shape."
function _context_workspace_pool(pool::CovarianceWorkspacePool{C}, context::ModelCopyContext;
        derivative_order=pool.derivative_order) where C
    context.share_workspaces || return _private_workspace_pool(pool; derivative_order)
    key = (C, Tuple(pool.observation_dimensions), derivative_order, pool.dimensions)
    shared = get!(() -> _private_workspace_pool(pool; derivative_order), context.workspaces, key)
    return shared::CovarianceWorkspacePool{C}
end

function _validated_workspace_pool(pool::CovarianceWorkspacePool, ::Type{C}, ny, order;
        dimensions=(0, 0, 0)) where C
    pool isa CovarianceWorkspacePool{C} || throw(ArgumentError("incompatible covariance workspace pool"))
    pool.observation_dimensions == ny && pool.derivative_order == order &&
        pool.dimensions == NTuple{3,Int}(dimensions) ||
        throw(ArgumentError("covariance workspace dimensions or derivative order differ"))
    return pool
end

# Lock and unlock directly: the do-block form of `lock` builds a closure.
function _borrow_covariance_workspace(pool::CovarianceWorkspacePool{C}) where C
    lock(pool.guard)
    cached = try
        isempty(pool.available) ? nothing : pop!(pool.available)
    finally
        unlock(pool.guard)
    end
    return cached === nothing ? _new_covariance_workspace(pool)::C : cached
end

function _return_covariance_workspace!(pool::CovarianceWorkspacePool, cache)
    lock(pool.guard)
    try
        push!(pool.available, cache)
    finally
        unlock(pool.guard)
    end
    return nothing
end

function _borrow_third_order_workspace(pool::CovarianceWorkspacePool)
    lock(pool.guard)
    workspace = try
        isempty(pool.third_order) ? nothing : pop!(pool.third_order)
    finally
        unlock(pool.guard)
    end
    return workspace === nothing ? _ThirdOrderWorkspace() : workspace
end

_return_third_order_workspace!(pool::CovarianceWorkspacePool, ::Nothing) = nothing
function _return_third_order_workspace!(pool::CovarianceWorkspacePool, workspace::_ThirdOrderWorkspace)
    lock(pool.guard)
    try
        push!(pool.third_order, workspace)
    finally
        unlock(pool.guard)
    end
    return nothing
end

"Run `f(workspace)` with a workspace borrowed from `owner.workspace_pool`."
@inline function _with_covariance_workspace(f, owner)
    pool = owner.workspace_pool
    cache = _borrow_covariance_workspace(pool)
    try
        return f(cache)
    finally
        _return_covariance_workspace!(pool, cache)
    end
end

_full_second_order_available(cov) = cov.workspace_pool.derivative_order == 2
