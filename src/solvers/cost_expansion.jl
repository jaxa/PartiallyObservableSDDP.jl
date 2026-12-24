"""
    StateControlExpansion

Holds all of the terms for the expansion of the cost function at a single time step.
Provides views for the individual components for both the state and control. Internally,
the data is all stored in a contiguous block of memory as `[hess grad]`.

# Constructors
An expansion over both states and control is constructed using

    StateControlExpansion{T}(n,m)

Whereas an expansion over just the states can be created using

    StateControlExpansion{T}(n)

# Usage
Given a `StateControlExpansion` `E`, we can pull out the pieces of the gradient using

    E.grad  # (n+m,) gradient
    E.x     # (n,) state gradient
    E.u     # (m,) control gradient

We can similarly extract the pieces for the Hessian:

    E.hess # (n+m,n+m) Hessian
    E.xx # (n,n) state Hessian
    E.uu # (m,m) control Hessian
    E.ux # (m,n) Hessian cross-term
"""
struct StateControlExpansion{T}
    data::Matrix{T}
    hess::SubArray{T, 2, Matrix{T}, Tuple{Base.Slice{Base.OneTo{Int64}}, UnitRange{Int64}}, true}
    grad::SubArray{T, 1, Matrix{T}, Tuple{Base.Slice{Base.OneTo{Int64}}, Int64}, true}
    xx::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    x::SubArray{T,1,Matrix{T},Tuple{UnitRange{Int},Int},true}
    uu::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    ux::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    u::SubArray{T,1,Matrix{T},Tuple{UnitRange{Int},Int},true}
    function StateControlExpansion{T}(n,m) where T
        ix,iu = 1:n, n .+ (1:m)
        data = zeros(T,n+m,n+m+1)
        hess = view(data, :, 1:n+m)
        grad = view(data, :, n+m+1)
        xx = view(hess, ix, ix)
        ux = view(hess, iu, ix)
        uu = view(hess, iu, iu)
        x = view(grad, ix)
        u = view(grad, iu)
        hess .= zeros(n+m,n+m)
        new{T}(data, hess, grad, xx,x,uu,ux,u)
    end
    function StateControlExpansion{T}(n) where T
        ix = 1:n
        data = zeros(T,n,n+1)
        hess = view(data, :, 1:n)
        grad = view(data, :, n+1)
        xx = view(hess, ix, ix)
        x = view(grad, ix)
        hess .= zeros(n,n)
        new{T}(data, hess, grad, xx,x)
    end
end

"""
    CostExpansion

Represents the expansion of the cost function over the time horizon.
"""
struct CostExpansion{T} <: AbstractVector{StateControlExpansion{T}}
    data::Vector{StateControlExpansion{T}}
    const_hess::BitVector
    const_grad::BitVector
    function CostExpansion{T}(nx::Vector{<:Integer}, nu::Vector{<:Integer}) where T
        N = length(nx)
        data = [StateControlExpansion{T}(nx[k],nu[k]) for k = 1:N]
        const_hess = BitVector(undef, N)
        const_grad = BitVector(undef, N)
        new{T}(data, const_hess, const_grad)
    end
end
@inline CostExpansion{T}(n,m,N) where T = CostExpansion{T}(fill(n,N), fill(m,N))

# Array interface
Base.getindex(E::CostExpansion, i::Int) = Base.getindex(E.data, i)

"""
    FullStateExpansion(E::CostExpansion, model::AbstractDiscreteMap)

Create a vector of expansions over the state and control, for the full
state vector `x`, given the `E`, the expansion on the error state.
"""
FullStateExpansion(E::CostExpansion, model::AbstractDiscreteMap) =
    FullStateExpansion(state_geometry(model), E, model)

function FullStateExpansion(::EuclideanState, E::CostExpansion, model::AbstractDiscreteMap)
    # Create a CostExpansion linked to error cost expansion
    @assert errstate_dim(model) == state_dim(model)
    return E
end

"""
    cost_expansion!(obj, E, Z)

Evaluate the expansion of the objective `obj` about the trajectory `Z`, storing
the result in `E`.
"""
function cost_expansion!(obj::Objective, E::CostExpansion, Z)
    _foreach_knot(eachindex(Z)) do k
        _with_diffmethod(obj.diffmethod[k]) do diffmethod
            _stage_cost_expansion!(diffmethod, obj.cost[k], E[k], Z[k])
        end
    end
end

"""
    _foreach_knot(f, indices)

Call `f(k)` for each `k` in `indices`, as a `Threads.@threads` loop when Julia
runs with several threads and as a plain loop with one. `@threads` creates
tasks even on a single thread, which allocates in every expansion loop. The
calls must be independent of each other, as for `@threads`.
"""
@inline function _foreach_knot(f::F, indices) where {F}
    if Threads.nthreads() == 1
        for k in indices
            f(k)
        end
    else
        Threads.@threads for k in indices
            f(k)
        end
    end
    return nothing
end

# The expansion of one knot's cost behind a function barrier: the stage costs
# and their differentiation methods are stored in abstractly typed vectors, so
# this call dispatches at runtime; taking the expansion rather than its
# gradient and Hessian views keeps those views from being boxed for that call.
function _stage_cost_expansion!(diffmethod, cost, Ek::StateControlExpansion, z)
    gradient!(diffmethod, cost, Ek.grad, z)
    hessian!(diffmethod, cost, Ek.hess, z)
    return nothing
end

