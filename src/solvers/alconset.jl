abstract type AbstractALConstraintSet{T} end

struct ALConstraintSet{T} <: AbstractALConstraintSet{T}
    constraints::Vector{ALConstraint{T}}
    c_max::Vector{T}
    mu_max::Vector{T}
    Zref::Ref{SampledTrajectory}
    Eref::Ref{CostExpansion}
    # Heap copies of the trajectories handed to `settraj!` (see
    # `_cached_trajectory_index!`).
    Zcache::Vector{SampledTrajectory}
end
ALConstraintSet{T}(constraints, c_max, mu_max, Zref, Eref) where T =
    ALConstraintSet{T}(constraints, c_max, mu_max, Zref, Eref, SampledTrajectory[])

function ALConstraintSet{T}() where T
    constraints = ALConstraint{T}[]
    c_max = T[]
    mu_max = T[]
    Z = SampledTrajectory(AbstractKnotPoint{Any,Any,Vector{T},T}[])
    Zref = Ref{SampledTrajectory}(Z)
    E = CostExpansion{T}(0,0,0)
    Eref = Ref{CostExpansion}(E)

    ALConstraintSet{T}(constraints, c_max, mu_max, Zref, Eref)
end

function initialize!(conset::ALConstraintSet{T}, cons::ConstraintList,
                     Z::SampledTrajectory, opts,
                     costs, E=CostExpansion{T}(dims(Z)[1:2]...)) where T
    N = length(Z)
    nx,nu = cons.nx, cons.nu
    ncon = length(cons)
    @assert all(k->state_dim(Z,k) == nx[k], 1:N)
    @assert all(k->control_dim(Z,k) == nu[k], 1:N)
    @assert length(Z) == length(cons.p)
    for i = 1:ncon
        alcon = ALConstraint{T}(Z, cons[i], cons.inds[i], costs, E, sig=cons.sigs[i],
                                diffmethod=cons.diffs[i], opts=constraint_options(T, cons, i, opts.constraint_defaults))
        push!(conset.constraints, alcon)
    end
    resize!(conset.c_max, length(Z))
    resize!(conset.mu_max, ncon)
    conset.c_max .= 0
    conset.mu_max .= 0
    conset.Zref[] = Z
    conset.Eref[] = E
    return
end

# Indexing and Iteration
@inline Base.length(conset::AbstractALConstraintSet) = length(conset.constraints)
Base.firstindex(::AbstractALConstraintSet) = 1

function Base.iterate(conset::AbstractALConstraintSet)
    isempty(conset.constraints) ? nothing : (conset.constraints[1], 1)
end

function Base.iterate(conset::AbstractALConstraintSet, state::Int)
    state >= length(conset) ? nothing : (conset.constraints[state+1], state+1)
end

# Methods
for method in (:evaluate_constraints!, :constraint_jacobians!)
    @eval function $method(conset::AbstractALConstraintSet)
        for alcon in conset.constraints
            $method(alcon)
        end
    end
    @eval function $method(conset::AbstractALConstraintSet, Z::SampledTrajectory)
        # Store the trajectory in each constraint, only when it differs from
        # the current one, and evaluate through the one-argument method.
        if Z !== conset.Zref[]
            settraj!(conset, Z)
        end
        $method(conset)
    end
end

function constraint_jacobian_derivatives!(conset::AbstractALConstraintSet)
    for con in conset.constraints
        constraint_jacobian_derivatives!(con)
    end
end

function constraint_jacobian_derivatives!(conset::AbstractALConstraintSet, Z::SampledTrajectory)
    if Z !== conset.Zref[]
        settraj!(conset, Z)
    end
    for con in conset.constraints
        constraint_jacobian_derivatives!(con)
    end
end

function alcost(conset::AbstractALConstraintSet{T}) where T
    for alcon in conset.constraints
        alcost(alcon)
    end
end

for method in (:algrad!, :alhess!, :dualupdate!, :penaltyupdate!,
        :reset_duals!, :reset_penalties!)
    @eval function $method(conset::AbstractALConstraintSet, args...)
        for alcon in conset.constraints
            $method(alcon, args...)
        end
    end
end

function add_alcost_expansion!(conset::AbstractALConstraintSet, E::CostExpansion)
    for alcon in conset.constraints
        add_alcost_expansion!(alcon)
    end
end

# A trajectory is an immutable struct, so storing it in `Zref` and passing it
# to the abstractly typed constraints boxes it once per store and per
# constraint. A solver alternates between a few trajectory objects (accepted
# and trial), so keep one heap copy of each in `cache` and hand that copy out;
# its fields are the trajectory's own arrays. Returns the copy's index.
const _TRAJECTORY_CACHE_LENGTH = 4

function _cached_trajectory_index!(cache::Vector{SampledTrajectory}, Z::S) where {S<:SampledTrajectory}
    for i in eachindex(cache)
        entry = cache[i]
        entry isa S && entry === Z && return i
    end
    if length(cache) < _TRAJECTORY_CACHE_LENGTH
        push!(cache, Z)
    else
        cache[end] = Z
    end
    return lastindex(cache)
end

# `Zref` is declared `Ref{SampledTrajectory}`, an abstract type, and a store
# through it re-boxes the trajectory; store through the concrete `RefValue`.
_store_trajectory!(ref::Base.RefValue, cache::Vector{SampledTrajectory}, i::Int) =
    (ref[] = cache[i]; nothing)
_store_trajectory!(ref, cache, i) = (ref[] = cache[i]; nothing)

function settraj!(conset::AbstractALConstraintSet, Z::SampledTrajectory)
    cache = conset.Zcache
    i = _cached_trajectory_index!(cache, Z)
    _store_trajectory!(conset.Zref, cache, i)
    for alcon in conset.constraints
        settraj!(alcon, cache[i])
    end
end

# The maximum violation over all constraints, accumulated in the preallocated
# `c_max` so that the evaluation does not allocate.
function max_violation(conset::AbstractALConstraintSet)
    isempty(conset) && return 0.0
    conset.c_max .= 0
    for i = 1:length(conset)
        normviolation!(conset.constraints[i], Inf, conset.c_max)
    end
    return norm(conset.c_max, Inf)
end

function max_penalty(conset::AbstractALConstraintSet)
    isempty(conset) && return 0.0
    for i = 1:length(conset)
        _store_max_penalty!(conset.mu_max, i, conset.constraints[i])
    end
    return maximum(conset.mu_max)
end

# `mu_max[i] = max_penalty(alcon)` behind the run-time dispatch on the abstractly
# typed constraint, so the penalty is stored rather than returned (a returned
# scalar of such a call is boxed).
function _store_max_penalty!(mu_max::AbstractVector, i::Int, alcon)
    mu_max[i] = max_penalty(alcon)
    return nothing
end

function reset!(conset::AbstractALConstraintSet)
    for con in conset.constraints
        reset_duals!(con)
        reset_penalties!(con)
    end
end

function update_augmented_lagrangian!(target::Union{ALConstraint,AbstractALConstraintSet};
        update_dual::Bool=true,
        update_penalty::Bool=true)
    update_dual && dualupdate!(target)
    update_penalty && penaltyupdate!(target)
    return target
end

abstract type AbstractALObjective{T} <: AbstractObjective end

function cost(alobj::AbstractALObjective, Z::SampledTrajectory)
    objective = cost(alobj.obj, Z)
    evaluate_constraints!(alobj.conset, Z)
    fill!(alobj.alcost, zero(eltype(alobj.alcost)))
    alcost(alobj.conset)
    return objective + sum(alobj.alcost)
end

function cost_expansion!(alobj::AbstractALObjective, E::CostExpansion, Z)
    cost_expansion!(alobj.obj, E, Z)
    constraint_jacobians!(alobj.conset, Z)
    constraint_jacobian_derivatives!(alobj.conset, Z)
    algrad!(alobj.conset)
    alhess!(alobj.conset)
    E === alobj.conset.Eref[] || throw(ArgumentError(
        "The AL constraint expansion must alias the solver cost expansion."
    ))
    add_alcost_expansion!(alobj.conset, E)
    return nothing
end
