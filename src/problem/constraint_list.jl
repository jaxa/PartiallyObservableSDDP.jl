############################################################################################
#                                 CONSTRAINT LIST                                           #
############################################################################################
abstract type AbstractConstraintSet end

# Sense of a constraint: equality or inequality
@enum SenseTag::UInt8 EQ INEQ

# SenseTag of `sense(con)`: `EQ` for `Equality`, `INEQ` for any other cone
_sensetag(con) = begin
    s = sense(con)
    if s isa Equality
        EQ
    elseif s isa Conic
        INEQ
    else
        throw(ArgumentError("Unsupported constraint sense: $(typeof(s))"))
    end
end

"""
    ConstraintList

Stores the set of constraints included in a trajectory optimization problem. Includes a list
of both the constraint types [`AbstractConstraint`](@ref) as well as the knot points at which
the constraint is applied. Each constraint is assumed to apply to a contiguous set of knot points.

A `ConstraintList` supports iteration and indexing over the `AbstractConstraint`s, and
iteration of both the constraints and the indices of the knot points at which they apply
via `zip(cons::ConstraintList)`.

Constraints are added via the [`add_constraint!`](@ref) method, which verifies that the constraint
dimension is consistent with the state and control dimensions at the knot points at which
they are applied.

The total dimension of the constraints at each knot point is stored in the field `p`, and
that of the equality and inequality constraints in `p_eq` and `p_ineq`.

# Constructor

    ConstraintList(nx, nu)

Where `nx` and `nu` are `N`-dimensional vectors that specify the state and control dimension
at each knot point.
"""
struct ConstraintList <: AbstractConstraintSet
    nx::Vector{Int}
    nu::Vector{Int}
    constraints::Vector{AbstractConstraint}
    inds::Vector{AbstractRange{Int}}
    sigs::Vector{FunctionSignature}
    diffs::Vector{DiffMethod}
    options::Vector{Any}         # solver options of each constraint (`nothing` for the solver default)
    p::Vector{Int}

    senses::Vector{SenseTag}     # sense of each constraint (EQ / INEQ)
    p_eq::Vector{Int}            # per-knot total dimension of Equality constraints
    p_ineq::Vector{Int}          # per-knot total dimension of Inequality constraints
    offsets::Vector{Vector{Int}} # for each constraint i, start offset (1-based) within its sense stack at each applied knot
    function ConstraintList(nx::AbstractVector{<:Integer}, nu::AbstractVector{<:Integer})
        N = length(nx)
        constraints = AbstractConstraint[]
        inds = AbstractRange{Int}[]
        p = zeros(Int,N)
        sigs = FunctionSignature[]
        diffs = DiffMethod[]
        options = Any[]

        senses = SenseTag[]
        p_eq = zeros(Int, N)
        p_ineq = zeros(Int, N)
        offsets = Vector{Int}[]
        new(nx, nu, constraints, inds, sigs, diffs, options, p, senses, p_eq, p_ineq, offsets)
    end
end

"""
    add_constraint!(cons::ConstraintList, con::AbstractConstraint, inds::AbstractRange, [idx];
                    sig, diffmethod, options)

Add constraint `con` to `ConstraintList` `cons` for knot points given by `inds`.

Use `idx` to determine the location of the constraint in the constraint list.
`idx=-1` (default) adds the constraint at the end of the list.

The `FunctionSignature` and `DiffMethod` used to evaluate the constraint can be specified by
the `sig` and `diffmethod` keyword arguments, respectively. `options` attaches solver options
to the constraint (see [`set_constraint_options!`](@ref)).
"""
function add_constraint!(cons::ConstraintList, con::AbstractConstraint, inds::AbstractRange{Int},
                            idx=-1; sig::FunctionSignature=default_signature(con),
                            diffmethod::DiffMethod=default_diffmethod(con),
                            options=nothing
)
    for (i,k) in enumerate(inds)
        if !check_dims(con, cons.nx[k], cons.nu[k])
            throw(DimensionMismatch("New constraint not consistent with n=$(cons.nx[k]) and m=$(cons.nu[k]) at time step $k."))
        end
    end
    @assert inds[end] <= length(cons.p) "Invalid inds, inds[end] must be less than number of knotpoints, $(length(cons.p))"

    st = _sensetag(con)  # classify sense here

    if isempty(cons) || idx == -1
        push!(cons.constraints, con)
        push!(cons.inds, inds)
        push!(cons.diffs, diffmethod)
        push!(cons.sigs, sig)
        push!(cons.options, options)
        push!(cons.senses, st)
        push!(cons.offsets, Int[])          # actual offsets are populated in num_constraints!
    elseif 0 < idx <= length(cons)
        insert!(cons.constraints, idx, con)
        insert!(cons.inds, idx, inds)
        insert!(cons.diffs, idx, diffmethod)
        insert!(cons.sigs, idx, sig)
        insert!(cons.options, idx, options)
        insert!(cons.senses, idx, st)
        insert!(cons.offsets, idx, Int[])
    else
        throw(ArgumentError("cannot insert constraint at index=$idx. Length = $(length(cons))"))
    end

    num_constraints!(cons)  # recompute p / p_eq / p_ineq and offsets consistently
    @assert length(cons.constraints) == length(cons.inds) == length(cons.senses) == length(cons.offsets)
end

"""
    set_constraint_options!(constraints, options)

Attach solver options (a `ConstraintOptions` or a NamedTuple of its fields) to the
constraints of a `ConstraintList` or a `Problem`: `options` is one value for every
constraint, or a vector with one entry per constraint in list order. Returns its
first argument.
"""
function set_constraint_options!(cons::ConstraintList, options::AbstractVector)
    length(options) == length(cons) || throw(DimensionMismatch(
        "give one option per constraint ($(length(cons))); got $(length(options))"))
    for i in eachindex(cons.options)
        cons.options[i] = deepcopy(options[i])
    end
    return cons
end
function set_constraint_options!(cons::ConstraintList, options)
    for i in eachindex(cons.options)
        cons.options[i] = deepcopy(options)
    end
    return cons
end

# A constraint built without dimensions takes the list's dimensions at its first
# knot. These are the nominal dimensions only for a deterministic problem; give
# `n` and `m` to the constructor for a belief problem.
add_constraint!(cons::ConstraintList, con::DeferredDimensions, inds::AbstractRange{Int}, idx=-1; kwargs...) =
    add_constraint!(cons, bind_dimensions(con, cons.nx[first(inds)], cons.nu[first(inds)]), inds, idx; kwargs...)

# Iteration
Base.iterate(cons::ConstraintList) = length(cons) == 0 ? nothing : (cons[1], 1)
Base.iterate(cons::ConstraintList, i::Int) = i < length(cons) ? (cons[i+1], i+1) : nothing
@inline Base.length(cons::ConstraintList) = length(cons.constraints)
Base.firstindex(::ConstraintList) = 1

Base.zip(cons::ConstraintList) = zip(cons.inds, cons.constraints)

@inline Base.getindex(cons::ConstraintList, i::Int) = cons.constraints[i]

"""
    diffmethod(::ConstraintList, i)

Get the `DiffMethod` used to evaluate the Jacobian for `i`th constraint in the constraint
list.
"""
diffmethod(cons::ConstraintList, i::Integer) = cons.diffs[i]

for method in (:deepcopy, :copy)
    @eval function Base.$method(cons::ConstraintList)
        cons2 = ConstraintList(cons.nx, cons.nu)
        for i in eachindex(cons.constraints)
            con_ = $(method == :deepcopy ? :(copy(cons.constraints[i])) : :(cons.constraints[i]))
            add_constraint!(cons2, con_, copy(cons.inds[i]); options=cons.options[i])
        end
        return cons2
    end
end

function num_constraints!(cons::ConstraintList)
    fill!(cons.p, 0)
    fill!(cons.p_eq, 0)
    fill!(cons.p_ineq, 0)

    # Ensure offsets[i] matches the length of inds[i]; refresh sense in case the object changed
    for i in eachindex(cons.constraints)
        inds_len = length(cons.inds[i])
        cons.offsets[i] = Vector{Int}(undef, inds_len)
        cons.senses[i] = _sensetag(cons.constraints[i])
    end

    # Scan constraints in list order; record "pre-insertion cumulative" as the starting offset
    for i in eachindex(cons.constraints)
        con = cons.constraints[i]
        p_i = output_dim(con)
        st = cons.senses[i]
        j = 1
        for k in cons.inds[i]
            if st == EQ
                cons.offsets[i][j] = cons.p_eq[k] + 1      # 1-based
                cons.p_eq[k] += p_i
            else
                cons.offsets[i][j] = cons.p_ineq[k] + 1
                cons.p_ineq[k] += p_i
            end
            cons.p[k] += p_i                                # always increment the total, regardless of sense
            j += 1
        end
    end
end

