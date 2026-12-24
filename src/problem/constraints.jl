############################################################################################
#                              GOAL CONSTRAINTS 										   #
############################################################################################

"""
	GoalConstraint{P,T}

Constraint of the form ``x_g = a``, where ``x_g`` can be only part of the state
vector.

# Constructors:
```julia
GoalConstraint(xf::AbstractVector)
GoalConstraint(xf::AbstractVector, inds)
```
where `xf` is an n-dimensional goal state. If `inds` is provided,
only `xf[inds]` will be used.
"""
struct GoalConstraint{P,T} <: TerminalConstraint
	n::Int
	xf::MVector{P,T}
	inds::SVector{P,Int}
	function GoalConstraint(xf::AbstractVector{T}, inds::SVector{p,Int}) where {p,T}
		new{p,T}(length(xf), xf[inds], inds)
	end
	function GoalConstraint(n::Int, xf::MVector{P,T}, inds::SVector{P,Int}) where {P,T}
		new{P,T}(n, xf, inds)
	end
end

function GoalConstraint(xf::AbstractVector, inds=1:length(xf))
	p = length(inds)
	inds = SVector{p}(inds)
	GoalConstraint(xf, inds)
end

@inline sense(::GoalConstraint) = Equality()
@inline output_dim(con::GoalConstraint{P}) where P = P
@inline state_dim(con::GoalConstraint) = con.n
@inline is_bound(::GoalConstraint) = true

evaluate(con::GoalConstraint, x::DataVector) = x[con.inds] - con.xf
function jacobian!(con::GoalConstraint, jac_c, y, x::DataVector)
	T = eltype(jac_c)
	for (i,j) in enumerate(con.inds)
		jac_c[i,j] = one(T)
	end
	return true
end

function jacobian_derivative!(con::GoalConstraint, H, lambda, c, z::AbstractKnotPoint)
	H .= 0
	return nothing
end

############################################################################################
#  								INDEXED CONSTRAINT 	 									   #
############################################################################################
"""
	IndexedConstraint{C,N,M}

Compute a constraint on an arbitrary portion of either the state or control,
or both. Useful for dynamics augmentation: a constraint defined for an individual model
is wrapped in an `IndexedConstraint` to apply it to the appropriate portion of the
concatenated state. Assumes the indexed state or control portion is contiguous.

# Type params:
* C - type of the wrapped constraint
* N,M - state and control dimensions of the wrapped constraint (lengths of the indexed
  state and control portions)

# Constructors:
```julia
IndexedConstraint(n, m, con)
IndexedConstraint(n, m, con, ix::UnitRange, iu::UnitRange)
```
where the arguments `n` and `m` are the state and control dimensions of the new dynamics.
`ix` and `iu` are the indices into the state and control vectors. If left out, they are
assumed to start at the beginning of the vector.
"""
struct IndexedConstraint{C,N,M} <: StageConstraint
	n::Int  # new dimension
	m::Int  # new dimension
	n0::Int # old dimension
	m0::Int # old dimension
	con::C
	ix::SVector{N,Int}  # index of old x in new z
	iu::SVector{M,Int}  # index of old u in new z
	jac_c::Matrix{Float64}
	A::SubArray{Float64,2,Matrix{Float64},Tuple{UnitRange{Int},UnitRange{Int}},false}
	B::SubArray{Float64,2,Matrix{Float64},Tuple{UnitRange{Int},UnitRange{Int}},false}
	jacobian_derivative_c::Array{Float64,3}  # Hessian of the wrapped constraint (Float64 calls)
end

@inline state_dim(con::IndexedConstraint) = con.n
@inline control_dim(con::IndexedConstraint) = con.m
@inline output_dim(con::IndexedConstraint) = output_dim(con.con)
@inline sense(con::IndexedConstraint) = sense(con.con)

function IndexedConstraint(n, m, con::AbstractConstraint,
        ix::UnitRange{Int}, iu::UnitRange{Int})
    p = output_dim(con)
    n0, m0 = length(ix), length(iu)
    input_type = functioninputs(con)
    workspace = zeros(p, input_dim(con))
    if input_type isa StateOnly
        A, B = view(workspace, 1:p, 1:n0), view(workspace, 1:p, 1:0)
    elseif input_type isa ControlOnly
        A, B = view(workspace, 1:p, 1:0), view(workspace, 1:p, 1:m0)
    else
        A, B = view(workspace, 1:p, 1:n0), view(workspace, 1:p, n0+1:n0+m0)
    end
    nm = input_dim(con)
    return IndexedConstraint{typeof(con),n0,m0}(n, m, n0, m0, con,
        SVector{n0,Int}(ix), SVector{m0,Int}(iu .+ n), workspace, A, B, zeros(p, nm, nm))
end

function IndexedConstraint(n, m, con::AbstractConstraint)
    input_type = functioninputs(con)
    n0 = input_type isa ControlOnly ? n : state_dim(con)
    m0 = input_type isa StateOnly ? m : control_dim(con)
    return IndexedConstraint(n, m, con, 1:n0, 1:m0)
end

function _indexed_constraint_knotpoint(con::IndexedConstraint, z)
    data = getdata(z)
    return StaticKnotPoint(data[con.ix], data[con.iu], time(z), timestep(z))
end
# `getdata` concatenates the components of a component knot point; read the
# indexed entries from them instead (the same values and knot type).
function _indexed_constraint_knotpoint(con::IndexedConstraint, z::ComponentKnotPoint)
    x, u = state(z), control(z)
    n = length(x)
    entry(l) = l <= n ? x[l] : u[l - n]
    return StaticKnotPoint(map(entry, con.ix), map(entry, con.iu), time(z), timestep(z))
end

evaluate(con::IndexedConstraint, z::AbstractKnotPoint) =
    evaluate(con.con, _indexed_constraint_knotpoint(con, z))

# State-only and control-only constraints write straight into the indexed
# columns of `J`. Joint constraints use the preallocated `jac_c` workspace whose
# `A`/`B` views hold the state and control blocks.
function jacobian!(con::IndexedConstraint, J, value, z::AbstractKnotPoint)
    knot = _indexed_constraint_knotpoint(con, z)
    input_type = functioninputs(con.con)
    sig, diff = default_signature(con.con), default_diffmethod(con.con)
    fill!(J, zero(eltype(J)))
    if input_type isa StateOnly
        jacobian!(sig, diff, con.con, view(J, :, con.ix), value, knot)
    elseif input_type isa ControlOnly
        jacobian!(sig, diff, con.con, view(J, :, con.iu), value, knot)
    elseif eltype(J) === Float64
        fill!(con.jac_c, 0.0)
        jacobian!(sig, diff, con.con, con.jac_c, value, knot)
        view(J, :, con.ix) .= con.A
        view(J, :, con.iu) .= con.B
    else
        local_J = zeros(eltype(J), size(con.jac_c))
        jacobian!(sig, diff, con.con, local_J, value, knot)
        n0 = length(con.ix)
        view(J, :, con.ix) .= view(local_J, :, 1:n0)
        view(J, :, con.iu) .= view(local_J, :, n0+1:size(local_J, 2))
    end
    return nothing
end

function jacobian_derivative!(con::IndexedConstraint{C}, H, lambda, c, z::AbstractKnotPoint) where C
	z0 = _indexed_constraint_knotpoint(con, z)

	p = output_dim(con)
	nm0 = input_dim(con.con)
	H0 = eltype(H) === Float64 ? fill!(con.jacobian_derivative_c, 0.0) : zeros(eltype(H), p, nm0, nm0)

	sig = default_signature(con.con)
	diff = default_diffmethod(con.con)
	jacobian_derivative!(sig, diff, con.con, H0, lambda, c, z0)

	H .= 0.0
	input_type = functioninputs(con.con)
	if input_type isa StateOnly
		imap = con.ix
	elseif input_type isa ControlOnly
		imap = con.iu
	else
		imap = vcat(con.ix, con.iu)
	end

	for j in 1:length(imap)
		for i in 1:length(imap)
			idx_j = imap[j]
			idx_i = imap[i]
			@inbounds for k in 1:p
				H[k, idx_i, idx_j] = H0[k, i, j]
			end
		end
	end
	return nothing
end

@inline is_bound(idx::IndexedConstraint) = is_bound(idx.con)

