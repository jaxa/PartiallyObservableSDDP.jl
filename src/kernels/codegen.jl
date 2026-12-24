# Code generation helpers for tensor contraction / outer product kernels.

const _CINDEX = (:a, :b, :c, :d, :e, :f, :g, :h)
const _COLON = Symbol(":")

_index_map(syms) = Dict{Symbol,Int}((s => i) for (i, s) in enumerate(syms))

function _perm_to_vec(p)
    if p isa Symbol
        s = String(p)
        return [parse(Int, c) for c in s]
    elseif p isa Integer
        s = string(p)
        return [parse(Int, c) for c in s]
    elseif p isa AbstractVector{<:Integer}
        return collect(p)
    elseif p isa Tuple
        return collect(p)
    else
        error("Unsupported permutation type: $(typeof(p))")
    end
end

function _slot_symbols(rankC::Int, perm)
    csyms = collect(_CINDEX[1:rankC])
    permv = _perm_to_vec(perm)
    length(permv) == rankC || error("Permutation length $(length(permv)) != rankC $rankC")
    slot_syms = Vector{Symbol}(undef, rankC)
    for (slot, axis) in enumerate(permv)
        slot_syms[slot] = csyms[axis]
    end
    return csyms, slot_syms
end

function _order_by_cost(indices, posC, posA, posB; wC=10, wA=1, wB=1)
    items = Vector{Tuple{Symbol,Int,Int,Int,Int}}(undef, length(indices))
    for (n, idx) in enumerate(indices)
        cost = 0
        pc = posC === nothing ? 10_000 : get(posC, idx, 10_000)
        pa = posA === nothing ? 10_000 : get(posA, idx, 10_000)
        pb = posB === nothing ? 10_000 : get(posB, idx, 10_000)
        if posC !== nothing && haskey(posC, idx)
            cost += wC * posC[idx]
        end
        if posA !== nothing && haskey(posA, idx)
            cost += wA * posA[idx]
        end
        if posB !== nothing && haskey(posB, idx)
            cost += wB * posB[idx]
        end
        items[n] = (idx, cost, pc, pa, pb)
    end
    sort!(items, by = x -> (x[2], x[3], x[4], x[5]))
    return [it[1] for it in reverse(items)]
end

_ref(arr_sym::Symbol, inds::Vector{Symbol}) = Expr(:ref, arr_sym, inds...)

function _view_expr(arr_sym::Symbol, free_syms::Vector{Symbol}, n_contract::Int)
    args = Any[]
    for _ in 1:n_contract
        push!(args, _COLON)
    end
    append!(args, free_syms)
    return Expr(:macrocall, Symbol("@view"), LineNumberNode(0), Expr(:ref, arr_sym, args...))
end

function _macrocall(name::Symbol, expr)
    return Expr(:macrocall, name, LineNumberNode(0), expr)
end

function _nest_for(order_syms, axes_of, body)
    ex = body
    for idx in reverse(order_syms)
        ex = Expr(:for, Expr(:(=), idx, axes_of(idx)), ex)
    end
    return ex
end

function _for_block(order_syms, axes_of, body)
    isempty(order_syms) && return body
    iters = Any[]
    for idx in order_syms
        push!(iters, Expr(:(=), idx, axes_of(idx)))
    end
    bod = body isa Expr && body.head == :block ? body : Expr(:block, body)
    return Expr(:for, Expr(:block, iters...), bod)
end

function _build_single_indices(rA::Int, rB::Int, pA::Int, pB::Int, perm)
    rankC = rA + rB - 2
    csyms, slot_syms = _slot_symbols(rankC, perm)
    a_free = rA - 1
    b_free = rB - 1
    a_slots = slot_syms[1:a_free]
    b_slots = slot_syms[(a_free + 1):end]

    A_inds = Vector{Symbol}(undef, rA)
    B_inds = Vector{Symbol}(undef, rB)

    ai = 1
    for pos in 1:rA
        if pos == pA
            A_inds[pos] = :i
        else
            A_inds[pos] = a_slots[ai]
            ai += 1
        end
    end

    bi = 1
    for pos in 1:rB
        if pos == pB
            B_inds[pos] = :i
        else
            B_inds[pos] = b_slots[bi]
            bi += 1
        end
    end

    return csyms, A_inds, B_inds
end

function _build_outer_indices(rA::Int, rB::Int, perm)
    rankC = rA + rB
    csyms, slot_syms = _slot_symbols(rankC, perm)
    a_slots = slot_syms[1:rA]
    b_slots = slot_syms[(rA + 1):end]
    return csyms, a_slots, b_slots
end

function _build_double_indices(rA::Int, rB::Int, perm)
    rankC = rA + rB - 4
    csyms, slot_syms = _slot_symbols(rankC, perm)
    a_free = rA - 2
    a_slots = slot_syms[1:a_free]
    b_slots = slot_syms[(a_free + 1):end]
    A_inds = Symbol[:i, :j]
    append!(A_inds, a_slots)
    B_inds = Symbol[:j, :i]
    append!(B_inds, b_slots)
    return csyms, A_inds, B_inds, a_slots, b_slots
end

function _gen_contract1_expr(rA::Int, rB::Int, pA::Int, pB::Int, perm, add::Bool)
    csyms, A_inds, B_inds = _build_single_indices(rA, rB, pA, pB, perm)
    posC = _index_map(csyms)
    posA = _index_map(A_inds)
    posB = _index_map(B_inds)

    free_order = _order_by_cost(csyms, posC, posA, posB; wC=10, wA=1, wB=1)

    a_ref = _ref(:A, A_inds)
    b_ref = _ref(:B, B_inds)
    inner_update = :(s = muladd(alpha * $a_ref, beta * $b_ref, s))
    inner_loop = Expr(:for, Expr(:(=), :i, Expr(:call, :axes, :A, pA)), inner_update)

    c_ref = _ref(:C, csyms)
    assign = add ? :( $c_ref += s ) : :( $c_ref = s )
    body = Expr(:block, :(s = zero(eltype(C))), inner_loop, assign)
    outer_loop = _for_block(free_order, idx -> Expr(:call, :axes, :C, posC[idx]), body)
    outer_loop = _macrocall(Symbol("@fastloop"), outer_loop)
    outer_loop = _macrocall(Symbol("@inbounds"), outer_loop)

    func_body = Expr(:block, outer_loop, :(return C))

    fname = Symbol(add ? "contract_add_" : "contract_set_", rA, rB, "_", pA, pB, "!")
    perm_val = perm isa Symbol ? parse(Int, String(perm)) : perm
    valarg = Expr(:(::), Expr(:curly, :Val, perm_val))
    params = Expr(:parameters, Expr(:kw, :alpha, 1.0), Expr(:kw, :beta, 1.0))
    sig = Expr(:call, fname, params, valarg, :C, :A, :B)
    func = Expr(:function, sig, func_body)
    return _macrocall(KERNEL_INLINE ? Symbol("@inline") : Symbol("@noinline"), func)
end

function _gen_outer_expr(rA::Int, rB::Int, perm, add::Bool)
    csyms, A_inds, B_inds = _build_outer_indices(rA, rB, perm)
    posC = _index_map(csyms)
    posA = _index_map(A_inds)
    posB = _index_map(B_inds)

    outer_order = _order_by_cost(B_inds, posC, nothing, posB; wC=1, wB=10)
    inner_order = _order_by_cost(A_inds, posC, posA, nothing; wC=10, wA=1)

    tmp_sym = gensym(:t)
    a_ref = _ref(:A, A_inds)
    b_ref = _ref(:B, B_inds)
    c_ref = _ref(:C, csyms)

    inner_assign = add ? :( $c_ref = muladd($tmp_sym, $a_ref, $c_ref) ) :
        :( $c_ref = $tmp_sym * $a_ref )
    inner_loop = _for_block(inner_order, idx -> Expr(:call, :axes, :C, posC[idx]), inner_assign)
    inner_loop = _macrocall(Symbol("@fastloop"), inner_loop)

    outer_body = Expr(:block, :($tmp_sym = $b_ref), inner_loop)
    outer_loop = _nest_for(outer_order, idx -> Expr(:call, :axes, :C, posC[idx]), outer_body)
    outer_loop = _macrocall(Symbol("@inbounds"), outer_loop)

    func_body = Expr(:block, outer_loop, :(return C))

    fname = Symbol(add ? "outer_add_" : "outer_set_", rA, rB, "!")
    perm_val = perm isa Symbol ? parse(Int, String(perm)) : perm
    valarg = Expr(:(::), Expr(:curly, :Val, perm_val))
    sig = Expr(:call, fname, valarg, :C, :A, :B)
    func = Expr(:function, sig, func_body)
    return _macrocall(KERNEL_INLINE ? Symbol("@inline") : Symbol("@noinline"), func)
end

function _gen_contract2_expr(rA::Int, rB::Int, perm, add::Bool)
    csyms, A_inds, B_inds, a_slots, b_slots = _build_double_indices(rA, rB, perm)
    posC = _index_map(csyms)
    posA = _index_map(A_inds)
    posB = _index_map(B_inds)

    a_order = _order_by_cost(a_slots, posC, posA, nothing; wC=10, wA=1)
    b_order = _order_by_cost(b_slots, posC, nothing, posB; wC=10, wB=1)

    A_view = _view_expr(:A, a_slots, 2)
    B_view = _view_expr(:B, b_slots, 2)

    c_ref = _ref(:C, csyms)
    assign = add ? :( $c_ref += s ) : :( $c_ref = s )

    axes_map = idx -> idx === :i ? Expr(:call, :axes, :Aij, 1) : Expr(:call, :axes, :Aij, 2)
    inner_update = :(s = muladd(alpha * Aij[i,j], beta * Bij[j,i], s))
    inner_loop = _for_block([:j, :i], axes_map, inner_update)
    inner_loop = _macrocall(Symbol("@fastloop"), inner_loop)

    b_body = Expr(:block, :(Bij = $B_view), :(s = zero(eltype(C))), inner_loop, assign)
    if isempty(b_order)
        b_loop = b_body
    else
        b_loop = _nest_for(b_order, idx -> Expr(:call, :axes, :C, posC[idx]), b_body)
    end

    a_body = Expr(:block, :(Aij = $A_view), b_loop)
    if isempty(a_order)
        outer_loop = a_body
    else
        outer_loop = _nest_for(a_order, idx -> Expr(:call, :axes, :C, posC[idx]), a_body)
    end
    outer_loop = _macrocall(Symbol("@inbounds"), outer_loop)

    func_body = Expr(:block, outer_loop, :(return C))

    fname = Symbol(add ? "contract_add_" : "contract_set_", rA, rB, "!")
    perm_val = perm isa Symbol ? parse(Int, String(perm)) : perm
    valarg = Expr(:(::), Expr(:curly, :Val, perm_val))
    params = Expr(:parameters, Expr(:kw, Expr(:(::), :alpha, :Real), 1.0), Expr(:kw, Expr(:(::), :beta, :Real), 1.0))
    sig = Expr(:call, fname, params, valarg, :C, :A, :B)
    func = Expr(:function, sig, func_body)
    return _macrocall(KERNEL_INLINE ? Symbol("@inline") : Symbol("@noinline"), func)
end

macro gen_contracts(specs)
    data = Core.eval(__module__, specs)
    exprs = Expr[]
    for spec in data
        rA, rB, pA, pB, perms = spec
        for perm in perms
            push!(exprs, _gen_contract1_expr(rA, rB, pA, pB, perm, false))
            push!(exprs, _gen_contract1_expr(rA, rB, pA, pB, perm, true))
        end
    end
    return esc(Expr(:block, exprs...))
end

macro gen_contracts2(specs)
    data = Core.eval(__module__, specs)
    exprs = Expr[]
    for spec in data
        rA, rB, perms = spec
        for perm in perms
            push!(exprs, _gen_contract2_expr(rA, rB, perm, false))
            push!(exprs, _gen_contract2_expr(rA, rB, perm, true))
        end
    end
    return esc(Expr(:block, exprs...))
end

macro gen_outerproducts(specs)
    data = Core.eval(__module__, specs)
    exprs = Expr[]
    for spec in data
        rA, rB, perms = spec
        for perm in perms
            push!(exprs, _gen_outer_expr(rA, rB, perm, false))
            push!(exprs, _gen_outer_expr(rA, rB, perm, true))
        end
    end
    return esc(Expr(:block, exprs...))
end
