macro shapecheck(ex)
    ex.head == :(=) || error("@shapecheck: use `LHS = RHS`")
    lhs, rhs = ex.args

    # --- helpers ---
    parse_refcall = function (node)
        if node isa Expr
            if node.head == :ref           # X[i,j,...]
                return (node.args[1]::Symbol, Symbol[node.args[2:end]...])
            elseif node.head == :call      # X(i,j,...) is also accepted
                return (node.args[1]::Symbol, Symbol[node.args[2:end]...])
            end
        end
        error("@shapecheck: expected like X[i,j,...] or X(i,j,...)")
    end

    function factors(x)
        x isa Expr && x.head == :call && x.args[1] == :* || return Any[x]
        v = Any[]
        for a in x.args[2:end]
            append!(v, factors(a))
        end
        v
    end

    # --- parse LHS/RHS ---
    (Csym, Cinds) = parse_refcall(lhs)
    pos_in_C = Dict{Symbol,Int}((s=>k) for (k,s) in enumerate(Cinds))

    rf = factors(rhs)
    isempty(rf) && error("@shapecheck: RHS is empty")

    arrays   = Symbol[]
    indices  = Vector{Vector{Symbol}}()
    for f in rf
        (asym, ainds) = parse_refcall(f)
        push!(arrays, asym)
        push!(indices, ainds)
    end

    # --- generate checks (do not use esc here) ---
    checks = Expr(:block)
    eqfun = gensym(:axeq)

    # 1) Match LHS indices with corresponding axes of each RHS array
    for (arr, arr_inds) in zip(arrays, indices)
        for (dimX, s) in enumerate(arr_inds)
            if haskey(pos_in_C, s)
                push!(checks.args, :(
                    begin
                        local axC = axes($(Csym), $(pos_in_C[s]))
                        local axX = axes($(arr),  $(dimX))
                        $(eqfun)(axC, axX) || throw(ArgumentError(
                            string("@shapecheck: axes mismatch for index ",
                                   $(string(s)), " → axes(", $(string(arr)), ",", $(dimX),
                                   ")=", axX, " ≠ axes(", $(string(Csym)), ",", $(pos_in_C[s]), ")=", axC)))
                    end
                ))
            end
        end
    end

    # 2) Contracted indices (appearing only on RHS) must match within RHS
    first_seen = Dict{Symbol,Tuple{Symbol,Int}}()
    for (arr, arr_inds) in zip(arrays, indices)
        for (dimX, s) in enumerate(arr_inds)
            haskey(pos_in_C, s) && continue
            if !haskey(first_seen, s)
                first_seen[s] = (arr, dimX)
            else
                (ref_arr, ref_dim) = first_seen[s]
                push!(checks.args, :(
                    begin
                        local axRef = axes($(ref_arr), $(ref_dim))
                        local axX   = axes($(arr),     $(dimX))
                        $(eqfun)(axRef, axX) || throw(ArgumentError(
                            string("@shapecheck: contracted index ",
                                   $(string(s)), " mismatch: axes(", $(string(arr)), ",", $(dimX),
                                   ")=", axX, " ≠ axes(", $(string(ref_arr)), ",", $(ref_dim), ")=", axRef)))
                    end
                ))
            end
        end
    end

    # Only escape the final returned expression
    return esc(quote
        @boundscheck begin
            local $(eqfun) = (ax1, ax2)->(ax1 === ax2 || ax1 == ax2)
            $(checks)
        end
        nothing
    end)
end

