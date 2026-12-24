const DEFAULT_CHUNK_SIZE = 12

# Vector-output StaticReturn/ForwardAD kernels use static differentiation and
# do not need the in-place AD or finite-difference buffers. Keep thread slots
# cheap until a particular buffer is actually requested. A plain container
# (rather than an AbstractArray) also lets deepcopy/summarysize inspect its
# storage without materializing every slot by iteration.
struct _LazyThreadCache{C}
    data::Vector{C}
    n::Int
    m::Int
    kind::Symbol
end
_LazyThreadCache{C}(n::Int, m::Int, kind::Symbol, slots::Int) where C =
    _LazyThreadCache{C}(Vector{C}(undef, slots), n, m, kind)
Base.length(cache::_LazyThreadCache) = length(cache.data)
Base.size(cache::_LazyThreadCache) = size(cache.data)
Base.eltype(::Type{_LazyThreadCache{C}}) where C = C
Base.eachindex(cache::_LazyThreadCache) = eachindex(cache.data)
Base.isassigned(cache::_LazyThreadCache, i::Int) = isassigned(cache.data, i)
Base.iterate(cache::_LazyThreadCache, i::Int=1) =
    i > length(cache) ? nothing : (cache[i], i + 1)
Base.setindex!(cache::_LazyThreadCache, value, i::Int) = setindex!(cache.data, value, i)

const _DERIVATIVE_CACHE_INIT_LOCK = ReentrantLock()
@inline function Base.getindex(cache::_LazyThreadCache, i::Int)
    @boundscheck checkbounds(cache.data, i)
    isassigned(cache.data, i) || _initialize_thread_cache!(cache, i)
    return @inbounds cache.data[i]
end

function _initialize_thread_cache!(cache::_LazyThreadCache{C}, i::Int) where C
    # Only first use is serialized. Each evaluation still owns its original
    # per-model/per-thread cache; warmed reads neither lock nor allocate.
    lock(_DERIVATIVE_CACHE_INIT_LOCK)
    try
        if !isassigned(cache.data, i)
            cache.data[i] = _make_thread_cache(cache.kind, C, cache.n, cache.m)
        end
    finally
        unlock(_DERIVATIVE_CACHE_INIT_LOCK)
    end
    return nothing
end

function _make_thread_cache(kind, ::Type{ForwardDiff.JacobianConfig{Tag,T,CH,V}}, n, m) where {Tag,T,CH,V}
    rows = kind === :cfg2_outer ? m * n : m
    return ForwardDiff.JacobianConfig(nothing, zeros(T, rows), zeros(T, n), ForwardDiff.Chunk{CH}())
end
function _make_thread_cache(kind, ::Type{C}, n, m) where {T,C<:FiniteDiff.JacobianCache{Vector{T}}}
    rows = kind === :cache2 ? m * n : m
    return FiniteDiff.JacobianCache(zeros(T, n), zeros(T, rows), zeros(T, rows), Val(:central))
end
_make_thread_cache(kind, ::Type{Vector{T}}, n, m) where T =
    zeros(T, kind === :buf_forward_inner ? m : m * n)
_make_thread_cache(kind, ::Type{Matrix{T}}, n, m) where T =
    kind === :mbuf_inner || kind === :mbuf_outer ? Matrix{T}(undef, 0, 0) :
    zeros(T, kind === :buf_finite2 ? m * n : m, n)

function Base.deepcopy_internal(cache::_LazyThreadCache{C}, dict::IdDict) where C
    haskey(dict, cache) && return dict[cache]
    copied = _LazyThreadCache{C}(cache.n, cache.m, cache.kind, length(cache))
    dict[cache] = copied
    for i in eachindex(cache)
        isassigned(cache, i) || continue
        copied.data[i] = Base.deepcopy_internal(cache.data[i], dict)
    end
    return copied
end
Base.copy(cache::_LazyThreadCache) = deepcopy(cache)

function _forward_thread_caches(::Type{T}, ::Val{CH}, n, m, slots) where {T,CH}
    D = ForwardDiff.Dual{Nothing,T,CH}
    DD = ForwardDiff.Dual{Nothing,D,CH}
    J = ForwardDiff.JacobianConfig{Nothing,T,CH,Tuple{Vector{D},Vector{D}}}
    JJ = ForwardDiff.JacobianConfig{Nothing,D,CH,Tuple{Vector{DD},Vector{DD}}}
    return (_LazyThreadCache{J}(n, m, :cfg1, slots),
        _LazyThreadCache{JJ}(n, m, :cfg2_inner, slots),
        _LazyThreadCache{J}(n, m, :cfg2_outer, slots),
        _LazyThreadCache{Vector{D}}(n, m, :buf_forward_inner, slots),
        _LazyThreadCache{Vector{T}}(n, m, :buf_forward_outer, slots),
        _LazyThreadCache{Matrix{D}}(n, m, :mbuf_inner, slots),
        _LazyThreadCache{Matrix{DD}}(n, m, :mbuf_outer, slots))
end

function _finite_thread_caches(::Type{T}, n, m, slots) where T
    C = FiniteDiff.JacobianCache{Vector{T},Vector{T},Vector{T},Vector{T},UnitRange{Int64},Nothing,Val{:central}(),T}
    return (_LazyThreadCache{C}(n, m, :cache1, slots),
        _LazyThreadCache{C}(n, m, :cache2, slots),
        _LazyThreadCache{Matrix{T}}(n, m, :buf_finite1, slots),
        _LazyThreadCache{Matrix{T}}(n, m, :buf_finite2, slots))
end

"""
    @autodiff struct MyModel <: AbstractContinuousDynamics ... end
    @autodiff struct MyModel <: AbstractContinuousDynamics ... end StaticReturn ForwardAD

Define the struct and generate its first- and second-order derivatives from
the model's evaluation methods (`dynamics`, `evaluate`, ...), with ForwardDiff
(`ForwardAD`) and finite differences (`FiniteDifference`), for both the
`StaticReturn` and the `InPlace` signatures. Signatures and methods listed
after the struct restrict the generated derivatives to those.

The macro adds fields and type parameters to the struct for the derivative
caches; an inner constructor keeps its signature. The generated code refers to
`PartiallyObservableSDDP` explicitly, so the calling module needs only
`using PartiallyObservableSDDP`. A parametric struct without an inner
constructor must be constructed with explicit type parameters.
"""
macro autodiff(type::Expr)
    _autodiff(__module__, macroexpand(__module__, type), [InPlace(), StaticReturn()], [ForwardAD(), FiniteDifference()])
end

macro autodiff(type::Expr, args...)
    sigs = FunctionSignature[]
    methods = DiffMethod[]
    for arg in args
        if arg isa Symbol
            earg = eval(arg)
            if earg <: FunctionSignature
                push!(sigs, earg())
            elseif earg <: DiffMethod
                push!(methods, earg())
            end
        end
    end
    _autodiff(__module__, macroexpand(__module__, type), sigs, methods)
end

function _autodiff(mod, expr::Expr, sigs::Vector{FunctionSignature}, methods::Vector{DiffMethod})
    jac_defs = Expr[]

    # Find the piece of `expr` that is a struct
    #  This handles e.g. a struct with Base.@kwdef
    out = findstruct(expr)
    if isnothing(out)
        error("Didn't find a struct expression after @autodiff.")
    end
    struct_expr, loc = out

    # Get signature for jacobian methods
    if struct_expr.args[2] isa Symbol
        error("Cannot use @autodiff on a model that is not a sub-type of PartiallyObservableSDDP.AbstractFunction.")
    end
    type_expr = struct_expr.args[2].args[1]

    parent_expr = get_struct_parent(struct_expr)
    parent = mod.eval(parent_expr)
    # Check if it's a subtype of ScalarFunction
    is_scalar_fun = parent <: ScalarFunction

    for method in methods
        for sig in sigs
            if !is_scalar_fun
                push!(jac_defs, gen_jacobian(sig, method, type_expr, mod))
                push!(jac_defs, gen_jacobian_derivative(sig, method, type_expr, mod))
                push!(jac_defs, gen_jacobian_and_derivative(sig, method, type_expr, mod))
                push!(jac_defs, gen_jacobian_3rd(sig, method, type_expr, mod))
                push!(jac_defs, gen_matrix_jacobian(sig, method, type_expr, mod))
                push!(jac_defs, gen_matrix_jacobian_derivative(sig, method, type_expr, mod))
                push!(jac_defs, gen_matrix_jacobian_and_derivative(sig, method, type_expr, mod))
            end
        end
        struct_expr = modify_struct_def(method, struct_expr, mod, is_scalar_fun)

        if is_scalar_fun
            gradfun, hessfun = gen_hessgrad(method, type_expr, mod)
            push!(jac_defs, gradfun)
            push!(jac_defs, hessfun)
        end
    end
    if !isnothing(loc[1])
        # Replace wherever the struct showed up in the original expression
        loc[1].args[loc[2]] = struct_expr
        # Return the original expression
        #  This handles e.g. Base.@kwdef
        struct_expr = expr
    end
    return quote
        Base.@__doc__ $(esc(struct_expr))
        $(Expr(:block, jac_defs...))
    end
end

"""
Find the first `struct` expression within `expr`.
"""
function findstruct(expr::Expr)
    if expr.head == :struct
        return (expr, (nothing,0))
    end
    for (i,arg) in enumerate(expr.args)
        if arg isa Expr && arg.head == :struct
            return (arg, (expr,i))
        end
        out = findstruct(arg)
        if !isnothing(out)
            return out
        end
    end
    return nothing
end
findstruct(any) = nothing

function get_call_signature(sig, diff, fname, fargs, type_expr, mod)
    # Get the name of the type
    local type_name
    if type_expr isa Expr
        if type_expr.head == :curly
            type_name = type_expr.args[1]
        else
            display(type_expr)
            error("Got an unexpected type expression. Can't generate the Jacobian.")
        end
    elseif type_expr isa Symbol
        type_name = type_expr
    end

    # Convert type to a GlobalRef
    (type_name isa Symbol) && (type_name = GlobalRef(mod, type_name))

    # Create the call signature
    if isnothing(sig)
        Expr(:call, GlobalRef(@__MODULE__, fname), :(::$(typeof(diff))), :(fun::$type_name), fargs...)
    else
        Expr(:call, GlobalRef(@__MODULE__, fname), :(::$(typeof(sig))), :(::$(typeof(diff))), :(fun::$type_name), fargs...)
    end
end

"""
Takes an inner constructor of the form:
```
function MyType(args...)
    ...
    new(args...)
end
```
and adds type params:
```
function MyType{params...}(args...) where {params...}
    ...
    new{params...}(args...)
end
```

"""
function add_params_to_innercon(fun, params)
    @assert fun.head == :function
    sig = fun.args[1]
    newsig = :($(copy(sig)) where {$(params...)})
    typename = newsig.args[1].args[1]
    newsig.args[1].args[1] = :($typename{$(params...)})

    newfun = copy(fun)
    newfun.args[1] = newsig
    newcall = newfun.args[2].args[end]
    newcall.args[1] = :(new{$(params...)})
    newfun
end

function get_struct_parent(struct_expr::Expr)
    @assert struct_expr.head == :struct
    typedef = struct_expr.args[2]
    if typedef.head != :(<:)
        error("Struct has no parent!")
    else
        parent_name = typedef.args[2]
        if parent_name isa Expr && parent_name.head == :curly
            parent_params = parent_name.args[2:end]
            parent_name = Expr(:where, parent_name, parent_params...)
        end
        return parent_name
    end
end

function get_parent_name(parent, mod)
    loc = nothing
    if parent isa Symbol
        return (parent, loc)
    end
    name_w_params = parent
    if parent isa Expr && parent.head == :where
        name_w_params = parent.args[1]
        loc = parent
    end

    name = name_w_params
    if name_w_params isa Expr && name_w_params.head == :curly
        name = name_w_params.args[1]
        loc = name_w_params
    end

    if name isa GlobalRef || name isa Symbol
        return (name, loc)
    end

    if name isa Expr && name.head == :.
        return (name, loc)
    end
    error("Couldn't get parent name")
end

function add_field_to_struct(struct_expr0::Expr, newfield::Vector{Expr}, init_field, pname::Union{Symbol,Nothing}, init_param, mod)

    struct_expr = copy(struct_expr0)
    @assert struct_expr.head == :struct
    typedef = struct_expr.args[2]
    body = struct_expr.args[3]

    # Get the name of the type
    structname = typedef.args[1]
    if structname isa Expr
        structname = structname.args[1]
    end

    # Check for valid sub-typing
    parent_expr = get_struct_parent(struct_expr)
    parent = mod.eval(parent_expr)
    if !(parent <: AbstractFunction)
        error("Type must be a sub-type of PartiallyObservableSDDP.AbstractFunction")
    end
    type_param = Symbol(datatype(parent))

    # Resolve the parent name in the original scope
    parent_name, loc = get_parent_name(parent_expr, mod)
    if !(parent_name isa GlobalRef)
        local gref
        if parent_name isa Symbol
            gref = GlobalRef(mod, parent_name)
        else
            typename = parent_name.args[2].value
            parent_module_symb = parent_name.args[1]
            parent_module = mod.eval(parent_module_symb)
            gref = GlobalRef(parent_module, parent_name.args[2].value)
        end
        if isnothing(loc)
            typedef.args[2] = gref
        else
            loc.args[1] = gref
        end
    end

    # Add type parameter
    has_params = false
    if !isnothing(pname)
        if typedef.args[1] isa Expr && typedef.args[1].head == :curly
            has_params = true
            typeparams = typedef.args[1].args

            # Check if the parameter name already exists
            for param in typeparams
                if (param isa Symbol && param == pname) || (param isa GlobalRef && param.name == pname)
                    error("Cannot add parameter, the type parameter $pname is already being used.")
                end
            end

            # Add to type params
            push!(typeparams, pname)
        elseif typedef.args[1] isa Symbol  # add new param
            typename = typedef.args[1]
            typedef.args[1] = :($typename{$pname})
        end
    end

    # Add field
    names = map(newfield) do field
        @assert field isa Expr && field.head == :(::)
        name = field.args[1]

        # Check if the field name already exists
        for field in body.args
            if field isa Expr && field.head == :(::) && field.args[1] == name
                error("Cannot add field, the field $name already exists")
            end
        end

        # Add the field to the end of the struct
        push!(body.args, field)

        name
    end

    # Modify the constructor
    constructor_found = false
    for (i,field) in enumerate(body.args)
        if field isa Expr && field.head == :function
            constructor_found |= add_config_to_constructor(field, type_param, names, init_field, init_param)
        elseif field isa Expr && (field.head == :(=) && field.args[1].head == :call
                && field.args[1].args[1] == structname)
            innercon = Expr(:function, field.args[1], field.args[2])
            constructor_found |= add_config_to_constructor(innercon, type_param, names, init_field, init_param)
            body.args[i] = deepcopy(innercon)
        end
    end

    # Add new constructor, if needed
    if !constructor_found
        inner_con = new_default_constructor(struct_expr0)
        push!(body.args, inner_con)
        add_config_to_constructor(inner_con, type_param, names, init_field, init_param)
    end
    return struct_expr
end

function new_default_constructor(struct_expr::Expr)
    @assert struct_expr.head == :struct
    struct_expr = copy(struct_expr)
    typedef = struct_expr.args[2]
    body = struct_expr.args[3]

    # Get the type name
    if typedef.head == :(<:)
        typename = typedef.args[1]
    else
        typename = typedef
    end

    # Get parameters
    params = []
    if typename isa Expr && typename.head == :curly
        params = typename.args[2:end]
    end

    # Get the field names
    args = map(filter(body.args) do arg
        (arg isa Expr && arg.head == :(::)) || arg isa Symbol
    end) do arg
        arg isa Expr ? arg.args[1] : arg
    end

    # Call to "new"
    inner_con = quote
        function $typename($(args...))
            new($(args...))
        end
    end
    inner_con = inner_con.args[2]
    @assert inner_con.head == :function

    # Add type params
    if !isempty(params)
        # Add "where" clause
        call = inner_con.args[1]
        inner_con.args[1] = Expr(:where, call, params...)

        # Add to "new"
        newcall = inner_con.args[2].args[end]
        newcall.args[1] = :(new{$(params...)})
    end

    return inner_con
end

function add_config_to_constructor(con, type_param, fieldname, init_field, init_param)
    @assert con.head == :function
    is_constructor = false
    constructor_body = con.args[2]
    for (j, line) in enumerate(reverse(constructor_body.args))
        i = length(constructor_body.args) - j + 1  # line number

        isnewcall(call) = call.args[1] == :new || (call.args[1] isa Expr && call.args[1].head == :curly && call.args[1].args[1] == :new)
        hasnewcall = line isa Expr && line.head == :call && isnewcall(line)
        hasnewassign = line isa Expr && line.head == :(=) && line.args[2] isa Expr && line.args[2].head == :call && isnewcall(line.args[2])
        if hasnewcall
            callfun = line
        elseif hasnewassign
            callfun = line.args[2]
        else
            continue
        end

        newparam = init_param(fieldname)
        add_newparam = !isnothing(newparam)

        # Add new param, so that the "new" call looks like
        # new{...,new_param}(...)
        if add_newparam
            @assert callfun.head == :call
            hasparams = callfun.args[1] isa Expr
            new_param0 = :(0)
            if hasparams  # append type param
                @assert callfun.args[1].head == :curly
                push!(callfun.args[1].args, new_param0)
            else  # add new type param
                @assert callfun.args[1] == :new
                callfun.args[1] = :(new{$new_param0})
            end
        end

        # Append assignment to make the line look like
        # model = new{..., new_param}(...)
        outname = :__model__
        if hasnewcall
            line = :($outname = $line)
            constructor_body.args[i] = line
        else
            # if a model is output, create an alias with the given name
            @assert line.head == :(=)
            if outname != line.args[1]
                insert!(constructor_body.args, i+1, :($outname = $(line.args[1])))
            end
        end

        # add the new argument to "new"
        callfun_new = copy(callfun)
        if add_newparam
            callfun_new.args[1].args[end] = newparam
        end
        append!(callfun_new.args, fieldname)  # add to the arguments to "new"

        # add lines after the call to "new" that initialize the new variables
        init_expr = init_field(outname, fieldname, type_param, callfun_new)
        for arg in reverse(init_expr.args)
            insert!(constructor_body.args, i+1, arg)
        end
        is_constructor = true
        break
    end
    return is_constructor
end

# Helper function for common input processing
function setup_vector_evaluation(fun, z, eval_expr)
    quote
        inputtype = PartiallyObservableSDDP.functioninputs(fun)
        input = PartiallyObservableSDDP.getinput(inputtype, z)
        threadid = Threads.threadid()

        # Common function definitions
        function f!(_y, _x)
            if inputtype == PartiallyObservableSDDP.StateControl()
                $eval_expr(fun, _y, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
            else
                $eval_expr(fun, _y, _x, time(z))
            end
        end

        function f(_x)
            if inputtype == PartiallyObservableSDDP.StateControl()
                $eval_expr(fun, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
            else
                $eval_expr(fun, _x, time(z))
            end
        end

        input, threadid
    end
end

function setup_matrix_evaluation(fun, z, eval_expr, A)
    quote
        inputtype = PartiallyObservableSDDP.functioninputs(fun)
        input = PartiallyObservableSDDP.getinput(inputtype, z)
        threadid = Threads.threadid()
        nrow, ncol = size(A)

        # Common function definitions for matrix processing
        function f!(_y, _x)
            if inputtype == PartiallyObservableSDDP.StateControl()
                $eval_expr(fun, _y, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
            else
                $eval_expr(fun, _y, _x, time(z))
            end
        end

        function f(_x)
            if inputtype == PartiallyObservableSDDP.StateControl()
                y = $eval_expr(fun, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
            else
                y = $eval_expr(fun, _x, time(z))
            end
            return vec(y)
        end

        input, threadid, nrow, ncol
    end
end

# Helper functions for first-order derivative (Jacobian) computation
compute_jacobian(::Type{StaticReturn}, ::Type{ForwardAD}) = quote
    use_state_t = applicable(PartiallyObservableSDDP.evaluate, fun, input, time(z))
    f_jac = if inputtype == PartiallyObservableSDDP.StateControl()
        (_x) -> PartiallyObservableSDDP.evaluate(fun, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
    else
        if use_state_t
            (_x) -> PartiallyObservableSDDP.evaluate(fun, _x, time(z))
        else
            (_x) -> PartiallyObservableSDDP.evaluate(fun, _x)
        end
    end
    J .= PartiallyObservableSDDP.ForwardDiff.jacobian(f_jac, input)
end

compute_jacobian(::Type{InPlace}, ::Type{ForwardAD}) = quote
    PartiallyObservableSDDP.ForwardDiff.jacobian!(J, f!, y, input, fun.cfg1[threadid])
end

compute_jacobian(::Type{StaticReturn}, ::Type{FiniteDifference}) = quote
    J .= PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(f, input)
end

compute_jacobian(::Type{InPlace}, ::Type{FiniteDifference}) = quote
    PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(J, f!, input, fun.cache1[threadid])
end

# In joint first/second-order calls, the StaticReturn ForwardAD Jacobian uses the
# closure `f_jac`, which the Hessian kernel (`compute_hessian`) then reuses.
compute_joint_jacobian(::Type{StaticReturn}, ::Type{ForwardAD}) = quote
    use_state_t = applicable(PartiallyObservableSDDP.evaluate, fun, input, time(z))
    f_jac = (_x) -> begin
        if inputtype == PartiallyObservableSDDP.StateControl()
            PartiallyObservableSDDP.evaluate(fun, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
        else
            use_state_t ? PartiallyObservableSDDP.evaluate(fun, _x, time(z)) : PartiallyObservableSDDP.evaluate(fun, _x)
        end
    end
    J .= PartiallyObservableSDDP.ForwardDiff.jacobian(f_jac, input)
end
compute_joint_jacobian(sig_type::Type{<:Union{StaticReturn, InPlace}}, diff_type::Type{<:Union{ForwardAD, FiniteDifference}}) = compute_jacobian(sig_type, diff_type)

# Helper functions for second-order derivative (Hessian) computation
# --- StaticReturn/ForwardAD second-order kernel helpers -------------------
#
# Keep both AD sweeps on ForwardDiff's static-input path. Writing the outer
# Jacobian into H avoids recursive return-type inference through two calls
# to jacobian, which can widen the Hessian to Any and box its entries.
# The explicit `f::F` specialization is needed for allocation-free writes.
# Non-static inputs and oversized static problems retain the array fallback.
@inline _static_return_vecjac(f::F, x) where {F} = vec(ForwardDiff.jacobian(f, x))

# Largest vec(J) length (= m*n) the static nested path is allowed to
# materialize as a StaticArray before deferring to the array fallback;
# beyond this the SMatrix sizes hurt compile time more than the saved
# allocations help.
const _STATIC_NESTED_HESSIAN_MAX_VECJAC = 512

function _static_return_hessian!(H, f::F, x::StaticArrays.StaticArray, n::Integer) where {F}
    m = size(H, 1)
    if m * n > _STATIC_NESTED_HESSIAN_MAX_VECJAC
        return _array_fallback_hessian!(H, f, x, n)
    end
    ForwardDiff.jacobian!(_reshape_columns(H, n), Base.Fix1(_static_return_vecjac, f), x)
    return nothing
end

# reshape(H, :, n) without the array header `reshape` allocates for an Array.
@inline _reshape_columns(H::Array, n::Integer) = Base.ReshapedArray(H, (div(length(H), n), Int(n)), ())
@inline _reshape_columns(H, n::Integer) = reshape(H, :, n)

_static_return_hessian!(H, f::F, x, n::Integer) where {F} =
    _array_fallback_hessian!(H, f, x, n)

function _array_fallback_hessian!(H, f::F, x, n::Integer) where {F}
    J2 = (_x) -> vec(ForwardDiff.jacobian(f, _x))
    ForwardDiff.jacobian!(reshape(H, :, n), J2, x)
    return nothing
end

compute_hessian(::Type{StaticReturn}, ::Type{ForwardAD}) = quote
    if !(@isdefined f_jac)
        hessian_use_state_t = applicable(PartiallyObservableSDDP.evaluate, fun, input, time(z))
        f_jac = (_x) -> begin
            if inputtype == PartiallyObservableSDDP.StateControl()
                PartiallyObservableSDDP.evaluate(fun, PartiallyObservableSDDP.StaticKnotPoint(z, _x))
            else
                hessian_use_state_t ? PartiallyObservableSDDP.evaluate(fun, _x, time(z)) : PartiallyObservableSDDP.evaluate(fun, _x)
            end
        end
    end
    PartiallyObservableSDDP._static_return_hessian!(H, f_jac, input, n)
end

compute_hessian(::Type{InPlace}, ::Type{ForwardAD}) = quote
    # `_J` is the outer output vector, vec(J). Passed as a matrix, so the
    # inner jacobian! does not reshape it (reshaping would allocate an array
    # header, which escapes when bounds checks are forced).
    J2!(_J, _x) = begin
        PartiallyObservableSDDP.ForwardDiff.jacobian!(PartiallyObservableSDDP._reshape_columns(_J, length(_x)), f!,
            fun.buf_forward_inner[threadid], _x, fun.cfg2_inner[threadid])
    end
    PartiallyObservableSDDP.ForwardDiff.jacobian!(H, J2!, fun.buf_forward_outer[threadid], input, fun.cfg2_outer[threadid])
end

compute_hessian(::Type{StaticReturn}, ::Type{FiniteDifference}) = quote
    J2(_x) = begin
        vec(PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(f, _x))
    end
    fun.buf_finite2[threadid] .= PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(J2, input)
    copyto!(H, fun.buf_finite2[threadid])
end

compute_hessian(::Type{InPlace}, ::Type{FiniteDifference}) = quote
    J2!(_y, _x) = begin
        _J = similar(_x, m, n)
        PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(_J, f!, _x, fun.cache1[threadid])
        _y .= vec(_J)
    end
    PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(fun.buf_finite2[threadid], J2!, input, fun.cache2[threadid])
    copyto!(H, fun.buf_finite2[threadid])
end

compute_jacobian_3rd(::Type{StaticReturn}, ::Type{ForwardAD}) = quote
    H2(_x) = begin
        PartiallyObservableSDDP.ForwardDiff.jacobian(f, _x)
    end
    H3(_x) = begin
        PartiallyObservableSDDP.ForwardDiff.jacobian(H2, _x)
    end
    PartiallyObservableSDDP.ForwardDiff.jacobian!(T, H3, input)
end

compute_jacobian_3rd(::Type{InPlace}, ::Type{ForwardAD}) = quote
    H2!(_J, _x) = begin
        PartiallyObservableSDDP.ForwardDiff.jacobian!(_J, f!, fun.buf_forward_inner[threadid], _x, fun.cfg2_inner[threadid])
    end
    H3!(_H, _x) = begin
        PartiallyObservableSDDP.ForwardDiff.jacobian!(_H, H2!, fun.buf_forward_inner[threadid], _x, fun.cfg2_inner[threadid])
    end
    PartiallyObservableSDDP.ForwardDiff.jacobian!(T, H3!, input)
end

compute_jacobian_3rd(::Type{StaticReturn}, ::Type{FiniteDifference}) = quote
    H2(_x) = begin
        vec(PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(f, _x))
    end
    H3(_x) = begin
        vec(PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(H2, _x))
    end
    T .= PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(H3, input)
end

compute_jacobian_3rd(::Type{InPlace}, ::Type{FiniteDifference}) = quote
    H2!(_y, _x) = begin
        _J = similar(_x, m, n)
        PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(_H, f!, _x)
        _y .= vec(_J)
    end
    H3!(_y, _x) = begin
        _T = similar(_x, m, n, n)
        PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(_T, J2!, _x)
        _y .= vec(_T)
    end
    PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(T, H3!, input)
end

# Whether the model defines the in-place `evaluate!` for these arguments. The
# StaticReturn matrix derivatives use it when it exists and the returning
# `evaluate` otherwise. `applicable` alone is not enough: the package defines
# generic `evaluate!` methods that forward to other argument forms or throw a
# NotImplementedError, so it also matches a model that defines only
# `evaluate`. A method the model defines lives outside this package.
_defines_inplace_evaluate_uncached(fun, A, args...) =
    applicable(evaluate!, fun, A, args...) &&
    parentmodule(which(evaluate!, Base.typesof(fun, A, args...))) !== @__MODULE__
# The knot-point form forwards to evaluate!(fun, y, x, u) unless the model
# overrides it.
_defines_inplace_evaluate_uncached(fun, A, z::AbstractKnotPoint) =
    invoke(_defines_inplace_evaluate_uncached, Tuple{Any,Any,Vararg{Any}}, fun, A, z) ||
    _defines_inplace_evaluate_uncached(fun, A, state(z), control(z))

# The answer depends only on the argument types and on the methods visible in
# the world the caller runs in, so it is cached per signature and world: the
# method lookup (`which`) is reflection that allocates on every call, and the
# derivatives ask on every evaluation. Readers take the current table without
# a lock (the generated derivatives index per-thread buffers by `threadid()`,
# and waiting for a lock there could let another task run on the thread and
# use them); a new entry replaces the table by an extended copy.
mutable struct _InplaceEvaluateTable
    @atomic entries::IdDict{Any,Tuple{UInt,Bool}}
end
const _INPLACE_EVALUATE_CACHE = _InplaceEvaluateTable(IdDict{Any,Tuple{UInt,Bool}}())
const _INPLACE_EVALUATE_LOCK = ReentrantLock()

@generated _evaluate_signature(fun, A, args...) = Tuple{fun, A, args...}

# Only a miss passes the arguments on (a call that takes them through a
# `Type` argument is not specialized, and boxes them).
@inline function _defines_inplace_evaluate(fun, A, args...)
    signature = _evaluate_signature(fun, A, args...)
    cached = _cached_inplace_evaluate(signature)
    cached === nothing || return cached
    return _store_inplace_evaluate!(signature, _defines_inplace_evaluate_uncached(fun, A, args...))
end

function _cached_inplace_evaluate(signature::Type)
    entry = get((@atomic _INPLACE_EVALUATE_CACHE.entries), signature, nothing)
    return entry !== nothing && entry[1] == Base.tls_world_age() ? entry[2] : nothing
end

function _store_inplace_evaluate!(signature::Type, defined::Bool)
    world = Base.tls_world_age()
    lock(_INPLACE_EVALUATE_LOCK)
    try
        entries = copy(@atomic _INPLACE_EVALUATE_CACHE.entries)
        entries[signature] = (world, defined)
        @atomic _INPLACE_EVALUATE_CACHE.entries = entries
    finally
        unlock(_INPLACE_EVALUATE_LOCK)
    end
    return defined
end

# ForwardDiff's mutating `jacobian!` builds its configuration and the dual
# output on every call, and the nested form of the second derivatives
# allocates a dual matrix per inner evaluation. These form the same duals over
# the static input (the second derivatives nested as ForwardDiff nests them:
# the outer Jacobian's direction at the inner level, the inner one at the top)
# into dual outputs cached per model and thread. Every dual component follows
# the same arithmetic whatever the number of partials carried, so the
# derivatives are those of ForwardDiff bit for bit.

# The function the generated methods differentiate: `evaluate!` into the dual
# output when the model defines it for these arguments (`inplace`, or
# `inplace_time` with the time for a state-only model), `evaluate` otherwise.
# `StateControl` models take a knot point with the input as its data.
struct _MatrixModelEvaluation{F,Z,I}
    fun::F
    z::Z
    inputtype::I
    inplace::Bool
    inplace_time::Bool
end

@inline function (e::_MatrixModelEvaluation)(y, x)
    if e.inputtype == StateControl()
        zx = StaticKnotPoint(e.z, x)
        e.inplace ? evaluate!(e.fun, y, zx) : (y .= evaluate(e.fun, zx))
    elseif e.inplace
        evaluate!(e.fun, y, x)
    elseif e.inplace_time
        evaluate!(e.fun, y, x, time(e.z))
    else
        y .= evaluate(e.fun, x, time(e.z))
    end
    return y
end

# The inner Jacobian of the nested ForwardDiff fallback (non-static or dual
# inputs): a callable struct rather than a closure, which would capture the
# `nrow`/`ncol` the generated methods assign twice and box them on every call.
struct _MatrixInnerJacobian{E}
    eval::E
    nrow::Int
    ncol::Int
    n::Int
end
function (j::_MatrixInnerJacobian)(_y, _x)
    ForwardDiff.jacobian!(reshape(_y, j.nrow * j.ncol, j.n), j.eval, similar(_x, j.nrow, j.ncol), _x)
    return nothing
end

# The cached dual output of this thread with the size of the function's value.
@inline function _matrix_dual_output!(cache::_LazyThreadCache{Matrix{D}}, i::Int, nrow::Int, ncol::Int) where {D}
    y = cache[i]
    size(y) == (nrow, ncol) && return y
    y = zeros(D, nrow, ncol)
    cache.data[i] = y
    return y
end

# x with partial c of entry l seeded where l == offset + c.
@inline _matrix_seed(x::StaticVector{N,T}, ::Type{ForwardDiff.Dual{Nothing,T,CH}}, offset::Int) where {N,T,CH} =
    SVector{N}(ntuple(l -> ForwardDiff.Dual{Nothing,T,CH}(x[l],
        ForwardDiff.Partials{CH,T}(ntuple(c -> l == offset + c ? one(T) : zero(T), Val(CH)))), Val(N)))

# A = f(x) and J[k + rc (j - 1)] = ∂A[k]/∂x_j (rc = length(A); J of any shape
# with that layout), as `ForwardDiff.jacobian!(J, f!, A, x)`. Returns false
# (and leaves the work to ForwardDiff) unless x is static with the element type
# of the cached duals (inputs that are duals themselves, of an enclosing
# derivative, nest through ForwardDiff).
_static_matrix_jacobian!(J, A, f, x, cache, i) = false
function _static_matrix_jacobian!(J, A, f::F, x::StaticVector{N,T},
        cache::_LazyThreadCache{Matrix{D}}, i::Int) where {F,N,T,CH,D<:ForwardDiff.Dual{Nothing,T,CH}}
    nrow, ncol = size(A)
    rc = nrow * ncol
    length(J) == rc * N || throw(DimensionMismatch("Jacobian size does not match the function"))
    y = _matrix_dual_output!(cache, i, nrow, ncol)
    for offset in 0:CH:N-1
        f(y, _matrix_seed(x, D, offset))
        @inbounds for k in 1:rc
            offset == 0 && (A[k] = ForwardDiff.value(y[k]))
            for c in 1:min(CH, N - offset)
                J[k + rc * (offset + c - 1)] = ForwardDiff.partials(y[k], c)
            end
        end
    end
    return true
end

# H[k + rc (i - 1) + rc N (j - 1)] = ∂²A[k]/∂x_i∂x_j (rc = length(A)), as the
# Jacobian over x_j of the Jacobian over x_i. False as `_static_matrix_jacobian!`.
_static_matrix_hessian!(H, nrow, ncol, f, x, cache, i) = false
function _static_matrix_hessian!(H, nrow::Int, ncol::Int, f::F, x::StaticVector{N,T},
        cache::_LazyThreadCache{Matrix{DD}}, i::Int) where {F,N,T,CH,D<:ForwardDiff.Dual{Nothing,T,CH},DD<:ForwardDiff.Dual{Nothing,D,CH}}
    rc = nrow * ncol
    length(H) == rc * N * N || throw(DimensionMismatch("Hessian size does not match the function"))
    y = _matrix_dual_output!(cache, i, nrow, ncol)
    for outer in 0:CH:N-1
        xo = _matrix_seed(x, D, outer)
        for inner in 0:CH:N-1
            xi = SVector{N}(ntuple(l -> DD(xo[l], ForwardDiff.Partials{CH,D}(ntuple(c ->
                l == inner + c ? one(D) : zero(D), Val(CH)))), Val(N)))
            f(y, xi)
            @inbounds for cj in 1:min(CH, N - outer), ci in 1:min(CH, N - inner), k in 1:rc
                H[k + rc * (inner + ci - 1) + rc * N * (outer + cj - 1)] =
                    ForwardDiff.partials(ForwardDiff.partials(y[k], ci), cj)
            end
        end
    end
    return true
end

# Helper functions for matrix first-order derivative computation
compute_matrix_jacobian(::Type{StaticReturn}, ::Type{ForwardAD}) = quote
    # Assigned once: a flag assigned twice and captured below would be boxed.
    use_inplace_sc = inputtype == PartiallyObservableSDDP.StateControl() &&
        PartiallyObservableSDDP._defines_inplace_evaluate(fun, A, PartiallyObservableSDDP.StaticKnotPoint(z, input))
    use_inplace_state = PartiallyObservableSDDP._defines_inplace_evaluate(fun, A, input)
    use_inplace_state_t = PartiallyObservableSDDP._defines_inplace_evaluate(fun, A, input, time(z))
    # evaluate! into the dual output where the model defines it, evaluate otherwise.
    matrix_eval = PartiallyObservableSDDP._MatrixModelEvaluation(fun, z, inputtype,
        inputtype == PartiallyObservableSDDP.StateControl() ? use_inplace_sc : use_inplace_state,
        use_inplace_state_t)
    if !PartiallyObservableSDDP._static_matrix_jacobian!(J, A, matrix_eval, input, fun.mbuf_inner, threadid)
        PartiallyObservableSDDP.ForwardDiff.jacobian!(J, matrix_eval, A, input)
    end
end

compute_matrix_jacobian(::Type{InPlace}, ::Type{ForwardAD}) = quote
    if !PartiallyObservableSDDP._static_matrix_jacobian!(J, A,
            PartiallyObservableSDDP._MatrixModelEvaluation(fun, z, inputtype,
                inputtype == PartiallyObservableSDDP.StateControl(), true),
            input, fun.mbuf_inner, threadid)
        PartiallyObservableSDDP.ForwardDiff.jacobian!(J, f!, A, input)
    end
end

compute_matrix_jacobian(::Type{StaticReturn}, ::Type{FiniteDifference}) = quote
    copyto!(J, PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(f, input))
end

compute_matrix_jacobian(::Type{InPlace}, ::Type{FiniteDifference}) = quote
    PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(J, f!, input)
end

# Helper functions for matrix second-order derivative computation
compute_matrix_hessian(::Type{StaticReturn}, ::Type{ForwardAD}) = quote
    # Assigned once: a flag assigned twice and captured below would be boxed.
    use_inplace_sc = inputtype == PartiallyObservableSDDP.StateControl() &&
        PartiallyObservableSDDP._defines_inplace_evaluate(fun, A, PartiallyObservableSDDP.StaticKnotPoint(z, input))
    use_inplace_state = PartiallyObservableSDDP._defines_inplace_evaluate(fun, A, input)
    use_inplace_state_t = PartiallyObservableSDDP._defines_inplace_evaluate(fun, A, input, time(z))
    matrix_eval = PartiallyObservableSDDP._MatrixModelEvaluation(fun, z, inputtype,
        inputtype == PartiallyObservableSDDP.StateControl() ? use_inplace_sc : use_inplace_state,
        use_inplace_state_t)
    if !PartiallyObservableSDDP._static_matrix_hessian!(H, nrow, ncol, matrix_eval, input, fun.mbuf_outer, threadid)
        buf = fun.buf_forward_outer[threadid]
        outlen = nrow*ncol*n
        if length(buf) < outlen
            resize!(buf, outlen)
        end
        PartiallyObservableSDDP.ForwardDiff.jacobian!(H, PartiallyObservableSDDP._MatrixInnerJacobian(matrix_eval, nrow, ncol, n), buf, input)
    end
end

compute_matrix_hessian(::Type{InPlace}, ::Type{ForwardAD}) = quote
    if !PartiallyObservableSDDP._static_matrix_hessian!(H, nrow, ncol,
            PartiallyObservableSDDP._MatrixModelEvaluation(fun, z, inputtype,
                inputtype == PartiallyObservableSDDP.StateControl(), true),
            input, fun.mbuf_outer, threadid)
        buf = fun.buf_forward_outer[threadid]
        outlen = nrow*ncol*n
        if length(buf) < outlen
            resize!(buf, outlen)
        end
        PartiallyObservableSDDP.ForwardDiff.jacobian!(H, PartiallyObservableSDDP._MatrixInnerJacobian(f!, nrow, ncol, n), buf, input)
    end
end

compute_matrix_hessian(::Type{StaticReturn}, ::Type{FiniteDifference}) = quote
    f2(_x) = begin
        vec(PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(f, _x))
    end
    copyto!(H, PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian(f2, input))
end

compute_matrix_hessian(::Type{InPlace}, ::Type{FiniteDifference}) = quote
    f2!(_y, _x) = begin
        _J = similar(_x, nrow*ncol, n)
        PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(_J, f!, _x)
    end
    PartiallyObservableSDDP.FiniteDiff.finite_difference_jacobian!(H, f2!, input)
end

# Function evaluation helpers
evaluate_function(::Type{StaticReturn}) = quote
    y .= f(input)
end

evaluate_function(::Type{InPlace}) = quote
    f!(y, input)
end

evaluate_matrix_function(::Type{StaticReturn}) = quote
    copyto!(A, f(input))
end

evaluate_matrix_function(::Type{InPlace}) = quote
    f!(A, input)
end

# Evaluation function selection
get_eval_function(::Type{StaticReturn}) = GlobalRef(@__MODULE__, :evaluate)
get_eval_function(::Type{InPlace}) = GlobalRef(@__MODULE__, :(evaluate!))

# Common generator functions using multiple dispatch
function gen_jacobian(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :jacobian!
    fargs = (:J, :y, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid = $(setup_vector_evaluation(:fun, :z, eval))

        n = length(input)
        m = length(y)

        # Function evaluation
        $(evaluate_function(sig_type))

        # First-order derivative computation
        $(compute_jacobian(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

function gen_jacobian_derivative(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :jacobian_derivative!
    fargs = (:H, :y, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid = $(setup_vector_evaluation(:fun, :z, eval))

        n = length(input)
        m = length(y)

        # Function evaluation
        $(evaluate_function(sig_type))

        # Second-order derivative computation
        $(compute_hessian(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

function gen_jacobian_and_derivative(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :jacobian_and_derivative!
    fargs = (:H, :J, :y, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid = $(setup_vector_evaluation(:fun, :z, eval))

        n = length(input)
        m = length(y)

        # Function evaluation
        $(evaluate_function(sig_type))

        # First-order derivative computation
        $(compute_joint_jacobian(sig_type, diff_type))

        # Second-order derivative computation
        $(compute_hessian(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

function gen_jacobian_3rd(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :jacobian_3rd!
    fargs = (:T, :H, :J, :y, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid = $(setup_vector_evaluation(:fun, :z, eval))

        n = length(input)
        m = length(y)

        # Function evaluation
        $(evaluate_function(sig_type))

        # First-order derivative computation
        $(compute_jacobian(sig_type, diff_type))

        # Second-order derivative computation
        $(compute_hessian(sig_type, diff_type))

        # Second-order derivative computation
        $(compute_jacobian_3rd(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

function gen_matrix_jacobian(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :matrix_jacobian!
    fargs = (:J, :A, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid, nrow, ncol = $(setup_matrix_evaluation(:fun, :z, eval, :A))

        n = length(input)

        # Function evaluation
        $(evaluate_matrix_function(sig_type))

        # First-order derivative computation
        $(compute_matrix_jacobian(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

function gen_matrix_jacobian_derivative(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :matrix_jacobian_derivative!
    fargs = (:H, :A, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid, nrow, ncol = $(setup_matrix_evaluation(:fun, :z, eval, :A))

        n = length(input)

        # Function evaluation
        $(evaluate_matrix_function(sig_type))

        # Second-order derivative computation
        $(compute_matrix_hessian(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

function gen_matrix_jacobian_and_derivative(sig::S, diff::D, type_expr, mod) where {S<:Union{StaticReturn, InPlace}, D<:Union{ForwardAD, FiniteDifference}}
    fname = :matrix_jacobian_and_derivative!
    fargs = (:H, :J, :A, :z)
    callsig = get_call_signature(sig, diff, fname, fargs, type_expr, mod)

    # Dispatch by type information
    sig_type = typeof(sig)
    diff_type = typeof(diff)

    # Select appropriate evaluation function
    eval = get_eval_function(sig_type)

    fun_body = quote
        input, threadid, nrow, ncol = $(setup_matrix_evaluation(:fun, :z, eval, :A))

        n = length(input)

        # Function evaluation
        $(evaluate_matrix_function(sig_type))

        # First-order derivative computation
        $(compute_matrix_jacobian(sig_type, diff_type))

        # Second-order derivative computation
        $(compute_matrix_hessian(sig_type, diff_type))

        return nothing
    end
    Expr(:function, callsig, fun_body)
end

# Helper for evaluation function setup in gradient/hessian calculations
function setup_scalar_evaluation(z, eval_expr)
    quote
        threadid = Threads.threadid()
        f(_z) = $eval_expr(fun, getstate(z, _z), getcontrol(z, _z), getparams(z))
        threadid
    end
end

# Helper for computing gradients by differentiation method
compute_gradient(::Type{ForwardAD}) = quote
    PartiallyObservableSDDP.ForwardDiff.gradient!(grad, f, getdata(z), fun.gradcfg[threadid])
end

compute_gradient(::Type{FiniteDifference}) = quote
    PartiallyObservableSDDP.FiniteDiff.finite_difference_gradient!(grad, f, getdata(z), fun.gradcache[threadid])
end

# Helper for computing hessians by differentiation method
compute_hessian(::Type{ForwardAD}) = quote
    PartiallyObservableSDDP.ForwardDiff.hessian!(hess, f, getdata(z), fun.hesscfg[threadid])
end

compute_hessian(::Type{FiniteDifference}) = quote
    cache = fun.hesscache[threadid]
    cache.xmm .= z; cache.xmp .= z; cache.xpm .= z; cache.xpp .= z
    PartiallyObservableSDDP.FiniteDiff.finite_difference_hessian!(hess, f, getdata(z), cache)
end

# Combined generator for gradient and hessian functions
function gen_hessgrad(diff::D, type_expr, mod) where D<:Union{ForwardAD, FiniteDifference}
    diff_type = typeof(diff)
    eval = GlobalRef(@__MODULE__, :evaluate)

    # Generate gradient function
    grad_fname = :gradient!
    grad_fargs = (:grad, :z)
    grad_callsig = get_call_signature(nothing, diff, grad_fname, grad_fargs, type_expr, mod)

    grad_body = quote
        threadid = $(setup_scalar_evaluation(:z, eval))
        $(compute_gradient(diff_type))
        return nothing
    end
    gradfun = Expr(:function, grad_callsig, grad_body)

    # Generate hessian function
    hess_fname = :hessian!
    hess_fargs = (:hess, :z)
    hess_callsig = get_call_signature(nothing, diff, hess_fname, hess_fargs, type_expr, mod)

    hess_body = quote
        threadid = $(setup_scalar_evaluation(:z, eval))
        $(compute_hessian(diff_type))
        return nothing
    end
    hessfun = Expr(:function, hess_callsig, hess_body)

    return gradfun, hessfun
end

function modify_chunk_size(n::Int, m::Int)
    max_dim = max(n, m)

    if max_dim <= DEFAULT_CHUNK_SIZE
        return max_dim
    else

        return DEFAULT_CHUNK_SIZE
    end
end

function init_cfg(outname, fieldname, type_param, callfun)
    if length(fieldname) == 7
        init = [
            :(($(fieldname...),) = PartiallyObservableSDDP._forward_thread_caches(
                $type_param, Val(_chunk_size), _n, _m, _nthreads))
        ]
    else
        init = [
            :($(fieldname[1]) = [PartiallyObservableSDDP.ForwardDiff.GradientConfig(nothing, zeros($type_param, _n)) for i = 1:_nthreads])
            :($(fieldname[2]) = [PartiallyObservableSDDP.ForwardDiff.HessianConfig(nothing, zeros($type_param, _n)) for i = 1:_nthreads])
        ]
    end
    quote
        _n = PartiallyObservableSDDP.input_dim($outname)
        _m = PartiallyObservableSDDP.output_dim($outname)
        _chunk_size = $(modify_chunk_size)(_n, _m)
        _nthreads = Threads.maxthreadid()
        $(init...)
        $outname = $callfun
    end
end

function init_cfg_param(fieldname)
    if length(fieldname) == 7
        :(_chunk_size)
    else
        :(length($(fieldname[1])[1].seeds))
    end
end

function modify_struct_def(::ForwardAD, struct_expr::Expr, mod, is_scalar_fun)
    pname = :JCH
    parent_name = get_struct_parent(struct_expr)
    parent = mod.eval(parent_name)
    type_param = Symbol(datatype(parent))
    if is_scalar_fun
        newfield = [
            :(gradcfg::Vector{PartiallyObservableSDDP.ForwardDiff.GradientConfig{Nothing, Float64, JCH, Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing, Float64, JCH}}}})
            :(hesscfg::Vector{PartiallyObservableSDDP.ForwardDiff.HessianConfig{Nothing, Float64, JCH, Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing, PartiallyObservableSDDP.ForwardDiff.Dual{Nothing, Float64, JCH}, JCH}}, Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing, Float64, JCH}}}})
        ]
    else
        newfield = [
            :(cfg1::PartiallyObservableSDDP._LazyThreadCache{PartiallyObservableSDDP.ForwardDiff.JacobianConfig{Nothing, $type_param, $pname, Tuple{Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}},Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}}}}}),
            :(cfg2_inner::PartiallyObservableSDDP._LazyThreadCache{PartiallyObservableSDDP.ForwardDiff.JacobianConfig{Nothing, PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}, $pname, Tuple{Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname},$pname}},Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname},$pname}}}}}),
            :(cfg2_outer::PartiallyObservableSDDP._LazyThreadCache{PartiallyObservableSDDP.ForwardDiff.JacobianConfig{Nothing, $type_param, $pname, Tuple{Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}},Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}}}}}),
            :(buf_forward_inner::PartiallyObservableSDDP._LazyThreadCache{Vector{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}}}),
            :(buf_forward_outer::PartiallyObservableSDDP._LazyThreadCache{Vector{$type_param}}),
            # Dual outputs of matrix-valued functions (`_static_matrix_jacobian!`).
            :(mbuf_inner::PartiallyObservableSDDP._LazyThreadCache{Matrix{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname}}}),
            :(mbuf_outer::PartiallyObservableSDDP._LazyThreadCache{Matrix{PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,PartiallyObservableSDDP.ForwardDiff.Dual{Nothing,$type_param,$pname},$pname}}})
        ]
    end

    struct_expr = copy(struct_expr)
    @assert struct_expr.head == :struct

    return add_field_to_struct(struct_expr, newfield, init_cfg, pname, init_cfg_param, mod)
end

function init_cache(outname, fieldname, type_param, callfun)
    if length(fieldname) == 4
        init = [
            :(($(fieldname...),) = PartiallyObservableSDDP._finite_thread_caches(
                $type_param, _n, _m, _nthreads))
        ]
    else
        init = [
            :($(fieldname[1]) = [PartiallyObservableSDDP.FiniteDiff.GradientCache(zeros(_n), zeros(_n), Val(:forward)) for i = 1:_nthreads])
            :($(fieldname[2]) = [PartiallyObservableSDDP.FiniteDiff.HessianCache(zeros(_n), zeros(_n), zeros(_n), zeros(_n), Val(:hcentral), Val(true)) for i = 1:_nthreads])
        ]
    end
    quote
        _n = PartiallyObservableSDDP.input_dim($outname)
        _m = PartiallyObservableSDDP.output_dim($outname)
        _nthreads = Threads.maxthreadid()
        $(init...)
        $outname = $callfun
    end
end

init_cache_param(fieldname) = nothing

function modify_struct_def(::FiniteDifference, struct_expr::Expr, mod, is_scalar_fun)
    pname = nothing
    parent_name = get_struct_parent(struct_expr)
    parent = mod.eval(parent_name)
    type_param = Symbol(datatype(parent))
    if is_scalar_fun
        newfield = [
            :(gradcache::Vector{PartiallyObservableSDDP.FiniteDiff.GradientCache{Nothing, Nothing, Nothing, Vector{Float64}, Val{:forward}(), Float64, Val{true}()}})
            :(hesscache::Vector{PartiallyObservableSDDP.FiniteDiff.HessianCache{Vector{Float64}, Val{:hcentral}(), Val{true}()}})
        ]
    else
        newfield = [
            :(cache1::PartiallyObservableSDDP._LazyThreadCache{PartiallyObservableSDDP.FiniteDiff.JacobianCache{Vector{$type_param},Vector{$type_param},Vector{$type_param},Vector{$type_param},UnitRange{Int64},Nothing,Val{:central}(),$type_param}}),
            :(cache2::PartiallyObservableSDDP._LazyThreadCache{PartiallyObservableSDDP.FiniteDiff.JacobianCache{Vector{$type_param},Vector{$type_param},Vector{$type_param},Vector{$type_param},UnitRange{Int64},Nothing,Val{:central}(),$type_param}}),
            :(buf_finite1::PartiallyObservableSDDP._LazyThreadCache{Matrix{$type_param}}),
            :(buf_finite2::PartiallyObservableSDDP._LazyThreadCache{Matrix{$type_param}})
        ]
    end

    struct_expr = copy(struct_expr)
    @assert struct_expr.head == :struct

    return add_field_to_struct(struct_expr, newfield, init_cache, pname, init_cache_param, mod)
end
