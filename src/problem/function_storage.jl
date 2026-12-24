struct _FunctionStorage{X,U,E}
    states::X
    inputs::U
    omitted_inputs::E
    input_dimension::Int
    # A reusable component knot point per thread, rebound to the knot point of
    # each call (see `_with_rebound_component_knot`).
    knots::Vector{Any}
end
function _FunctionStorage(layout)
    return _FunctionStorage(ComponentStorageAdapter(layout.states),
        ComponentStorageAdapter(layout.inputs), ComponentStorageAdapter(()),
        layout_dimension(layout, :input), Any[nothing for _ in 1:Threads.maxthreadid()])
end

# `f` of the knot point `z` with its components bound through the precomputed
# axes, keeping the trajectory storage. A component knot point with static
# dimensions and a control (the knot points of the solvers) is rebound to a
# reused knot point of an inferred type, so `f` is called statically: its
# component lengths are those dimensions by construction, and the hidden
# terminal control below applies only to an empty control.
@inline function _with_function_knotpoint(f::F, storage::_FunctionStorage,
        z::ComponentKnotPoint{Nx,Nu}) where {F,Nx,Nu}
    Nx isa Int && Nu isa Int && Nu > 0 || return _with_any_function_knotpoint(f, storage, z)
    x = component_storage(state(z), storage.states)
    u = component_storage(control(z), storage.inputs)
    return _with_rebound_component_knot(f, storage.knots, Val(Nx), Val(Nu), x, u, time(z), timestep(z))
end
@inline _with_function_knotpoint(f::F, storage::_FunctionStorage, z::AbstractKnotPoint) where {F} =
    _with_any_function_knotpoint(f, storage, z)

function _with_any_function_knotpoint(f::F, storage::_FunctionStorage, z::AbstractKnotPoint) where {F}
    x = component_storage(state(z), storage.states)
    input_values = control(z)
    input_adapter = storage.inputs
    if isempty(input_values) && is_terminal(z) && storage.input_dimension > 0
        # Vector knots hide terminal controls even when their flat buffer still
        # stores them. Preserve that capacity for kernels and their derivatives.
        data = getdata(z)
        input_values = view(data, state_dim(z) + 1:length(data))
        isempty(input_values) && (input_adapter = storage.omitted_inputs)
    end
    u = component_storage(input_values, input_adapter)
    return f(ComponentKnotPoint(x, u, time(z), timestep(z)))
end

# `f` of the component knot point over `x` and `u` with the dimensions `Nx`
# and `Nu`: a reused knot point rebound to them (its components and times), so
# the call allocates nothing. It is the knot point the constructor would build,
# with the same types.
#
# The knot point is taken out of the slot of its thread while `f` runs and put
# back afterwards. If `f` yields (waiting for a lock, say), a task that then
# runs on the thread finds the slot empty and builds its own knot point instead
# of rebinding the one in use. A slot is read and written only on its own
# thread: the knot point goes back into the slot of the thread the call ends
# on, which differs from the first if the task migrated.
function _with_rebound_component_knot(f::F, knots::Vector{Any}, ::Val{Nx}, ::Val{Nu},
        x::Tx, u::Tu, t::T, dt::T) where {F,Nx,Nu,Tx<:ComponentArray,Tu<:ComponentArray,T}
    V = _plain_component_vectype(Tx, Tu)
    V === nothing && return f(ComponentKnotPoint{Nx,Nu}(x, u, t, dt))
    KP = ComponentKnotPoint{Nx,Nu,V,T,Tx,Tu}
    i = Threads.threadid()
    i <= length(knots) || return f(ComponentKnotPoint{Nx,Nu}(x, u, t, dt)::KP)
    cached = knots[i]
    if cached isa KP
        knots[i] = nothing
        cached.x = x
        cached.u = u
        cached.t = t
        cached.dt = dt
        knot = cached
    else
        knot = ComponentKnotPoint{Nx,Nu}(x, u, t, dt)::KP
    end
    result = f(knot)
    j = Threads.threadid()
    j <= length(knots) && (knots[j] = knot)
    return result
end

# `_component_knotpoint_vectype(x, u, false)` from the types of `x` and `u`
# when they determine it (ordinary backing vectors and a component name the
# state and input share, as for belief knot points), `nothing` otherwise. The
# run-time version is not inferred, and the knot type with it.
@generated function _plain_component_vectype(::Type{Tx}, ::Type{Tu}) where {Tx<:ComponentArray,Tu<:ComponentArray}
    ordinary(A) = A <: Vector{<:Number} || (A <: SubArray && ordinary(A.parameters[3]))
    data_type(C) = C.parameters[3]
    ordinary(data_type(Tx)) && ordinary(data_type(Tu)) || return nothing
    axes_x, axes_u = ComponentArrays.getaxes(Tx), ComponentArrays.getaxes(Tu)
    length(axes_x) == 1 && length(axes_u) == 1 || return nothing
    keys_x = keys(ComponentArrays.indexmap(axes_x[1]))
    keys_u = keys(ComponentArrays.indexmap(axes_u[1]))
    any(key -> key in keys_x, keys_u) || return nothing
    return Vector{promote_type(eltype(Tx), eltype(Tu))}
end
_with_rebound_component_knot(f::F, knots, nx, nu, x, u, t, dt) where {F} =
    f(ComponentKnotPoint(x, u, t, dt))

struct _LayoutCost{C,L,S} <: CostFunction
    cost::C
    layout::L
    storage::S
end
_LayoutCost(cost, layout) = _LayoutCost(cost, layout, _FunctionStorage(layout))
evaluate(cost::_LayoutCost, z::AbstractKnotPoint) =
    _with_function_knotpoint(knot -> evaluate(cost.cost, knot), cost.storage, z)

struct _LayoutConstraint{C,L,S} <: StageConstraint
    constraint::C
    layout::L
    storage::S
end
_LayoutConstraint(constraint, layout) =
    _LayoutConstraint(constraint, layout, _FunctionStorage(layout))
state_dim(con::_LayoutConstraint) = layout_dimension(con.layout, :state)
control_dim(con::_LayoutConstraint) = layout_dimension(con.layout, :input)
output_dim(con::_LayoutConstraint) = output_dim(con.constraint)
functioninputs(con::_LayoutConstraint) = functioninputs(con.constraint)
sense(con::_LayoutConstraint) = sense(con.constraint)
is_bound(con::_LayoutConstraint) = is_bound(con.constraint)
check_dims(con::_LayoutConstraint, n, m) = check_dims(con.constraint, n, m)
evaluate!(con::_LayoutConstraint, value, z::AbstractKnotPoint) =
    _with_function_knotpoint(knot -> evaluate!(con.constraint, value, knot), con.storage, z)

for Method in (DiffMethod, UserDefined, ForwardAD, FiniteDifference)
    @eval begin
        gradient!(method::$Method, cost::_LayoutCost, gradient, z::AbstractKnotPoint) =
            _with_function_knotpoint(knot -> gradient!(method, cost.cost, gradient, knot), cost.storage, z)
        hessian!(method::$Method, cost::_LayoutCost, hessian, z::AbstractKnotPoint) =
            _with_function_knotpoint(knot -> hessian!(method, cost.cost, hessian, knot), cost.storage, z)
        function jacobian!(signature::FunctionSignature, method::$Method,
                con::_LayoutConstraint, J, value, z::AbstractKnotPoint)
            return _with_function_knotpoint(con.storage, z) do knot
                jacobian!(signature, method, con.constraint, J, value, knot)
            end
        end
        function jacobian_derivative!(signature::FunctionSignature, method::$Method,
                con::_LayoutConstraint, H, value, z::AbstractKnotPoint)
            return _with_function_knotpoint(con.storage, z) do knot
                jacobian_derivative!(signature, method, con.constraint, H, value, knot)
            end
        end
        function jacobian_derivative!(signature::FunctionSignature, method::$Method,
                con::_LayoutConstraint, H, multipliers, value, z::AbstractKnotPoint)
            return _with_function_knotpoint(con.storage, z) do knot
                jacobian_derivative!(signature, method, con.constraint, H, multipliers, value, knot)
            end
        end
    end
end

_structured_function_layout(layout) = any(block -> block.id !== :nominal ||
    length(block.storage_shape) > 1, (layout.states..., layout.inputs...))
_storage_signature(layout) = (map(block -> (block.id, block.indices, block.storage_shape), layout.states),
    map(block -> (block.id, block.indices, block.storage_shape), layout.inputs))

_adapt_objective_storage(objective::AbstractObjective, layouts) = objective
function _concrete_costs(costs)
    C = typeof(first(costs))
    if all(cost -> typeof(cost) === C, costs)
        return costs isa Vector{C} ? costs : Vector{C}(costs)
    end
    return costs isa Vector{<:CostFunction} ? costs : CostFunction[costs...]
end
function _adapt_objective_storage(objective::Objective, layouts)
    length(objective) == length(layouts) || throw(DimensionMismatch("objective must have one cost per optimization knot"))
    any(_structured_function_layout, layouts) || return objective
    costs = [_structured_function_layout(layouts[k]) && !(cost isa _LayoutCost) ?
        _LayoutCost(cost, layouts[k]) : cost for (k, cost) in enumerate(objective.cost)]
    result = Objective(_concrete_costs(costs); diffmethod=copy(objective.diffmethod))
    result.const_grad .= objective.const_grad
    result.const_hess .= objective.const_hess
    return result
end

function _adapt_constraint_storage(constraints::ConstraintList, layouts)
    any(_structured_function_layout, layouts) || return constraints
    result = ConstraintList(copy(constraints.nx), copy(constraints.nu))
    for i in eachindex(constraints.constraints)
        constraint, indices = constraints.constraints[i], constraints.inds[i]
        layout = layouts[first(indices)]
        adapted = constraint
        if !is_bound(constraint) && !(constraint isa _LayoutConstraint) &&
                any(k -> _structured_function_layout(layouts[k]), indices)
            signature = _storage_signature(layout)
            differing = filter(k -> _storage_signature(layouts[k]) != signature, indices)
            isempty(differing) || throw(ArgumentError(
                "constraint $(typeof(constraint)) added over knots $(first(indices)):$(last(indices)) " *
                "spans different decision storage layouts: knots $(collect(differing)) differ from knot " *
                "$(first(indices)). Add the constraint separately for each run of knots that share a layout."))
            adapted = _LayoutConstraint(constraint, layout)
        end
        add_constraint!(result, adapted, indices;
            sig=constraints.sigs[i], diffmethod=constraints.diffs[i], options=constraints.options[i])
    end
    return result
end

function _bind_problem_functions(objective, constraints, transitions)
    layouts = ModelLayout[storage_layout(model) for model in transitions]
    final_layout = last(layouts)
    push!(layouts, ModelLayout(final_layout.outputs, final_layout.inputs, final_layout.outputs;
        defaults=final_layout.defaults))
    return _adapt_objective_storage(objective, layouts), _adapt_constraint_storage(constraints, layouts)
end
