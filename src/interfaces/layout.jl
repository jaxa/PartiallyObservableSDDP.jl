abstract type StorageRepresentation end
struct DenseStorage <: StorageRepresentation end
struct FullCovariance <: StorageRepresentation end

abstract type InputApplication end
"Hold an input constant throughout the optimization interval."
struct HoldInput <: InputApplication end
"Apply an input at the first transition of the optimization interval."
struct FirstInput <: InputApplication end
"Keep an input active during propagation, including after an impulse."
struct PersistentInput <: InputApplication end

"""
    LayoutBlock(id, indices; shape, storage_shape=shape, role, representation,
                domain, coordinates, application, default)

A declared model block. `shape` is the mathematical shape and `storage_shape`
describes its actual storage. Ranges refer to the
state, input, or output vector separately. Neither a name nor an array container
implies a mathematical domain or an input application policy.
"""
struct LayoutBlock{S,SS,R,C,A,D}
    id::Symbol
    indices::UnitRange{Int}
    shape::S
    storage_shape::SS
    role::Symbol
    representation::R
    domain::Symbol
    coordinates::C
    application::A
    default::D
    function LayoutBlock(id::Symbol, indices::AbstractUnitRange{<:Integer};
            shape=(length(indices),), storage_shape=shape, role::Symbol=:state,
            representation::StorageRepresentation=DenseStorage(),
            domain::Symbol=:euclidean,
            coordinates=(quantity=:unspecified, frame=:unspecified),
            application::InputApplication=HoldInput(), default=nothing)
        first(indices) >= 1 || throw(ArgumentError("block indices must be one-based"))
        dims = Tuple(Int.(shape))
        storage_dims = Tuple(Int.(storage_shape))
        all(>=(0), dims) && all(>=(0), storage_dims) ||
            throw(ArgumentError("block dimensions must be nonnegative"))
        prod(storage_dims) == length(indices) || throw(DimensionMismatch(
            "storage_shape of block :$id does not match its range"))
        if representation isa FullCovariance
            length(dims) == 2 && dims[1] == dims[2] && dims == storage_dims ||
                throw(ArgumentError("full covariance must use square matrix storage"))
        end
        range = Int(first(indices)):Int(last(indices))
        new{typeof(dims),typeof(storage_dims),typeof(representation),typeof(coordinates),
            typeof(application),typeof(default)}(
            id, range, dims, storage_dims, role, representation, domain,
            coordinates, application, default)
    end
end

function with_application(block::LayoutBlock, application::InputApplication)
    return LayoutBlock(block.id, block.indices;
        shape=block.shape, storage_shape=block.storage_shape, role=block.role,
        representation=block.representation, domain=block.domain,
        coordinates=block.coordinates, application, default=block.default)
end

function _validate_blocks(blocks, category)
    length(unique(block.id for block in blocks)) == length(blocks) ||
        throw(ArgumentError("duplicate $category block identifiers"))
    offset = 0
    for block in blocks
        first(block.indices) == offset + 1 || throw(ArgumentError(
            "$category blocks must cover their vector in declared order without gaps or overlap"))
        offset += length(block.indices)
    end
    return nothing
end

"The required model blocks and explicit defaults for optional model parameters."
struct ModelLayout{S,U,Y,D}
    states::S
    inputs::U
    outputs::Y
    defaults::D
    function ModelLayout(states, inputs, outputs=states; defaults=NamedTuple())
        xs, us, ys = Tuple(states), Tuple(inputs), Tuple(outputs)
        _validate_blocks(xs, :state)
        _validate_blocks(us, :input)
        _validate_blocks(ys, :output)
        new{typeof(xs),typeof(us),typeof(ys),typeof(defaults)}(xs, us, ys, defaults)
    end
end

layout_blocks(layout::ModelLayout, ::Val{:state}) = layout.states
layout_blocks(layout::ModelLayout, ::Val{:input}) = layout.inputs
layout_blocks(layout::ModelLayout, category::Symbol) = layout_blocks(layout, Val(category))
layout_dimension(blocks) = sum(length(block.indices) for block in blocks; init=0)
layout_dimension(layout::ModelLayout, category::Symbol) = layout_dimension(layout_blocks(layout, category))

@inline function blockview(values::AbstractVector, block::LayoutBlock)
    return reshape(view(values, block.indices), block.storage_shape)
end

function model_layout(model::AbstractModel)
    n, m, p = state_dim(model), control_dim(model), output_dim(model)
    states = (LayoutBlock(:nominal, 1:n; role=:state),)
    inputs = m == 0 ? () : (LayoutBlock(:nominal, 1:m; role=:control),)
    outputs = p == n ? states : (LayoutBlock(:nominal, 1:p; role=:state),)
    return ModelLayout(states, inputs, outputs)
end

_immutable_static_storage(::AbstractVector) = false
_immutable_static_storage(::SVector) = true
_immutable_static_storage(values::SubArray) = _immutable_static_storage(parent(values))
_immutable_static_storage(values::ComponentArray) =
    _immutable_static_storage(ComponentArrays.getdata(values))

"""
    ComponentStorageAdapter(blocks)

Compile declared storage blocks into reusable component axes. The adapter owns
only immutable shape/index metadata, so it can bind different scalar types and
independent vectors without sharing numerical buffers. Each block is shaped by its
`storage_shape`; zero-length named blocks retain their names.
"""
struct ComponentStorageAdapter{A}
    axes::A
    dimension::Int
end

function ComponentStorageAdapter(blocks)
    declared = Tuple(blocks)
    _validate_blocks(declared, :storage)
    names = map(block -> block.id, declared)
    fields = map(declared) do block
        ComponentArrays.ViewAxis(block.indices, ComponentArrays.ShapedAxis(block.storage_shape))
    end
    axes = (ComponentArrays.Axis(NamedTuple{names}(fields)),)
    return ComponentStorageAdapter(axes, layout_dimension(declared))
end

_component_storage_data(values::AbstractVector) = values

"""
    component_storage(values, blocks)
    component_storage(values, adapter::ComponentStorageAdapter)

Bind declared component storage, sharing mutable backing vectors and copying
immutable static input. A matching mutable ComponentVector is returned unchanged.
Reuse an adapter when the declaration is fixed across evaluations.
"""
function component_storage(values::AbstractVector, adapter::ComponentStorageAdapter)
    length(values) == adapter.dimension || throw(DimensionMismatch(
        "vector length does not match declared blocks"))
    # Immutable static input has no writable, strided storage for dense kernels.
    # Ordinary vectors and views retain their exact shared backing buffer.
    if _immutable_static_storage(values)
        return ComponentArray(collect(values), adapter.axes)
    elseif values isa ComponentArray && ComponentArrays.getaxes(values) == adapter.axes
        return values
    end
    return ComponentArray(_component_storage_data(values), adapter.axes)
end
component_storage(values::AbstractVector, blocks) =
    component_storage(values, ComponentStorageAdapter(blocks))

"Bind model-declared blocks for evaluation, including instantaneous maps with dt=0."
function model_knotpoint(model::AbstractModel, x, u, t, dt)
    layout = storage_layout(model)
    return ComponentKnotPoint(component_storage(x, layout.states),
        component_storage(u, layout.inputs), t, dt)
end

function storage_blocks(values::ComponentArray; role::Symbol=:state)
    offset = 0
    blocks = LayoutBlock[]
    for id in keys(values)
        value = getproperty(values, id)
        shape = value isa Number ? () : size(value)
        count = value isa Number ? 1 : length(value)
        push!(blocks, LayoutBlock(id, offset + 1:offset + count; shape, role))
        offset += count
    end
    offset == length(values) || throw(DimensionMismatch("storage blocks do not cover vector"))
    return Tuple(blocks)
end
automatic_control_scaling(::AbstractVector) = false
automatic_control_scaling(::ComponentArray) = true

function bind_knotpoint(template::ComponentKnotPoint, data::AbstractVector;
        n::Integer=state_dim(template), m::Integer=control_dim(template),
        use_static::Bool=false)
    length(data) == n + m || throw(DimensionMismatch("flat knotpoint buffer has wrong length"))
    n == state_dim(template) && m == control_dim(template) ||
        throw(DimensionMismatch("component template dimensions do not match binding"))
    x = ComponentArray(view(data, 1:n), ComponentArrays.getaxes(state(template)))
    u = ComponentArray(view(data, n + 1:n + m), ComponentArrays.getaxes(control(template)))
    return ComponentKnotPoint(x, u, time(template), timestep(template); use_static)
end
flatten_knotpoint(z::AbstractKnotPoint) = collect(getdata(z))

"""
    storage_layout(model)

Declare the component storage used by the model's evaluation kernels. This can
aggregate semantic blocks from `model_layout(model)` without changing their
flat order or dimensions. Roles and physical meanings belong to `model_layout`.
"""
storage_layout(model::AbstractModel) = model_layout(model)
function copy_knotpoint(z::AbstractKnotPoint; use_static::Bool=false, kwargs...)
    data = flatten_knotpoint(z)
    if use_static && !(z isa ComponentKnotPoint)
        data = SVector{length(data)}(data)
    end
    return bind_knotpoint(z, data; use_static, kwargs...)
end

"""
    first_input_indices(model)

Flat input indices whose blocks declare `FirstInput()`. Maps that apply this
policy on every substep store the result at construction and override this
method, so the per-evaluation policy does not rebuild the layout.
"""
function first_input_indices(model::AbstractModel)
    indices = Int[]
    for block in model_layout(model).inputs
        block.application isa FirstInput || continue
        append!(indices, block.indices)
    end
    return indices
end
# Immutable static input keeps its static type and needs no heap copy.
function substep_control(model::AbstractModel, control::StaticArray, first::Bool)
    first && return control
    applied = control
    for index in first_input_indices(model)
        applied = StaticArrays.setindex(applied, zero(eltype(applied)), index)
    end
    return applied
end

function Base.show(io::IO, block::LayoutBlock)
    print(io, block.id, "[", block.indices, "] ", block.role, " ", block.shape,
        " ", nameof(typeof(block.representation)), " ", block.domain)
end
function Base.show(io::IO, ::MIME"text/plain", layout::ModelLayout)
    for (i, category) in enumerate((:state, :input, :output))
        i > 1 && println(io)
        print(io, category, ": ")
        join(io, layout_blocks(layout, category), "; ")
    end
end
