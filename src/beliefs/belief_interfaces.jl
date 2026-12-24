"The covariance storage representation selected by a planning belief map."
belief_representation(::FullBeliefMap{R}) where {R} = R()

const ContinuousBeliefPropagation = Union{CovariancePropagationDynamics,StateTransitionPropagationDynamics}

function _propagation_layout(nominal, covariance)
    base = model_layout(nominal)
    nx = state_dim(nominal)
    coordinates = (state_blocks=map(block -> (id=block.id, coordinates=block.coordinates), base.states),)
    matrix = LayoutBlock(covariance ? :cov_noise : :stm, nx + 1:nx + nx^2;
        shape=(nx,nx), role=covariance ? :process_covariance : :state_transition,
        representation=covariance ? FullCovariance() : DenseStorage(),
        domain=covariance ? :symmetric_psd : :euclidean, coordinates)
    return ModelLayout((
        LayoutBlock(:nominal, 1:nx; role=:state, coordinates), matrix,
    ), base.inputs; defaults=base.defaults)
end

function _propagation_storage(nominal, covariance)
    layout = _propagation_layout(nominal, covariance)
    inputs = (LayoutBlock(:nominal, 1:control_dim(nominal); role=:control),)
    return (states=ComponentStorageAdapter(layout.states),
        inputs=ComponentStorageAdapter(inputs),
        outputs=ComponentStorageAdapter(layout.outputs))
end

function _propagation_knotpoint(model::ContinuousBeliefPropagation, z::AbstractKnotPoint)
    if model isa StateTransitionPropagationDynamics && length(state(z)) != state_dim(model)
        throw(DimensionMismatch("StateTransitionPropagationDynamics requires nominal state and first-order :stm only; second-order state-transition tensors are unsupported"))
    end
    x = component_storage(state(z), model.storage.states)
    u = component_storage(control(z), model.storage.inputs)
    z isa ComponentKnotPoint && x === state(z) && u === control(z) && return z
    return ComponentKnotPoint(x, u, time(z), timestep(z))
end

function dynamics(model::ContinuousBeliefPropagation, x, u, t)
    return dynamics(model, ComponentKnotPoint(
        component_storage(x, model.storage.states),
        component_storage(u, model.storage.inputs), t, zero(t)))
end

function Base.show(io::IO, ::MIME"text/plain", model::ContinuousBeliefPropagation)
    println(io, nameof(typeof(model)))
    print(io, "  base: ")
    show(io, MIME"text/plain"(), model.base)
    println(io)
    show(io, MIME"text/plain"(), model_layout(model))
end

_belief_has_estimated_state_covariance(::FullBeliefMap) = true

function _belief_impulse_mode(nominal)
    inputs = model_layout(nominal).inputs
    first_only = any(block -> !isempty(block.indices) && block.application isa FirstInput, inputs)
    persistent = any(block -> !isempty(block.indices) && !(block.application isa FirstInput), inputs)
    first_only && persistent && throw(ArgumentError(
        "native belief covariance feedback does not support mixing first-only impulses " *
        "with held or persistent inputs, including a time-rate control"))
    return first_only
end

function _belief_nominal_dimensions(nominal, noise)
    nx, nu, nw = dims(noise)
    state_dim(nominal) == nx || throw(DimensionMismatch(
        "nominal transition and process noise must declare the same state dimension"))
    control_dim(nominal) == nu || throw(DimensionMismatch(
        "nominal transition and process noise must declare the same input dimension"))
    return nx, nu, nw
end

function _belief_model_layout(nominal, representation, estimated_state_covariance)
    representation isa FullCovariance || throw(ArgumentError(
        "belief maps support only the FullCovariance() representation"))
    base = model_layout(nominal)
    nx = state_dim(nominal)
    nu = control_dim(nominal)
    count = nx * nx
    coordinates = (state_blocks=map(block -> (id=block.id, coordinates=block.coordinates), base.states),)
    states = LayoutBlock[
        LayoutBlock(:nominal, 1:nx; role=:state, coordinates),
        LayoutBlock(:error_covariance, nx + 1:nx + count; shape=(nx,nx),
            role=:error_covariance, representation, domain=:symmetric_psd, coordinates),
    ]
    if estimated_state_covariance
        push!(states, LayoutBlock(:estimated_state_covariance, nx + count + 1:nx + 2count;
            shape=(nx,nx), role=:estimated_state_covariance, representation,
            domain=:symmetric_psd, coordinates))
    end
    inputs = LayoutBlock[base.inputs...]
    offset = nu
    if estimated_state_covariance
        push!(inputs, LayoutBlock(:feedback_gain, offset + 1:offset + nu*nx;
            shape=(nu,nx), role=:feedback_gain, domain=:euclidean,
            coordinates=(state_blocks=coordinates.state_blocks,
                input_blocks=map(block -> (id=block.id, coordinates=block.coordinates), base.inputs))))
        offset += nu*nx
    end
    return ModelLayout(states, inputs)
end

function model_layout(model::FullBeliefMap)
    return _belief_model_layout(model.model_dyn_nominal,
        belief_representation(model), _belief_has_estimated_state_covariance(model))
end

function _belief_kernel_inputs(layout, nu)
    # Native covariance kernels use one contiguous nominal-control matrix.
    # The public layout retains its individual physical input policies.
    nominal = LayoutBlock(:nominal, 1:nu; role=:control)
    tail = Tuple(block for block in layout.inputs if first(block.indices) > nu)
    return (nominal, tail...)
end

"Scalar-independent storage metadata, prepared once without retaining numeric buffers."
struct _BeliefStorage{X,U,Y,P}
    states::X
    inputs::U
    outputs::Y
    persistent_inputs::P
end

function _belief_storage(nominal, representation, estimated_state_covariance)
    layout = _belief_model_layout(nominal, representation, estimated_state_covariance)
    persistent = Tuple(index for block in model_layout(nominal).inputs
        if !(block.application isa FirstInput) for index in block.indices)
    return _BeliefStorage(ComponentStorageAdapter(layout.states),
        ComponentStorageAdapter(_belief_kernel_inputs(layout, control_dim(nominal))),
        ComponentStorageAdapter(layout.outputs), persistent)
end

function _belief_knotpoint(model, z::AbstractKnotPoint{Nx,Nu}) where {Nx,Nu}
    storage = model.storage
    x = component_storage(state(z), storage.states)
    u = component_storage(control(z), storage.inputs)
    z isa ComponentKnotPoint && x === state(z) && u === control(z) && return z
    # Static dimensions of `z` keep the knot type inferable (the dimensions of
    # the plain constructor come from the lengths at run time, and an abstract
    # knot type makes every call of the belief kernels a runtime dispatch).
    Nx isa Int && Nu isa Int && return ComponentKnotPoint{Nx,Nu}(x, u, time(z), timestep(z))
    return ComponentKnotPoint(x, u, time(z), timestep(z))
end

function _belief_output_storage(model, output::AbstractVector)
    return component_storage(output, model.storage.outputs)
end

function _belief_output_aliases_input(output::ComponentArray, z::ComponentKnotPoint)
    data = ComponentArrays.getdata(output)
    return Base.mightalias(data, ComponentArrays.getdata(state(z))) ||
        Base.mightalias(data, ComponentArrays.getdata(control(z)))
end

function jacobian!(sig::FunctionSignature, diff::DiffMethod,
        model::FullBeliefMap, J, y, z::AbstractKnotPoint)
    return jacobian!(model, J, y, _belief_knotpoint(model, z))
end

# Resolve the intersection with the generic UserDefined AbstractFunction method.
# DDP uses this dispatch through DynamicsExpansion for first-order belief models.
function jacobian!(sig::FunctionSignature, diff::UserDefined,
        model::FullBeliefMap, J, y, z::AbstractKnotPoint)
    return jacobian!(model, J, y, _belief_knotpoint(model, z))
end

function Base.show(io::IO, ::MIME"text/plain", model::FullBeliefMap)
    print(io, "FullBeliefMap")
    println(io, " (", nameof(typeof(belief_representation(model))), ")")
    print(io, "  nominal: ")
    show(io, MIME"text/plain"(), model.model_dyn_nominal)
    println(io, "\n  observation substeps: ", collect(model.model_dyn_cov.obs_schedule.dts))
    print(io, "  ")
    show(io, MIME"text/plain"(), model_layout(model))
end
