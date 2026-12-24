"""
    ComposedMap(models, durations)

Compose maps in order across an optimization interval. The positive total of
`durations` defines relative substep lengths; evaluation uses the supplied knot's
time and timestep. Input application is declared separately for every block.
Child models are prepared with `copy_model`. Retained results are
private; compatible temporary covariance buffers may be exclusively leased.
Composition scratch is leased per evaluation from a lock-guarded pool keyed by
scalar type, so concurrent or nested evaluations (under any task scheduling)
receive distinct buffers. Concurrent evaluation of arbitrary mutable child
models still requires independent composed-map copies.
"""
struct ComposedMap{M,W,L,A,P,G} <: AbstractDiscreteMap
    models::M
    dimensions::Vector{NTuple{3,Int}}
    weights::W
    layout::L
    adapters::A
    input_masks::P
    input_groups::G
    workspaces::Dict{Tuple{Type,Type,Type},Vector{Any}}
    guard::ReentrantLock
    function ComposedMap(models, durations; copy_context=ModelCopyContext())
        isempty(models) && throw(ArgumentError("a composed map needs at least one map"))
        length(models) == length(durations) || throw(DimensionMismatch(
            "every map must have one substep duration"))
        all(model -> model isa AbstractDiscreteMap, models) ||
            throw(ArgumentError("composition requires discrete maps"))
        all(value -> isfinite(value) && value >= zero(value), durations) ||
            throw(ArgumentError("substep durations must be finite and nonnegative"))
        total = sum(durations)
        total > zero(total) || throw(ArgumentError("substep durations must have positive total"))
        children = map(model -> copy_model(model, copy_context), collect(models))
        layouts = map(validate_model_layout, children)
        for index in eachindex(children)
            controls = layouts[index].inputs
            reference = layouts[1].inputs
            length(controls) == length(reference) &&
                all(pair -> pair[1].id === pair[2].id && compatible_blocks(pair...),
                    zip(controls, reference)) ||
                throw(ArgumentError("composed maps require matching physical input blocks"))
            if index > firstindex(children)
                outputs = layouts[index - 1].outputs
                states = layouts[index].states
                length(outputs) == length(states) &&
                    all(pair -> compatible_blocks(pair...), zip(outputs, states)) ||
                    throw(ArgumentError("adjacent map output/state layouts are incompatible"))
            end
        end
        dimensions = NTuple{3,Int}[(state_dim(child), control_dim(child), output_dim(child))
            for child in children]
        weights = collect(durations ./ total)
        layout = ModelLayout(layouts[1].states, layouts[1].inputs,
            layouts[end].outputs; defaults=layouts[1].defaults)
        adapters = Tuple(map(children) do child
            storage = storage_layout(child)
            (state=ComponentStorageAdapter(storage.states),
                control=ComponentStorageAdapter(storage.inputs))
        end)
        masks = map(eachindex(children)) do index
            suppressed = Int[]
            if index != firstindex(children)
                for block in layouts[index].inputs
                    block.application isa FirstInput || continue
                    append!(suppressed, block.indices)
                end
            end
            suppressed
        end
        input_masks = unique(masks)
        input_groups = map(mask -> something(findfirst(==(mask), input_masks)), masks)
        workspaces = Dict{Tuple{Type,Type,Type},Vector{Any}}()
        new{typeof(children),typeof(weights),typeof(layout),typeof(adapters),
            typeof(input_masks),typeof(input_groups)}(
            children, dimensions, weights, layout, adapters, input_masks, input_groups,
            workspaces, ReentrantLock())
    end
end

output_dim(model::ComposedMap) = last(model.dimensions)[3]

for Method in (DiffMethod, UserDefined)
    @eval begin
        function jacobian!(::FunctionSignature, diff::$Method, model::ComposedMap,
                J, output, z::AbstractKnotPoint)
            return _composition_expansion!(diff, model, nothing, J, output, z)
        end
        function jacobian_and_derivative!(::FunctionSignature, diff::$Method, model::ComposedMap,
                H, J, output, z::AbstractKnotPoint)
            return _composition_expansion!(diff, model, H, J, output, z)
        end
        function jacobian_derivative!(::FunctionSignature, diff::$Method, model::ComposedMap,
                H, output, z::AbstractKnotPoint)
            return _composition_expansion!(diff, model, H, nothing, output, z)
        end
    end
end

function model_layout(model::IntegratedMap)
    return model_layout(model.base)
end
storage_layout(model::IntegratedMap) = storage_layout(model.base)
function model_layout(model::ImpulseThenIntegrateMap)
    layout = model_layout(model.base)
    inputs = map(layout.inputs) do block
        block.application isa PersistentInput ? block :
            with_application(block, FirstInput())
    end
    return ModelLayout(layout.states, inputs, layout.outputs; defaults=layout.defaults)
end
