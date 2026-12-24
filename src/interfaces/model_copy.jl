"""
Construction context for one batch. Populate it sequentially; evaluate the
prepared models concurrently. Create a new context for each problem or solver.
"""
struct ModelCopyContext
    share_workspaces::Bool
    workspaces::Dict{Any,Any}
    derivative_order::Union{Nothing,Int}
end
function ModelCopyContext(; share_workspaces::Bool=true, derivative_order::Union{Nothing,Int}=nothing)
    derivative_order in (nothing, 1, 2) || throw(ArgumentError("derivative_order must be nothing, 1 or 2"))
    return ModelCopyContext(share_workspaces, Dict{Any,Any}(), derivative_order)
end

"""
    copy_model(model, context::ModelCopyContext)
    copy_model(model)

Prepare an independently owned model for evaluation. Providers may rebuild
temporary derivative workspaces instead of copying their previous contents.
Model parameters and results retained between evaluations remain private.
Unknown models use `deepcopy`. The one-model form never shares workspaces.
"""
copy_model(model, context::ModelCopyContext) = deepcopy(model)

"""
    copy_models(models; share_workspaces=true, derivative_order=nothing)

Prepare a batch of stage models. Compatible temporary buffers may be leased
within this batch, with exclusive ownership during each evaluation. Concurrent
or nested evaluations receive distinct buffers. Retained results are private;
separate calls to `copy_models` never share mutable workspaces.
`derivative_order` requests fresh storage of order 1 or 2 from planning belief
maps, including those inside supported wrappers. Other models are unchanged.
The default preserves the source storage order; the source is never modified.
"""
function copy_models(models; share_workspaces::Bool=true, derivative_order::Union{Nothing,Int}=nothing)
    context = ModelCopyContext(; share_workspaces, derivative_order)
    return map(model -> copy_model(model, context), models)
end
