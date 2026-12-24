# These fixed-step rules contain only temporary numerical storage. Rebuilding
# avoids traversing AD/finite-difference object graphs and stale dual buffers.
# Adaptive and custom integrators retain the general deepcopy fallback.
function copy_model(model::IntegratedMap{L,Q},
        ::ModelCopyContext) where {L,Q<:Union{Euler,RK3,RK4}}
    return IntegratedMap(deepcopy(model.base), Q(state_dim(model), control_dim(model)))
end
function copy_model(model::ImpulseThenIntegrateMap{L,Q},
        ::ModelCopyContext) where {L,Q<:Union{Euler,RK3,RK4}}
    return ImpulseThenIntegrateMap(deepcopy(model.base), Q(state_dim(model), control_dim(model)))
end
