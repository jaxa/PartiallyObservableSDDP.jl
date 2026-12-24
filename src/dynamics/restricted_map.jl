
function _check_interval(first, last)
    0 <= first < last <= 1 || throw(ArgumentError("restriction requires 0 ≤ first < last ≤ 1"))
end
function restrict_transition(model::IntegratedMap, first, last)
    _check_interval(first, last)
    return deepcopy(model)
end
