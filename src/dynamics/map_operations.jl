# Generic state Jacobians of continuous dynamics and discrete maps (used by the
# Monte Carlo simulation and the EKF), and the process-noise fallback.

"""Continuous state Jacobian, or the declared discrete map's first-order generator."""
function continuous_jacobian(model::AbstractContinuousDynamics, x, u, t, dt=zero(t))
    z = model_knotpoint(model, x, u, t, dt)
    J = zeros(promote_type(eltype(x), eltype(u)), output_dim(model), state_dim(model) + control_dim(model))
    y = similar(x, output_dim(model))
    jacobian!(default_signature(model), default_diffmethod(model), model, J, y, z)
    return copy(view(J, :, 1:state_dim(model)))
end
continuous_jacobian(model::IntegratedMap, x, u, t, dt=zero(t)) =
    continuous_jacobian(model.base, x, u, t, dt)
_missing_map_jacobian(err) =
    (err isa MethodError && err.f === jacobian!) ||
    (err isa ErrorException && err.msg == "User-defined discrete dynamics Jacobian not defined.") ||
    (err isa NotImplementedError && occursin("jacobian",lowercase(err.msg)))

function _finite_difference_state_jacobian(model::AbstractDiscreteMap,x,u,t,dt)
    initial = collect(x)
    baseline, _ = _composition_step(model,initial,u,t,dt)
    derivative = zeros(eltype(baseline),length(baseline),length(initial))
    for column in eachindex(initial)
        perturbed = copy(initial)
        increment = 1e-6 * max(1.0,abs(initial[column]))
        perturbed[column] += increment
        value, _ = _composition_step(model,perturbed,u,t,dt)
        derivative[:,column] .= (value .- baseline) ./ increment
    end
    return derivative
end

"""
    discrete_state_jacobian(model, x, u, t, dt)

Evaluate the declared discrete state Jacobian. Value-only maps try the existing
ForwardAD interface, then forward differences with step `1e-6*max(1,abs(x[j]))`.
Errors from an implemented user derivative propagate to the caller.
"""
function discrete_state_jacobian(model::AbstractDiscreteMap,x,u,t,dt)
    z = model_knotpoint(model, x, u, t, dt)
    n = state_dim(model)
    J = zeros(promote_type(eltype(x),eltype(u)),output_dim(model),n + control_dim(model))
    y = similar(x,output_dim(model))
    method = default_diffmethod(model)
    try
        jacobian!(default_signature(model),method,model,J,y,z)
        return copy(view(J,:,1:n))
    catch err
        _missing_map_jacobian(err) || rethrow()
    end
    if !(method isa ForwardAD)
        try
            jacobian!(default_signature(model),ForwardAD(),model,J,y,z)
            return copy(view(J,:,1:n))
        catch err
            _missing_map_jacobian(err) || rethrow()
        end
    end
    return _finite_difference_state_jacobian(model,x,u,t,dt)
end

function continuous_jacobian(model::AbstractDiscreteMap, x, u, t, dt)
    derivative = discrete_state_jacobian(model,x,u,t,dt)
    h = max(float(dt),sqrt(eps(float(eltype(derivative)))))
    return (derivative - Matrix{eltype(derivative)}(I,size(derivative)...)) ./ h
end

