abstract type AbstractObservation <: AbstractModel end
abstract type AbstractObservationNoise <: AbstractModel end
functioninputs(fun::AbstractObservation) = StateOnly()
functioninputs(fun::AbstractObservationNoise) = StateOnly()
dims(fun::AbstractObservation) = (state_dim(fun), output_dim(fun))
dims(fun::AbstractObservationNoise) = (state_dim(fun), output_dim(fun))
function dims(models::Vector{AbstractObservation})
    Nxs = [dims(model)[1] for model in models]

    if !isempty(Nxs) && all(nx -> nx == Nxs[1], Nxs)
        Nx = Nxs[1]
    else
        error("All models must have the same Nx dimension")
    end

    Ny = sum(model -> dims(model)[2], models)
    return Nx, Ny
end
function dims(models::Vector{AbstractObservationNoise})
    Nxs = [dims(model)[1] for model in models]

    if !isempty(Nxs) && all(nx -> nx == Nxs[1], Nxs)
        Nx = Nxs[1]
    else
        error("All models must have the same Nx dimension")
    end

    Ny = sum(model -> dims(model)[2], models)
    return Nx, Ny
end


# ============================================================================
# Observations
# ============================================================================
"""
    observation(model, z::AbstractKnotPoint)
    evaluate(model, x, t)
    evaluate(model, x)
    observation!(model, y, z::AbstractKnotPoint)
    evaluate!(model, y, x, t)
    evaluate!(model, y, x)
"""
@inline observation(model::AbstractObservation, z::AbstractKnotPoint) =
    evaluate(model, state(z), time(z))
@inline evaluate(model::AbstractObservation, x, t) = evaluate(model, x)
@inline observation!(model::AbstractObservation, y, z::AbstractKnotPoint) =
    evaluate!(model, y, state(z), time(z))
@inline evaluate!(model::AbstractObservation, y, x, t) = evaluate!(model, y, x)
@inline observation!(::StaticReturn, model::AbstractObservation, y, z::AbstractKnotPoint) =
    y .= observation(model, z)
@inline observation!(::InPlace, model::AbstractObservation, y, z::AbstractKnotPoint) =
    observation!(model, y, z)
@inline evaluate(model::AbstractObservation, x, p::NamedTuple) =
    evaluate(model, x, p.t)
@inline evaluate!(model::AbstractObservation, y, x, p::NamedTuple) =
    evaluate!(model, y, x, p.t)

@inline observation(models::Vector{<:AbstractObservation}, z::AbstractKnotPoint) =
    vcat([evaluate(model, state(z), time(z)) for model in models]...)
@inline observation!(models::Vector{<:AbstractObservation}, y, z::AbstractKnotPoint) =
    y .= observation(models, z)
@inline evaluate(models::Vector{<:AbstractObservation}, x, t) =
    vcat([evaluate(model, x, t) for model in models]...)
@inline evaluate!(models::Vector{<:AbstractObservation}, y, x, t) =
    y .= evaluate(models, x, t)
@inline evaluate(models::Vector{<:AbstractObservation}, x) =
    vcat([evaluate(model, x) for model in models]...)
@inline evaluate!(models::Vector{<:AbstractObservation}, y, x) =
    y .= vcat([evaluate(model, x) for model in models]...)
# with signature
@inline observation!(::StaticReturn, models::Vector{<:AbstractObservation}, y, z::AbstractKnotPoint) =
    observation!(models, y, z)
@inline observation!(::InPlace, models::Vector{<:AbstractObservation}, y, z::AbstractKnotPoint) =
    observation!(models, y, z)
# evaluate function
@inline evaluate(models::Vector{<:AbstractObservation}, x, p::NamedTuple) =
    evaluate(models, x, p.t)
@inline evaluate!(models::Vector{<:AbstractObservation}, y, x, p::NamedTuple) =
    evaluate!(models, y, x, p.t)

# ============================================================================
# Observation noise
# ============================================================================

# Single noise model -> direct covariance
@inline observation_noise(model::AbstractObservationNoise, z::AbstractKnotPoint) =
    evaluate(model, state(z), time(z))
@inline evaluate(model::AbstractObservationNoise, x, t) =
    evaluate(model, x)
@inline observation_noise!(model::AbstractObservationNoise, R, z::AbstractKnotPoint) =
    evaluate!(model, R, state(z), time(z))
@inline observation_noise!(model::AbstractObservationNoise, R, x, t) =
    evaluate!(model, R, x)
@inline observation_noise!(::StaticReturn, model::AbstractObservationNoise, R, z::AbstractKnotPoint) =
    observation_noise!(model, R, z)
@inline observation_noise!(::InPlace, model::AbstractObservationNoise, R, z::AbstractKnotPoint) =
    R .= observation_noise!(model, z)
@inline evaluate(model::AbstractObservationNoise, x, p::NamedTuple) =
    evaluate(model, x, p.t)
@inline evaluate!(model::AbstractObservationNoise, R, x, p::NamedTuple) =
    evaluate!(model, R, x, p.t)
@inline evaluate!(model::AbstractObservationNoise, R, x, t) =
    evaluate!(model, R, x)

# Helper: build block-diagonal matrix
@inline function _blockdiag(Rs::Vector{<:AbstractMatrix})
    total = sum(size(R,1) for R in Rs)
    M = zeros(eltype(Rs[1]), total, total)
    idx = 1
    for R in Rs
        n = size(R,1)
        M[idx:idx+n-1, idx:idx+n-1] .= R
        idx += n
    end
    return M
end

# Evaluate block-diagonal covariance: accepts (models, z), (models, x, t), or (models, x)
@inline observation_noise(models::Vector{<:AbstractObservationNoise}, z::AbstractKnotPoint) =
    evaluate(models, state(z), time(z))
@inline evaluate(models::Vector{<:AbstractObservationNoise}, args::Vararg) =
    _blockdiag([evaluate(model, args...) for model in models])

# In-place version
@inline observation_noise!(models::Vector{<:AbstractObservationNoise}, Rbd, z::AbstractKnotPoint) =
    evaluate!(models, Rbd, state(z), time(z))
@inline evaluate!(models::Vector{<:AbstractObservationNoise}, Rbd, args::Vararg) =
    (Rbd .= evaluate(models, args...))

# ============================================================================
# Jacobians for vector of observation models
# ============================================================================

@inline jacobian!(::FunctionSignature, ::UserDefined, models::Vector{<:AbstractObservation}, J, y, z::AbstractKnotPoint) =
    jacobian!(models, J, y, state(z), time(z))

@inline jacobian_derivative!(::FunctionSignature, ::UserDefined, models::Vector{<:AbstractObservation}, H, y, z::AbstractKnotPoint) =
    jacobian_derivative!(models, H, y, state(z), time(z))

# ============================================================================
# Jacobians for vector of noise models
# ============================================================================

@inline jacobian!(::FunctionSignature, ::UserDefined, models::Vector{<:AbstractObservationNoise}, J, R, z::AbstractKnotPoint) =
    jacobian!(models, J, R, state(z), time(z))

@inline jacobian_derivative!(::FunctionSignature, ::UserDefined, models::Vector{<:AbstractObservationNoise}, H, R, z::AbstractKnotPoint) =
    jacobian_derivative!(models, H, R, state(z), time(z))
