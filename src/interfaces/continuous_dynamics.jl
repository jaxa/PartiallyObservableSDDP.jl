## Dynamics
abstract type AbstractModel <: AbstractFunction end
output_dim(model::AbstractModel) = state_dim(model)

"""
    AbstractContinuousDynamics

Supertype of dynamics models ẋ = f(x, u, t), with an `n`-dimensional state `x`
and an `m`-dimensional control `u`. Define

    dynamics(model, x, u, t)    # returns ẋ
    state_dim(model), control_dim(model)   # n, m

and mark the struct with [`@autodiff`](@ref), which generates the derivatives.
Time-invariant dynamics may define `dynamics(model, x, u)` instead. With
`sig=InPlace()`, define `dynamics!(model, ẋ, x, u, t)` as well; with
`maneuvertype=IMPULSIVE`, also define `impulsive_dynamics(model, x, u, t)`.
"""
abstract type AbstractContinuousDynamics <: AbstractModel end
@enum ManeuverType begin
    CONTINUOUS
    IMPULSIVE
    ANALYTICAL
end
abstract type AbstractProcessNoise <: AbstractModel end

"""
    dynamics(model, x, u, t)
    dynamics(model, x, u)

Return the time derivative ẋ of the state. Define one of these methods for your
[`AbstractContinuousDynamics`](@ref); the second is for time-invariant
dynamics. Return an `SVector` for the best performance, and do not assume that
the inputs are static arrays or that they can be modified. This method is used
with the default signature, [`StaticReturn`](@ref).
"""
@inline dynamics(model::AbstractContinuousDynamics, z::AbstractKnotPoint) =
    dynamics(model, state(z), control(z), time(z))
@inline dynamics(model::AbstractContinuousDynamics, x, u, t) = dynamics(model, x, u)

# Parameter-aware hook. Models that depend on extra parameters can specialize this
# five-argument method; by default it ignores `parameters` and calls
# `dynamics(model, x, u, t)`.
@inline dynamics(model::AbstractContinuousDynamics, x, u, t, parameters::NamedTuple) =
    dynamics(model, x, u, t)

@inline impulsive_dynamics(model::AbstractContinuousDynamics, z::AbstractKnotPoint) =
    impulsive_dynamics(model, state(z), control(z), time(z))
@inline impulsive_dynamics(model::AbstractContinuousDynamics, x, u, t) = impulsive_dynamics(model, x, u)

"""
    dynamics!(model, xdot, x, u, t)
    dynamics!(model, xdot, x, u)

In-place form of [`dynamics`](@ref): store ẋ in `xdot`. It is used with the
signature [`InPlace`](@ref).
"""
@inline dynamics!(model::AbstractContinuousDynamics, xdot, z::AbstractKnotPoint) =
    dynamics!(model, xdot, state(z), control(z), time(z))
@inline dynamics!(model::AbstractContinuousDynamics, x_dot, x, u, t) = dynamics!(model, x_dot, x, u)
@inline dynamics!(model::AbstractContinuousDynamics, xdot, x, u, t, parameters::NamedTuple) =
    dynamics!(model, xdot, x, u, t)

@inline impulsive_dynamics!(model::AbstractContinuousDynamics, xi, z::AbstractKnotPoint) =
    impulsive_dynamics!(model, xi, state(z), control(z), time(z))

# Evaluate the dynamics into `xdot` with the method the signature selects.
dynamics!(::InPlace, model::AbstractContinuousDynamics, xdot, z::AbstractKnotPoint) =
    dynamics!(model, xdot, z)
dynamics!(::StaticReturn, model::AbstractContinuousDynamics, xdot, z::AbstractKnotPoint) =
    xdot .= dynamics(model, z)

impulsive_dynamics!(::InPlace, model::AbstractContinuousDynamics, xi, z::AbstractKnotPoint) =
    impulsive_dynamics!(model, xi, z)
impulsive_dynamics!(::StaticReturn, model::AbstractContinuousDynamics, xi, z::AbstractKnotPoint) =
    xi .= impulsive_dynamics(model, z)

@inline evaluate(model::AbstractContinuousDynamics, x, u, p) =
    dynamics(model, x, u, p.t)
@inline evaluate!(model::AbstractContinuousDynamics, x_dot, x, u, p) =
    dynamics!(model, x_dot, x, u, p.t)

@inline jacobian!(::FunctionSignature, ::UserDefined, model::AbstractContinuousDynamics, J, x_dot, z::AbstractKnotPoint) =
    jacobian!(model, J, x_dot, state(z), control(z), time(z))

@inline evaluate(model::AbstractContinuousDynamics, x, u, t::Real) =
    dynamics(model, x, u, t)
@inline evaluate!(model::AbstractContinuousDynamics, y, x, u, t::Real) =
    dynamics!(model, y, x, u, t)

function _evaluate_vector(fun::AbstractFunction, x, u, t)
    try
        return collect(evaluate(fun, x, u, t))
    catch err
        (err isa MethodError || err isa NotImplementedError) || rethrow()
        T = promote_type(eltype(x), eltype(u), typeof(t))
        y = zeros(T, output_dim(fun))
        evaluate!(fun, y, x, u, t)
        return y
    end
end

function jacobian_x!(fun::AbstractFunction, Jx, x, u, t)
    n = state_dim(fun)
    m = control_dim(fun)
    p = output_dim(fun)
    J = zeros(eltype(Jx), p, n + m)
    y = zeros(eltype(Jx), p)
    try
        jacobian!(fun, J, y, x, u, t)
        Jx .= @view J[:, 1:n]
        return nothing
    catch err
        (err isa MethodError || err isa NotImplementedError) || rethrow()
    end

    try
        Jx .= ForwardDiff.jacobian(xv -> _evaluate_vector(fun, xv, u, t), x)
    catch err
        fd! = (out, xv) -> (out .= _evaluate_vector(fun, xv, u, t))
        FiniteDiff.finite_difference_jacobian!(Jx, fd!, x)
    end
    return nothing
end

function jacobian_u!(fun::AbstractFunction, Ju, x, u, t)
    n = state_dim(fun)
    m = control_dim(fun)
    p = output_dim(fun)
    J = zeros(eltype(Ju), p, n + m)
    y = zeros(eltype(Ju), p)
    try
        jacobian!(fun, J, y, x, u, t)
        Ju .= @view J[:, n+1:n+m]
        return nothing
    catch err
        (err isa MethodError || err isa NotImplementedError) || rethrow()
    end

    try
        Ju .= ForwardDiff.jacobian(uv -> _evaluate_vector(fun, x, uv, t), u)
    catch err
        fd! = (out, uv) -> (out .= _evaluate_vector(fun, x, uv, t))
        FiniteDiff.finite_difference_jacobian!(Ju, fd!, u)
    end
    return nothing
end

function jacobian_t!(fun::AbstractFunction, Jt, x, u, t)
    try
        Jt .= ForwardDiff.jacobian(tt -> _evaluate_vector(fun, x, u, only(tt)), [t])
    catch err
        h = cbrt(eps(float(real(t)))) * max(one(float(real(t))), abs(float(real(t))))
        yp = _evaluate_vector(fun, x, u, t + h)
        ym = _evaluate_vector(fun, x, u, t - h)
        Jt[:, 1] .= (yp .- ym) ./ (2h)
    end
    return nothing
end

@inline jacobian!(::FunctionSignature, ::UserDefined, model::AbstractProcessNoise, J, y, z) =
    jacobian!(model, J, y, state(z), time(z))
