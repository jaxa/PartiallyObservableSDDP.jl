"""
    AbstractDiscreteMap

A dynamics model of the form

```math
x_{k+1} = f(x_k, u_k)
```

where ``x`` is the `n`-dimensional state vector and ``u`` is the `m`-dimensional
control vector. The following methods should be defined on any model:

    state_dim(model)
    control_dim(model)

The output dimension `output_dim` is automatically defined to be equal to the
state dimension.

## Defining the dynamics
To define the dynamics using out-of-place (returning an SVector) evaluation,
the user must define one of the following:

    discrete_dynamics(model, z::AbstractKnotPoint)
    discrete_dynamics(model, x, u, t, dt)

where `t` is the current time and `dt` is the time step between ``x_k`` and ``x_{k+1}``.

The user shouldn't assume that the inputs are static arrays, although for best
computational performance these methods should be called by passing in static arrays.

To define the dynamics using in-place evaluation, the user must define one of the following:

    discrete_dynamics!(model, xn, z::AbstractKnotPoint)
    discrete_dynamics!(model, xn, x, u, t, dt)

Either of these functions can be called by dispatching on the `FunctionSignature`
using:

    discrete_dynamics!(sig, model, xn, z::AbstractKnotPoint)

## Discretizing continuous dynamics
This type is the abstract type representing all discrete dynamics systems, whether
or not they are approximations of continuous systems. Users can choose to implement
their dynamics directly in discrete time using this interface, or can use
[`IntegratedMap`](@ref) to discretize a continuous time system.

## Simulating the dynamics
Use [`propagate_dynamics!`](@ref) to conveniently save the next state directly into
the state vector of another [`KnotPoint`](@ref).
"""
abstract type AbstractDiscreteMap <: AbstractModel end
@inline evaluate(model::AbstractDiscreteMap, z::AbstractKnotPoint) =
    discrete_dynamics(model, z::AbstractKnotPoint)
@inline evaluate!(model::AbstractDiscreteMap, xn, z::AbstractKnotPoint) =
    discrete_dynamics!(model, xn, z::AbstractKnotPoint)

"""
    discrete_dynamics(model, z::AbstractKnotPoint)
    discrete_dynamics(model, x, u, t, dt)

Evaluate the discrete time dynamics, returning the output ``x_{k+1}``. For best
performance, the output should be a `StaticArrays.SVector`. This method is called
when using the `StaticReturn` `FunctionSignature`.

Calling `evaluate` on a `AbstractDiscreteMap` model will call this function.
"""
discrete_dynamics(model::AbstractDiscreteMap, z::AbstractKnotPoint) =
    discrete_dynamics(model, state(z), control(z), time(z), timestep(z))
discrete_dynamics(model::AbstractDiscreteMap, x, u, t, dt) =
    error("Discrete dynamics not defined yet.")

"""
    discrete_dynamics!(model, xn, z::AbstractKnotPoint)
    discrete_dynamics!(model, xn, x, u, t, dt)

Evaluate the discrete time dynamics, storing the output in `xn`.
This method is called when using the `InPlace` `FunctionSignature`.

Calling `evaluate!` on a `AbstractDiscreteMap` model will call this function.
"""
discrete_dynamics!(model::AbstractDiscreteMap, xn, z::AbstractKnotPoint) =
    discrete_dynamics!(model, xn, state(z), control(z), time(z), timestep(z))
discrete_dynamics!(model::AbstractDiscreteMap, xn, x, u, t, dt) =
    error("In-place discrete dynamics not defined yet.")

"""
    discrete_dynamics!(sig, model, xn, z::AbstractKnotPoint)

Evaluate the discrete dynamics function, storing the output in `xn`, using the
`FunctionSignature` `sig` to determine which method to call.
"""
discrete_dynamics!(::InPlace, model::AbstractDiscreteMap, xn, z::AbstractKnotPoint) =
    discrete_dynamics!(model, xn, z)
discrete_dynamics!(::StaticReturn, model::AbstractDiscreteMap, xn, z::AbstractKnotPoint) =
    xn .= discrete_dynamics(model, z)

jacobian!(model::AbstractDiscreteMap, J, y, x, u, p) = jacobian!(model, J, y, x, u, p.t, p.dt)
jacobian!(model::AbstractDiscreteMap, J, y, x, u, t, dt) =
    error("User-defined discrete dynamics Jacobian not defined.")

"""
    propagate_dynamics!(sig, model, z2, z1)

Save the output of either [`discrete_dynamics`](@ref) or `discrete_dynamics!`
evaluated using `z1` into the state vector of `z2`. Useful for simulating discrete systems
forward in time.
"""
function propagate_dynamics!(
    ::InPlace,
    model::AbstractDiscreteMap,
    z2::AbstractKnotPoint,
    z1::AbstractKnotPoint,
)
    discrete_dynamics!(model, state(z2), z1)
    return nothing
end

function propagate_dynamics!(
    ::StaticReturn,
    model::AbstractDiscreteMap,
    z2::AbstractKnotPoint,
    z1::AbstractKnotPoint,
)
    setstate!(z2, discrete_dynamics(model, z1))
    return nothing
end