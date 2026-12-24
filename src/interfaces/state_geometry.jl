
"""
    StateVectorType

A trait defined on an `AbstractFunction`, describing how state vectors are composed
and how the error state, or the "difference" between two vectors, is computed.
These "error states" should be Euclidean vectors, and can have a different dimension than
the original state vectors.

The default is `EuclideanState`.

## Defining a new state vector type
A custom state vector type (e.g. `NewStateType`) defines the dimension of its error
state,

    errstate_dim(::NewStateType, fun::AbstractFunction)

and the error state between two state vectors,

    state_diff!(::NewStateType, model, dx, x, x0)

where `dx` has dimension `e = output_dim(model)` and `x` and `x0` have dimension
`n = state_dim(model)`.
"""
abstract type StateVectorType end

"""
    EuclideanState

The space of standard Euclidean vectors, where composition is element-wise addition,
and the error state is just element-wise subtraction.
"""
struct EuclideanState <: StateVectorType end

"""
    statevectortype

Queries the StateVectorType trait on a function.
"""
statevectortype(::Type{<:AbstractFunction}) = EuclideanState()
statevectortype(fun::AbstractFunction) = statevectortype(typeof(fun))

"""
    state_geometry(function)

The public state-difference and local-coordinate contract. The default returns
`statevectortype(fun)`; models may specialize `state_geometry` directly instead
of defining that trait.
"""
state_geometry(fun::AbstractFunction) = statevectortype(fun)

# Dispatch on the public state geometry contract.
"""
    errstate_dim

The length of the Euclidean error state for the given state vector type.
"""
errstate_dim(fun::AbstractFunction) = errstate_dim(state_geometry(fun), fun)

"""
    state_diff!(fun, dx, x, x0)

Calculate the error state between `x` and `x0`. The Euclidean error state `dx` should
have dimension equal to `output_dim(fun)` while `x` and `x0` should have dimension
equal to `state_dim(fun)`. For Euclidean states, this is just

```math
\\delta x = x - x_0
```
"""
state_diff!(fun::AbstractFunction, dx, x, x0) = state_diff!(state_geometry(fun), fun, dx, x, x0)

# Euclidean state vectors
errstate_dim(::EuclideanState, fun::AbstractFunction) = state_dim(fun)
state_diff!(::EuclideanState, fun::AbstractFunction, dx, x, x0) = dx .= x .- x0

