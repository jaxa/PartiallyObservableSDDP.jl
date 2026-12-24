"""
    AbstractConstraint <: AbstractFunction

Abstract vector-valued constraint for a trajectory optimization problem.
Defined using the `AbstractFunction` interface, which
allows for a flexible API for using in-place or out-of-place evaluation,
multiple methods for evaluating Jacobians, etc.

The "sense" of a constraint is specified by defining the [`ConstraintSense`](@ref)
trait on the type, accessed via `sense`, which defines
whether the constraint is an equality or an inequality constraint.

Interface:
Any constraint must implement the following interface:
```julia
n = state_dim(::MyCon)
m = control_dim(::MyCon)
p = output_dim(::MyCon)
sense(::MyCon)::ConstraintSense
c = evaluate(::MyCon, x, u)
evaluate!(::MyCon, c, x, u)
```

## Constraint Types

All constraints are categorized into the following type tree:
```text
              AbstractConstraint
               ↙              ↘
TerminalConstraint        StageConstraint
```

A `TerminalConstraint` is a function of the state only, and a `StageConstraint` is a
function of the state and control.

The state and control dimensions (where applicable) can be queried using
`state_dim(::AbstractConstraint)` and `control_dim(::AbstractConstraint)`.
The dimensions of a constraint can be verified using [`check_dims`](@ref).

The width of the Jacobian is `input_dim(con)`, set by the `functioninputs` trait of the
constraint: `StateOnly` for a `TerminalConstraint`, `StateControl` for a `StageConstraint`,
or `ControlOnly` for a constraint that defines it. The Jacobian can be generated
automatically by marking the constraint type with [`@autodiff`](@ref).

## Evaluation
All constraints can be evaluated by using one of these methods using a
`KnotPoint`:

    evaluate(::MyCon, z::AbstractKnotPoint)
    evaluate!(::MyCon, c, z::AbstractKnotPoint)

Alternatively, a `StageConstraint` can be evaluated using

    evaluate(::MyCon, x, u)
    evaluate!(::MyCon, c, x, u)

a `TerminalConstraint` (`StateOnly` inputs) can be evaluated using

    evaluate(::MyCon, x)
    evaluate!(::MyCon, c, x)

and a constraint with `ControlOnly` inputs can be evaluated using

    evaluate(::MyCon, u)
    evaluate!(::MyCon, c, u)

## Jacobian Evaluation
The Jacobian for all types of constraints can be evaluated using

    jacobian!(::FunctionSignature, ::DiffMethod, ::MyCon, J, c, z)

where `z` is an `AbstractKnotPoint`. To define custom Jacobians, one of the following
methods must be defined:

    jacobian!(::MyCon, J, c, z)     # All constraints
    jacobian!(::MyCon, J, c, x, u)  # StateControl inputs (StageConstraint)
    jacobian!(::MyCon, J, c, x)     # StateOnly inputs (TerminalConstraint)
    jacobian!(::MyCon, J, c, u)     # ControlOnly inputs

The most specific methods are preferred over those that accept only an `AbstractKnotPoint`.
"""
abstract type AbstractConstraint <: AbstractFunction end

"Only a function of states at a single knotpoint"
abstract type TerminalConstraint <: AbstractConstraint end
functioninputs(::TerminalConstraint) = StateOnly()

"Only a function of states and controls at a single knotpoint"
abstract type StageConstraint <: AbstractConstraint end
functioninputs(::StageConstraint) = StateControl()

"""
    is_bound(constraints)

Returns true if the constraint can be represented as either

```math
    x_\\text{min} \\leq x \\leq x_\\text{max}
```
or
```math
    u_\\text{min} \\leq u \\leq u_\\text{max}
```
i.e. simple bound constraints on the states and controls.
"""
@inline is_bound(con::AbstractConstraint) = false

"""
    check_dims(con, n, m)

Check whether the constraint is consistent with the specified state and control dimensions.
"""
@inline check_dims(con::TerminalConstraint, n, m) = state_dim(con) == n
@inline check_dims(con::AbstractConstraint, n, m) =
    state_dim(con) == n && control_dim(con) == m

############################################################################################
# 								EVALUATION METHODS 										   #
############################################################################################

"""
    evaluate_constraints!(sig, con, vals, Z, inds)

Evaluate the constraint `con` using the `sig` `FunctionSignature` for the time steps in
`inds` along trajectory `Z`, storing the output in `vals`.

The `vals` argument should be a vector with the same length as `inds`, where each element
is a mutable vector of length `output_dim(con)`.
"""
@generated function evaluate_constraints!(
    sig::StaticReturn,
    con::AbstractConstraint,
    vals::Vector{V},
    Z::SampledTrajectory,
    inds = 1:length(Z)
) where V
    op = V <: SVector ? :(=) : :(.=)
    quote
        for (i, k) in enumerate(inds)
            $(Expr(op, :(vals[i]), :(evaluate(con, Z[k]))))
        end
    end
end

function evaluate_constraints!(
    sig::InPlace,
    con::AbstractConstraint,
    vals::Vector{<:AbstractVector},
    Z::SampledTrajectory,
    inds = 1:length(Z)
)
    for (i, k) in enumerate(inds)
        evaluate!(con, vals[i], Z[k])
    end
end

"""
    constraint_jacobians!(sig, diffmethod, con, jac_c, c, Z, inds)

Evaluate the Jacobian of the constraint `con` using the `sig` `FunctionSignature` and the
`diffmethod` `DiffMethod` for the time steps in `inds` along trajectory `Z`, storing the
output in `jac_c`.

The `jac_c` and `c` arguments should have the same length as `inds`. Each element of
`jac_c` is an `output_dim(con) × input_dim(con)` matrix, and each element of `c` is a
mutable vector of length `output_dim(con)` passed to `jacobian!` with it.
"""
function constraint_jacobians!(
    sig::FunctionSignature,
    dif::DiffMethod,
    con::AbstractConstraint,
    jac_c::VecOrMat{<:AbstractMatrix},
    c::VecOrMat{<:AbstractVector},
    Z::SampledTrajectory,
    inds = 1:length(Z)
)
    for (i, k) in enumerate(inds)
        jacobian!(sig, dif, con, jac_c[i], c[i], Z[k])
    end
end

"""
    constraint_jacobian_derivatives!(sig, diffmethod, con, H, lambda, c, Z, inds)

Evaluate the Jacobian of the Jacobian-vector product `∇c(z)ᵀ lambda` of the constraint
`con` for the time steps in `inds` along trajectory `Z` by calling
`jacobian_derivative!(con, H[i], lambda[i], c[i], Z[k])` for the `i`th time step `k`.

The `H`, `lambda` and `c` arguments should have the same length as `inds`. Each element of
`H` is a `w × w` matrix, where `w = input_dim(con)`.
"""
function constraint_jacobian_derivatives!(
    sig::FunctionSignature,
    dif::DiffMethod,
    con::AbstractConstraint,
    H::VecOrMat{<:AbstractMatrix},
    lambda::VecOrMat{<:AbstractVector},
    c::VecOrMat{<:AbstractVector},
    Z::SampledTrajectory,
    inds = 1:length(Z)
)
    for (i, k) in enumerate(inds)
        jacobian_derivative!(con, H[i], lambda[i], c[i], Z[k])
    end
end

