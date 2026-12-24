"""
    ConstraintSense

Specifies the type of the constraint, or in which convex cone it is to be enforced.
Valid subtypes are `Equality` ⟺ [`ZeroCone`](@ref) and `Inequality` ⟺
[`NegativeOrthant`](@ref).

The sense of a constraint can be queried using `sense(::AbstractConstraint)`.

The following operations are supported for these two cones:
* `Base.in(x, ::ConstraintSense)`, i.e. `x ∈ cone`
* `projection!(::ConstraintSense, px, x)`, which writes the projection of `x` onto the
  cone into `px`
"""
abstract type ConstraintSense end
abstract type Conic <: ConstraintSense end

"""
    ZeroCone

The cone whose valid set is only the origin. Equivalent to [`Equality`](@ref).
"""
struct ZeroCone <: Conic end

"""
    Equality

Equality constraints of the form ``g(x) = 0``. Equivalent to [`ZeroCone`](@ref).
"""
const Equality = ZeroCone

"""
    NegativeOrthant

Inequality constraints of the form ``h(x) \\leq 0``. Equivalent to [`Inequality`](@ref).
"""
struct NegativeOrthant <: Conic end

"""
    Inequality

Inequality constraints of the form ``h(x) \\leq 0``.  Equivalent to [`NegativeOrthant`](@ref).
"""
const Inequality = NegativeOrthant

struct PositiveOrthant <: Conic end 

projection!(::ZeroCone, px, x) = px .= 0

function projection!(::NegativeOrthant, px, x)
    @assert length(px) == length(x)
    for i in eachindex(x)
        px[i] = min(0, x[i])
    end
    return px
end

Base.in(x, ::ZeroCone) = norm(x, 1) ≈ zero(eltype(x))
Base.in(x, ::NegativeOrthant) = all(x->x<=0, x)

