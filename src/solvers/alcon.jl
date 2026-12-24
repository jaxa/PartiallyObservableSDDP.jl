"""
    ALConstraint

A constraint on the optimization problem, which only applies to a single
knot point. Stores all of the data needed to evaluate the constraint,
as well as the Augmented Lagrangian penalty cost and its derivatives.
The default Augmented Lagrangian cost has the following form:

```math
\\frac{1}{2} \\left( || \\Pi_K(\\lambda - I_\\mu c(x) ) ||^2 - || \\lambda ||^2 \\right)
```

for a constraint in cone ``K``. To use the traditional form for equality and
inequality constraints, set `opts.use_conic_cost = false` (default).

This type also provides methods for applying the dual and penalty updates.

## Constructor
A new `ALConstraint` is created using

    ALConstraint{T}(n, m, con, inds; [sig, diffmethod, kwargs...])

with arguments:
- `n` the size of the state vector
- `m` the size of the control vector
- `con` a `StageConstraint`
- `inds` the knot point indices at which the constraint is applied
- `kwargs` keyword arguments passed to the constructor of the [`ConstraintOptions`](@ref).

## Methods
The following methods can be used with an `ALConstraint` object:
- [`evaluate_constraint!(alcon, Z)`](@ref)
- [`constraint_jacobian!(alcon, Z)`](@ref)
- [`alcost(alcon, Z)`](@ref)
- [`algrad!(alcon, Z)`](@ref)
- [`alhess!(alcon, Z)`](@ref)
- [`dualupdate!(alcon)`](@ref)
- [`penaltyupdate!(alcon)`](@ref)
- [`normviolation!(alcon)`](@ref)
- [`max_violation(alcon)`](@ref)
- [`max_penalty(alcon)`](@ref)
- [`reset_duals!(alcon)`](@ref)
- [`reset_penalties!(alcon)`](@ref)
"""
struct ALConstraint{T, C<:AbstractConstraint, R<:SampledTrajectory}
    nx::Vector{Int}  # state dimension
    nu::Vector{Int}  # control dimension
    con::C
    sig::FunctionSignature
    diffmethod::DiffMethod
    inds::Vector{Int}              # knot point indices for constraint
    vals::Vector{Vector{T}}        # constraint values
    jac::Vector{Matrix{T}}         # constraint Jacobian
    jac_scaled::Vector{Matrix{T}}  # penalty-scaled constraint Jacobian
    jacobian_derivative::Vector{Array{T,3}}      # Second-order Jacobian
    lambda::Vector{Vector{T}}           # dual variables
    mu::Vector{Vector{T}}           # penalties
    muinv::Vector{Vector{T}}        # inverted penalties
    lambdabar::Vector{Vector{T}}        # approximate dual variable
    lambdaproj::Vector{Vector{T}}       # projected dual variables
    lambdascaled::Vector{Vector{T}}     # scaled projected dual variables
    viol::Vector{Vector{T}}        # constraint violations
    c_max::Vector{T}

    projection_jacobian::Vector{Matrix{T}}   # Jacobian of projection
    projection_jacobian_scaled::Vector{Matrix{T}}
    projection_hessian::Vector{Matrix{T}}  # Second-order derivative of projection
    cost::Vector{T}            # (N,) vector of costs (aliased to the one in ALObjective)
    grad::Vector{Vector{T}}    # gradient of Augmented Lagrangian
    hess::Vector{Matrix{T}}    # Hessian of Augmented Lagrangian
    tmp_jac::Matrix{T}
    tmp_cmu::Vector{T}

    # References to the trajectory and the cost expansion. The trajectory is
    # stored in a one-element vector so that it can be replaced without
    # allocating.
    Z::Vector{R}
    E::CostExpansion{T}

    opts::ConstraintOptions{T}
    function ALConstraint{T}(Z::R, con::AbstractConstraint,
                             inds::AbstractVector{<:Integer},
                             costs::Vector{T},
                             E=CostExpansion{T}(dims(Z)[1:2]...);
			                 sig::FunctionSignature=StaticReturn(),
                             diffmethod::DiffMethod=UserDefined(),
                             opts::ConstraintOptions{T}=ConstraintOptions(),
                             kwargs...
    ) where {T,R<:SampledTrajectory}
        nx,nu = dims(Z)
        p = output_dim(con)
        P = length(inds)
        w = input_dim(con)
        nz = nx + nu

        vals = [zeros(T, p) for k in inds]
        jac = [zeros(T, p, w) for k in inds]
        jac_scaled = [zeros(T, p, w) for k in inds]
        # The generic conic AL uses Gauss-Newton curvature and needs no
        # constraint Hessians, so none are stored for it; switching to the
        # traditional form later allocates them on demand.
        jacobian_derivative = [(opts.use_conic_cost || !(sense(con) isa Union{Equality,Inequality})) ?
            zeros(T, 0, 0, 0) : zeros(T, p, w, w) for k in inds]
        lambda = [zeros(T, p) for k in inds]
        mu = [fill(opts.penalty_initial, p) for k in inds]
        muinv = [inv.(mui) for mui in mu]
        lambdabar = [zeros(T, p) for k in inds]
        lambdaproj = [zeros(T, p) for k in inds]
        lambdascaled = [zeros(T, p) for k in inds]
        viol = [zeros(T, p) for k in inds]
        c_max = zeros(T, length(Z))

        projection_jacobian = [zeros(T, p, p) for k in inds]
        projection_jacobian_scaled = [zeros(T, p, p) for k in inds]
        projection_hessian = [zeros(T, p, p) for k in inds]

        grad = [zeros(T, nz[k]) for k in inds]
        hess = [zeros(T, nz[k], nz[k]) for k in inds]

        tmp_jac = zeros(T, p, w)
        tmp_cmu = zeros(T,p)

        new{T, typeof(con), R}(
            nx[inds], nu[inds], con, sig, diffmethod, inds, vals, jac, jac_scaled, jacobian_derivative, lambda, mu, muinv, lambdabar,
            lambdaproj, lambdascaled, viol, c_max, projection_jacobian, projection_jacobian_scaled, projection_hessian, costs, grad, hess, tmp_jac, tmp_cmu,
            [Z], E, opts
        )
    end
end

settraj!(alcon::ALConstraint, Z::SampledTrajectory) = alcon.Z[1] = Z
vectype(alcon::ALConstraint) = vectype(eltype(alcon.Z[1]))

"""
    getinputinds(alcon)

Get the indices of the input to the constraint, determined by the output of
`functioninputs`. Returns `1:n+m` for generic stage constraints,
`1:n` for state constraints, and `n+1:n+m` for control constraints.
"""
function getinputinds(alcon::ALConstraint, i::Integer)
    n,m = alcon.nx[i], alcon.nu[i]
    inputtype = functioninputs(alcon.con)
    if inputtype == StateOnly()
        inds = 1:n
    elseif inputtype == ControlOnly()
        inds = n .+ (1:m)
    else
        inds = 1:n+m
    end
end

"""
    getgrad(alcon, i)

Get the view of the entire cost gradient corresponding to the inputs for the constraint.
"""
function getgrad(alcon::ALConstraint, i::Integer)
    inds = getinputinds(alcon, i)
    return view(alcon.grad[i], inds)
end

"""
    gethess(alcon, i)

Get the view of the entire cost Hessian corresponding to the inputs for the constraint.
"""
function gethess(alcon::ALConstraint, i::Integer)
    inds = getinputinds(alcon,i)
    return view(alcon.hess[i], inds, inds)
end

"""
    evaluate_constraint!(alcon, Z)

Evaluate the constraint at all time steps, storing the result in the [`ALConstraint`](@ref).
"""
function evaluate_constraints!(alcon::ALConstraint)
    _with_signature(sig -> _evaluate_constraints!(sig, alcon), alcon.sig)
    return nothing
end

# The signature and differentiation method are abstractly typed fields, so a
# call that takes them dispatches at runtime and boxes its other arguments, the
# constraint (stored inline in the wrapper) among them. `_with_signature` and
# `_with_diffmethod` make them concrete, so these loops are called statically.

function _evaluate_constraints!(sig::FunctionSignature, alcon::ALConstraint)
    evaluate_constraints!(sig, alcon.con, alcon.vals, alcon.Z[1], alcon.inds)
    return nothing
end

"""
    constraint_jacobians!(alcon, Z)

Evaluate the constraint Jacobian at all time steps, storing the result in the
[`ALConstraint`](@ref).
"""
function constraint_jacobians!(alcon::ALConstraint)
    _with_signature(function_signature(alcon)) do sig
        _with_diffmethod(alcon.diffmethod) do diff
            _constraint_jacobians!(sig, diff, alcon)
        end
    end
    return nothing
end

function _constraint_jacobians!(sig::FunctionSignature, diff::DiffMethod, alcon::ALConstraint)
    Z = alcon.Z[1]
    for i in 1:length(alcon.inds)
        jacobian!(sig, diff, alcon.con, alcon.jac[i], alcon.vals[i], Z[alcon.inds[i]])
    end
    return nothing
end

function constraint_jacobian_derivatives!(alcon::ALConstraint)
    (alcon.opts.use_conic_cost || !(sense(alcon.con) isa Union{Equality,Inequality})) && return nothing
    _with_signature(alcon.sig) do sig
        _with_diffmethod(alcon.diffmethod) do diff
            _constraint_jacobian_derivatives!(sig, diff, alcon)
        end
    end
    return nothing
end

function _constraint_jacobian_derivatives!(sig::FunctionSignature, diff::DiffMethod, alcon::ALConstraint)
    Z = alcon.Z[1]
    for i in 1:length(alcon.inds)
        if isempty(alcon.jacobian_derivative[i])
            p, w = size(alcon.jac[i])
            alcon.jacobian_derivative[i] = zeros(eltype(alcon.jac[i]), p, w, w)
        end
        jacobian_derivative!(sig, diff, alcon.con, alcon.jacobian_derivative[i], alcon.jac[i], alcon.vals[i], Z[alcon.inds[i]])
    end
end

@doc raw"""
    alcost(alcon)

Calculates the additional cost added by the augmented Lagrangian:

```math
\sum_{i=1}^{P} \frac{1}{2 \mu_i} || \Pi_K(\lambda_i - \mu_i c(x_k)) ||^2 - || \lambda_i ||^2
```

where ``k`` is the ``i``th knot point of ``P`` to which the constraint applies, and ``K`` is the
cone for the constraint.

Assumes that the constraints have already been evaluated via [`evaluate_constraint!`](@ref).
"""
function alcost(alcon::ALConstraint{T}) where T
    use_conic = alcon.opts.use_conic_cost
    cone = sense(alcon.con)
    Z = alcon.Z[1]
    N = length(Z)
    for (i,k) in enumerate(alcon.inds)
        if use_conic
            # Use generic conic cost
            J = alcost(alcon, i)
        else
            # Special-case on the cone
            J = alcost(cone, alcon, i)
        end
        # Add to the vector of AL penalty costs stored in the ALObjective
        alcon.cost[k] += J
    end
    return nothing
end

"""
    algrad!(alcon, Z)

Evaluate the gradient of the augmented Lagrangian penalty cost for all time
steps.

Assumes that the constraint and constraint Jacobians have already been
evaluated via [`evaluate_constraint!`](@ref) and [`constraint_jacobian!`](@ref),
and that [`alcost`](@ref) has already been called, which evaluates the
constraint values and approximate, projected, and scaled projected multipliers.

The gradient for the generic conic cost is of the following form:

```math
    \\nabla c(x)^T \\nabla \\Pi_K(\\bar{\\lambda})^T I_{\\mu}^{-1} \\Pi_K(\\bar{\\lambda})
```

where ``\\bar{\\lambda} = \\lambda - I_{\\mu} c(x)`` are the approximate dual
variables.
"""
function algrad!(alcon::ALConstraint{T}) where T
    use_conic = alcon.opts.use_conic_cost
    cone = sense(alcon.con)
    for i in eachindex(alcon.inds)
        if use_conic
            # Use generic conic cost
            algrad!(alcon, i)
        else
            # Special-case on the cone
            algrad!(cone, alcon, i)
        end
    end
end

"""
    alhess!(alcon, Z)

Evaluate the Gauss-Newton Hessian of the augmented Lagrangian penalty cost for all time
steps.

Assumes that the cost and gradient terms have already been evaluated, which compute
the constraint values, constraint Jacobians, and approximate, projected, and scaled
projected multipliers.

The Gauss-Newton Hessian for the generic conic cost is of the following form:

```math
    \\nabla c(x)^T \\nabla \\Pi_K(\\bar{\\lambda})^T I_{\\mu}^{-1} \\nabla \\Pi_K(\\bar{\\lambda}) \\nabla c(x)
    +  \\nabla c(x)^T \\nabla^2 \\Pi_K(\\bar{\\lambda}, I_{\\mu}^{-1} \\Pi_K(\\bar{\\lambda})) \\nabla c(x)
```

where ``\\bar{\\lambda} = \\lambda - I_{\\mu} c(x)`` are the approximate dual
variables.
"""
function alhess!(alcon::ALConstraint{T}) where T
    # Assumes Jacobians have already been computed
    use_conic = alcon.opts.use_conic_cost
    cone = sense(alcon.con)
    for i in eachindex(alcon.inds)
        if use_conic
            # Use generic conic cost
            alhess!(alcon, i)
        else
            # Special-case on the cone
            alhess!(cone, alcon, i)
        end
    end
end

"""
    add_alcost_expansion!(alcon, E)

Add the precomputed gradient and Hessian of the AL penalty cost to the
cost expansion stored in `E`. Assumes [`alcost(alcon)`](@ref), [`algrad!(alcon)`](@ref),
and [`alhess!(alcon)`](@ref) have already been called to evaluate these terms
about the current trajectory.
"""
function add_alcost_expansion!(alcon::ALConstraint)
    E = alcon.E  # this is aliased to the one in the iLQR solver
    Z = alcon.Z[1]
    N = length(Z)
    for (i,k) in enumerate(alcon.inds)
        E[k].grad .+= alcon.grad[i]
        E[k].hess .+= alcon.hess[i]
    end
end

##############################
# Equality Constraints
##############################
function alcost(::Equality, alcon::ALConstraint, i::Integer)
    lambda, mu, c = alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    Imu = Diagonal(mu)
    return lambda'c + 0.5 * dot(c,Imu,c)
end

function algrad!(::Equality, alcon::ALConstraint, i::Integer)
    lambdabar = alcon.lambdabar[i]
    lambda, mu, c = alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    jac_c = alcon.jac[i]
    grad = getgrad(alcon, i)

    lambdabar .= lambda .+ mu .* c
    matmul!(grad, jac_c', lambdabar)
    return nothing
end

function alhess!(::Equality, alcon::ALConstraint, i::Integer)
    lambda = alcon.lambda[i]
    c = alcon.vals[i]
    jac_c = alcon.jac[i]
    jacobian_derivative_c = alcon.jacobian_derivative[i]
    hess = gethess(alcon, i)

    tmp = alcon.tmp_jac
    tmp_cmu = alcon.tmp_cmu
    mu = alcon.mu[i]
    for i = 1:size(jac_c,1), j = 1:size(jac_c,2)
        tmp[i,j] = mu[i] * jac_c[i,j]
    end
    matmul!(hess, jac_c', tmp)
    contract_add_13_11!(Val(:12), hess, lambda, jacobian_derivative_c)
    tmp_cmu .= c.*mu
    contract_add_13_11!(Val(:12), hess, tmp_cmu, jacobian_derivative_c)
    return nothing
end

##############################
# Inequality Constraints
##############################
function alcost(::Inequality, alcon::ALConstraint, i::Integer)
    lambda, mu, c = alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    a = alcon.lambdabar[i]
    for i = 1:length(a)
        isactive = (c[i] >= 0) | (lambda[i] > 0)
        a[i] = isactive * mu[i]
    end
    Imu = Diagonal(a)
    return lambda'c + 0.5 * dot(c,Imu,c)
end

function algrad!(::Inequality, alcon::ALConstraint, i::Integer)
    jac_c, lambdabar = alcon.jac[i], alcon.lambdabar[i]
    lambda, mu, c = alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    grad = getgrad(alcon, i)

    a = alcon.lambdabar[i]
    for i = 1:length(a)
        isactive = (c[i] >= 0) | (lambda[i] > 0)
        a[i] = isactive * mu[i]
    end
    lambdabar .= lambda .+ a .* c
    matmul!(grad, jac_c', lambdabar)
    return nothing
end

function alhess!(::Inequality, alcon::ALConstraint, i::Integer)
    jac_c, hessian_c = alcon.jac[i], alcon.jacobian_derivative[i]
    lambda, mu, c = alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    a = alcon.lambdabar[i]
    hess = gethess(alcon, i)
    tmp = alcon.tmp_jac

    for i = 1:length(a)
        isactive = (c[i] >= 0) | (lambda[i] > 0)
        a[i] = isactive * mu[i]
    end
    lambdabar = alcon.tmp_cmu
    @. lambdabar = lambda + a * c
    contract_set_13_11!(Val(:12), hess, lambdabar, hessian_c)
    for i = 1:size(jac_c,1), j = 1:size(jac_c,2)
        tmp[i,j] = a[i] * jac_c[i,j]
    end
    matmul!(hess, jac_c', tmp, 1.0, 1.0)
    return nothing
end

##############################
# Dual and Penalty Updates
##############################

"""
    dualupdate!(alcon)

Update the dual variables for all time steps for a single constraint.
Always performs the update.
"""
function dualupdate!(alcon::ALConstraint)
    cone = sense(alcon.con)
    use_conic = alcon.opts.use_conic_cost
    lambda_max = alcon.opts.dual_max
    for i in eachindex(alcon.inds)
        lambda, mu, c = alcon.lambda[i], alcon.mu[i], alcon.vals[i]
        if use_conic
            dualupdate!(alcon, i)
        else
            # Special-case to the cone
            dualupdate!(cone, alcon, i)
        end
        # Saturate dual variables
        clamp!(lambda, -lambda_max, lambda_max)
    end
end

function dualupdate!(::Equality, alcon::ALConstraint, i::Integer)
    lambdabar, lambda, mu, c = alcon.lambdabar[i], alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    lambdabar .= lambda .+ mu .* c
    lambda .= lambdabar
    return nothing
end

function dualupdate!(::Inequality, alcon::ALConstraint, i::Integer)
    lambdabar, lambda, mu, c = alcon.lambdabar[i], alcon.lambda[i], alcon.mu[i], alcon.vals[i]
    lambdabar .= lambda .+ mu .* c
    lambda .= max.(0, lambdabar)
    return nothing
end

"""
    penaltyupdate!(alcon)

Update the penalty terms by the geometric factor `opts.penalty_scaling`.
Always updates the penalties and updates all penalties equally, thresholding at the maximum
specified by `opts.penalty_max`.
"""
function penaltyupdate!(alcon::ALConstraint)
    mu = alcon.mu
    phi = alcon.opts.penalty_scaling
    mu_max = alcon.opts.penalty_max
    for i = 1:length(alcon.inds)
        mu[i] .*= phi
        clamp!(alcon.mu[i], 0, mu_max)
        alcon.muinv[i] .= inv.(mu[i])
    end
end

##############################
# Max Violation and Penalty
##############################

"""
    normviolation!(alcon, p)

Evaluate the `p`-norm of the constraint violations. The violation is
defined to be

```math
\\Pi_K(c(x)) - c(x)
```
These values for each time step are stored in `alcon.viol`.
"""
function normviolation!(alcon::ALConstraint, p=2, c_max=alcon.c_max)
    cone = sense(alcon.con)
    c_max === alcon.c_max && (c_max .= 0)
    for (i,k) in enumerate(alcon.inds)
        projection!(cone, alcon.viol[i], alcon.vals[i])
        alcon.viol[i] .-= alcon.vals[i]
        v = norm(alcon.viol[i], p)
        if isinf(p)
            c_max[k] = max(c_max[k], v)
        else
            c_max[k] = norm(SA[c_max[k], v], p)
        end
    end
    return nothing
end

"""
    max_penalty(alcon)

Find the maximum penalty value over all time steps.
"""
function max_penalty(alcon::ALConstraint{T}) where T
    mu_max = zero(T)
    for i = 1:length(alcon.inds)
        mu_max = max(maximum(alcon.mu[i]), mu_max)
    end
    return mu_max
end

##############################
# Reset functions
##############################
"""
    reset_duals!(alcon)

Reset the dual variables to zero.
"""
function reset_duals!(alcon::ALConstraint)
    for i = 1:length(alcon.inds)
        alcon.lambda[i] .= 0
    end
end

"""
    reset_penalties!(alcon)

Reset the penalties to the initial penalty specified by `opts.penalty_initial`.
"""
function reset_penalties!(alcon::ALConstraint)
    mu_initial = alcon.opts.penalty_initial
    for i = 1:length(alcon.inds)
        alcon.mu[i] .= mu_initial
        alcon.muinv[i] .= inv.(alcon.mu[i])
    end
end
