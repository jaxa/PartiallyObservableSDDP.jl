"""
    QuadratureRule

Integration rule for approximating the continuous integrals for the equations of motion.
The integrators in this package are [`Explicit`](@ref).

## Interface
All integrators need to have a constructor of the form:

    Q(n, m)

where `n` and `m` are the state and control dimensions of the dynamical system.
"""
abstract type QuadratureRule end

"""
    Explicit <: QuadratureRule

Integration rules of the form
```math
x_{k+1} = f(x_k,u_k)
```

## Interface
All explicit integrators need to define the following methods:

    integrate(::Q, model, x, u, t, h)
    integrate!(::Q, model, xn, x, u, t, h)
    jacobian!(::Q, sig, model, J, xn, x, u, t, h)

where `h` is the time step (i.e. `dt`). The Jacobian `J` should have size `(n, n + m)`.
The `sig` is a `FunctionSignature` that can be used to dispatch the Jacobian on
the desired function signature. For example, when using `StaticReturn` intermediate
cache variables aren't usually needed, but are when using `InPlace` methods. These cache
variables can be stored in the integrator itself (see the [`ADVector`](@ref) type provided
by this package).

!!! note
    The `Q` in these methods should be replaced by your explicit integrator,
    e.g. `MyRungeKutta`.

"""
abstract type Explicit <: QuadratureRule end

# Create an integrator from a dynamics model
(::Type{Q})(model::AbstractModel) where {Q<:QuadratureRule} = Q(state_dim(model), control_dim(model))

"""
    IntegratedMap(dynamics::AbstractContinuousDynamics, integrator)

Discrete map that integrates continuous dynamics over each knot interval with
an integrator such as [`RK4`](@ref) or [`DiffEq`](@ref). [`Problem`](@ref)
builds it from its `integration` keyword; use it directly with
[`rollout!`](@ref PartiallyObservableSDDP.rollout!) to propagate a state
along a time grid, as the Earth-to-Mars example does for the planet
ephemerides:

```julia
Z = PO.SampledTrajectory([@SVector zeros(4) for _ in 1:N], [@SVector zeros(2) for _ in 1:N];
    t0=t0, dt=dts)
PO.rollout!(PO.StaticReturn(), PO.IntegratedMap(model, PO.DiffEq(model)), Z, x0)
```
"""
@autodiff struct IntegratedMap{L,Q} <: AbstractDiscreteMap
    base::L
    integrator::Q
    function IntegratedMap(
        base::L,
        integrator::Q,
    ) where {L<:AbstractContinuousDynamics,Q<:QuadratureRule}
        new{L,Q}(base, integrator)
    end
end

@autodiff struct ImpulseThenIntegrateMap{L,Q} <: AbstractDiscreteMap
    base::L
    integrator::Q
    # Input columns suppressed after the impulse (every block that is not
    # persistent), resolved once so evaluation never rebuilds the layout.
    first_input_indices::Vector{Int}
    function ImpulseThenIntegrateMap(
        base::L,
        integrator::Q,
    ) where {L<:AbstractContinuousDynamics,Q<:QuadratureRule}
        suppressed = Int[]
        for block in model_layout(base).inputs
            block.application isa PersistentInput && continue
            append!(suppressed, block.indices)
        end
        new{L,Q}(base, integrator, suppressed)
    end
end
first_input_indices(model::ImpulseThenIntegrateMap) = model.first_input_indices

for method in (:state_dim, :control_dim, :output_dim, :errstate_dim,
               :functioninputs)
    @eval $method(model::IntegratedMap) = $method(model.base)
end
for method in (:state_dim, :control_dim, :output_dim, :errstate_dim,
    :functioninputs)
    @eval $method(model::ImpulseThenIntegrateMap) = $method(model.base)
end
default_diffmethod(::IntegratedMap) = ForwardAD()
default_signature(model::IntegratedMap) = default_signature(model.base)

@inline integration(model::IntegratedMap) = model.integrator
discrete_dynamics(model::IntegratedMap, x, u, t, dt) =
    integrate(integration(model), model.base, x, u, t, dt)
discrete_dynamics!(model::IntegratedMap, xn, x, u, t, dt) =
    integrate!(integration(model), model.base, xn, x, u, t, dt)
@inline integration(model::ImpulseThenIntegrateMap) = model.integrator
discrete_dynamics(model::ImpulseThenIntegrateMap, x, u, t, dt) = begin
    xi = impulsive_dynamics(model.base,x,u,t)
    integrate(integration(model), model.base, xi, substep_control(model, u, false), t, dt)
end

