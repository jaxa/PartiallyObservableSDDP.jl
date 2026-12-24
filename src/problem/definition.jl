function _definition_covariance(value, n, name)
    value isa AbstractMatrix && size(value) == (n, n) ||
        throw(DimensionMismatch("initial_state.$name must be an $n by $n covariance matrix"))
    all(isfinite, value) || throw(ArgumentError("initial_state.$name must be finite"))
    issymmetric(value) || throw(ArgumentError("initial_state.$name must be symmetric"))
    return vec(Matrix{Float64}(value))
end

function _definition_discrete(dynamics; integration=nothing, maneuvertype=nothing)
    dynamics isa FullBeliefMap && throw(ArgumentError(
        "the problem definition requires nominal dynamics; use the positional low-level constructor for a built belief map"))
    if dynamics isa AbstractDiscreteMap
        integration === nothing && maneuvertype === nothing || throw(ArgumentError(
            "integration and maneuvertype apply only to continuous dynamics; the supplied map is already discrete"))
        return copy_model(dynamics)
    end
    maneuvertype === nothing && (maneuvertype = CONTINUOUS)
    maneuvertype == ANALYTICAL && integration !== nothing && throw(ArgumentError(
        "integration is unused for an analytical transition"))
    quadrature = integration === nothing ? RK4(dynamics) : integration
    if maneuvertype == CONTINUOUS
        return IntegratedMap(deepcopy(dynamics), deepcopy(quadrature))
    elseif maneuvertype == IMPULSIVE
        return ImpulseThenIntegrateMap(deepcopy(dynamics), deepcopy(quadrature))
    elseif maneuvertype == ANALYTICAL
        return ImpulseThenIntegrateMap(deepcopy(dynamics))
    end
    throw(ArgumentError("unsupported maneuver type"))
end

function _definition_objective(objective, N, n, m)
    if objective isa AbstractObjective
        length(objective) == N || throw(DimensionMismatch("objective must have $N knot costs"))
        return deepcopy(objective)
    end
    objective isa NamedTuple && length(objective) == 2 && haskey(objective, :stage) && haskey(objective, :terminal) ||
        throw(ArgumentError("objective must be an Objective or (stage=..., terminal=...)"))
    stage = bind_dimensions(deepcopy(objective.stage), n, m)
    terminal = bind_dimensions(deepcopy(objective.terminal), n, m)
    return Objective(stage, terminal, N)
end

function _definition_constraints(constraints, nx, nu, n, m; nominal_dims=nothing)
    if constraints isa ConstraintList
        constraints.nx == nx && constraints.nu == nu ||
            throw(DimensionMismatch("constraint list dimensions must match the problem"))
        return deepcopy(constraints)
    end
    result = ConstraintList(nx, nu)
    constraints === nothing && return result
    N = length(nx)
    for specification in constraints
        specification isa Pair || throw(ArgumentError("constraints must contain constraint => target pairs"))
        constraint, target = specification
        # `constraint => target => options` attaches solver options to this constraint.
        options = nothing
        target isa Pair && ((target, options) = (first(target), last(target)))
        indices = target === :stages ? (1:N-1) : target === :terminal ? (N:N) :
            target isa Integer ? (Int(target):Int(target)) : target
        indices isa AbstractRange{<:Integer} && !isempty(indices) && first(indices) >= 1 && last(indices) <= N ||
            throw(ArgumentError("constraint targets must be :stages, :terminal, or valid knot indices/ranges"))
        owned = bind_dimensions(deepcopy(constraint), n, m)
        if nominal_dims !== nothing && !check_dims(owned, nx[first(indices)], nu[first(indices)]) &&
                check_dims(owned, nominal_dims...)
            owned = IndexedConstraint(nx[first(indices)], nu[first(indices)], owned)
        end
        add_constraint!(result, owned, indices; options)
    end
    return result
end

"""
    Problem(dynamics; epoch, initial_state, objective,
            process_noise=nothing, representation=FullCovariance(),
            constraints=nothing, initial_guess=(;))

Build independent stage transitions, costs and constraints from nominal dynamics.
The `epoch` fixes the stage grid, the final time and the observation plan.
For a deterministic problem supply `initial_state=x0`. For a full belief supply
`initial_state=(nominal=x0, error_covariance=Sigma0, estimated_state_covariance=P0)`
and `process_noise`. Both covariances are matrices and are stored as full
covariances; `FullCovariance()` is the only supported representation.
Observations come from `epoch`.

`initial_guess=(states=X0, controls=U0)` accepts matrices (knots in columns) or
vectors of vectors. Controls also accept a constant vector or named components,
for example `(nominal=U0, feedback_gain=K0)`. Omitted controls use model defaults;
omitted states are rolled out. The fixed `initial_state` takes precedence at the
first knot. Construction uses first-order belief storage; solvers prepare their
requested derivative order. Explicit discrete maps require no integration options.
"""
function Problem(dynamics::AbstractModel; epoch::Union{Nothing,EpochManager}=nothing,
        initial_state, objective, process_noise=nothing, representation=FullCovariance(),
        constraints=nothing, initial_guess=NamedTuple(),
        integration=nothing, maneuvertype=nothing, sig=StaticReturn(),
        diffmethod=ForwardAD(), add_stochastic_terms=false)
    epoch === nothing && throw(ArgumentError("supply an epoch"))
    initial = initial_state isa AbstractVector ? (nominal=initial_state,) : initial_state
    initial isa NamedTuple || throw(ArgumentError("initial_state must be a vector or a NamedTuple"))
    haskey(initial, :nominal) || throw(ArgumentError("initial_state.nominal is required"))
    all(key -> key in (:nominal, :error_covariance, :estimated_state_covariance), keys(initial)) ||
        throw(ArgumentError("unsupported initial_state field"))
    initial_guess isa NamedTuple && all(key -> key in (:states, :controls), keys(initial_guess)) ||
        throw(ArgumentError("initial_guess accepts only states and controls"))
    X0 = get(initial_guess, :states, nothing)
    U0 = get(initial_guess, :controls, nothing)
    belief = haskey(initial, :error_covariance) || haskey(initial, :estimated_state_covariance)
    belief && !(haskey(initial, :error_covariance) && haskey(initial, :estimated_state_covariance)) &&
        throw(ArgumentError("provide both initial_state.error_covariance and initial_state.estimated_state_covariance"))
    representation isa FullCovariance || throw(ArgumentError("only the FullCovariance() representation is supported"))
    belief == (process_noise !== nothing) || throw(ArgumentError(
        "process_noise is required exactly when initial covariances are provided"))
    E = copy(epoch)
    base = _definition_discrete(dynamics; integration, maneuvertype)
    n, m = state_dim(base), control_dim(base)
    nominal = Vector{Float64}(initial.nominal)
    length(nominal) == n || throw(DimensionMismatch("initial_state.nominal has the wrong state dimension"))
    all(isfinite, nominal) || throw(ArgumentError("initial_state.nominal must be finite"))
    xinitial = belief ? vcat(nominal,
        _definition_covariance(initial.error_covariance, n, :error_covariance),
        _definition_covariance(initial.estimated_state_covariance, n, :estimated_state_covariance)) : nominal
    plan = E.observation_plan === nothing ? ObservationPlan() : E.observation_plan
    sources = plan.sources
    context = ModelCopyContext(; derivative_order=1)
    stages = num_knots(E)-1
    models = _concrete_stage_maps(map(1:stages) do k
        schedule = stage_schedule(E, k)
        if belief
            built = FullBeliefMap(base, deepcopy(process_noise),
                AbstractObservation[deepcopy(s.model) for s in sources],
                AbstractObservationNoise[deepcopy(s.noise) for s in sources], schedule;
                representation, derivative_order=1, sig, diffmethod, add_stochastic_terms)
            copy_model(built, context)
        elseif length(schedule.dts) == 1
            copy_model(base, context)
        else
            ComposedMap([base for _ in schedule.dts], schedule.dts; copy_context=context)
        end
    end)
    U = [_default_stage_control(model) for model in models]
    terminal_control = U0 isa AbstractMatrix ? size(U0, 2) == stages+1 :
        U0 isa AbstractVector && !(eltype(U0) <: Real) && length(U0) == stages+1
    terminal_control && push!(U, copy(last(U)))
    Xc = [component_storage(copy(xinitial), storage_layout(models[min(k, stages)]).states)
        for k in 1:stages+1]
    Uc = [component_storage(Vector(U[k]), storage_layout(models[min(k, stages)]).inputs)
        for k in eachindex(U)]
    Z = SampledTrajectory(Xc, Uc, sig isa StaticReturn; t0=first_knot_time(E), dt=knot_intervals(E))
    set_initial_guess!(Z; states=X0, controls=U0)
    setstate!(Z[1], xinitial)
    nx = state_dim.(Z)
    nu = control_dim.(Z)
    obj = _definition_objective(objective, stages+1, n, m)
    cons = _definition_constraints(constraints, nx, nu, n, m; nominal_dims=belief ? (n, m) : nothing)
    problem = Problem(_OwnedStageTransitions(), models, obj, cons, E, xinitial, Z,
        stages+1, first_knot_time(E), grid_end_time(E))
    X0 === nothing && rollout!(sig, problem)
    return problem
end
