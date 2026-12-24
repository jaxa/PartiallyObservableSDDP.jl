"""
    ObservationSource(id, model, noise; times, basis=:absolute)
    ObservationSource(id, model, noise; times_by_stage)

One fixed observation source. Ordinary `times` are coordinates on the problem
time axis; `basis=:elapsed` measures from its start. `:stage_normalized` repeats
fractions in `(0, 1]` in every control interval. `times_by_stage` supplies one
such list per interval, including empty lists for intervals without observations.
The initial condition is already conditioned on observations at the start time.
"""
struct ObservationSource{TTimes,TModel,TNoise}
    id::Symbol
    model::TModel
    noise::TNoise
    times::TTimes
    mode::Symbol
    basis::Symbol
    times_by_stage::Bool
end

function ObservationSource(id::Symbol, model::AbstractObservation, noise::AbstractObservationNoise;
        times=nothing, times_by_stage=nothing, mode::Symbol=:inherit, basis::Symbol=:inherit)
    mode in (:inherit, :fixed) || throw(ArgumentError("observation times must be fixed"))
    basis in (:inherit, :absolute, :elapsed, :stage_normalized) || throw(ArgumentError("unknown observation time basis: $basis"))
    times === nothing || times_by_stage === nothing || throw(ArgumentError("specify times or times_by_stage, not both"))
    by_stage = times_by_stage !== nothing
    by_stage && !(basis in (:inherit, :stage_normalized)) &&
        throw(ArgumentError("times_by_stage uses fractions in (0, 1]"))
    values = by_stage ? times_by_stage : (times === nothing ? Float64[] : times)
    values isa AbstractVector || throw(ArgumentError("observation times must be a vector"))
    return ObservationSource(id, model, noise, deepcopy(values), mode,
        by_stage ? :stage_normalized : basis, by_stage)
end

"""
    ObservationPlan(sources=ObservationSource[]; basis=:absolute)

A collection of uniquely named, fixed observation sources, passed to
`EpochManager(; observation_plan)`. `basis` is the time basis of the sources
that do not set their own (see `ObservationSource`). An empty plan gives a
problem without observations.
"""
struct ObservationPlan{TS}
    sources::TS
    mode::Symbol
    basis::Symbol
end

function ObservationPlan(sources::AbstractVector=ObservationSource[];
        mode::Symbol=:fixed, basis::Symbol=:absolute)
    all(s -> s isa ObservationSource, sources) || throw(ArgumentError("sources must contain ObservationSource objects"))
    mode === :fixed || throw(ArgumentError("observation time optimization is not supported"))
    basis in (:absolute, :elapsed, :stage_normalized) || throw(ArgumentError("unknown observation time basis: $basis"))
    ids = [s.id for s in sources]
    allunique(ids) || throw(ArgumentError("observation source ids must be unique"))
    owned = deepcopy(collect(sources))
    return ObservationPlan{typeof(owned)}(owned, mode, basis)
end

Base.copy(plan::ObservationPlan) = deepcopy(plan)
Base.copy(E::EpochManager) = deepcopy(E)

_effective_basis(plan, source) = source.basis === :inherit ? plan.basis : source.basis

function _knot_times(E::EpochManager)
    times = Float64[grid_start_time(E); grid_start_time(E) .+ cumsum(grid_intervals(E))]
    times[end] = grid_end_time(E)
    return times
end

_time_value(E::EpochManager, t) = _coordinate_time(E.time_chart, t)
_elapsed_time(E::EpochManager, t::Real) = float(t)
_elapsed_time(E::EpochManager, t::Duration) = value(seconds(t)) / E.time_chart.scale
_elapsed_time(E::EpochManager, t) = throw(ArgumentError("elapsed times must be numbers or durations"))
_time_tolerance(times) = 16eps(max(1.0, maximum(abs, times)))

function _source_times(E, plan, source)
    controls = E.control_times
    values = Float64[]
    basis = _effective_basis(plan, source)
    if basis === :stage_normalized
        source.times_by_stage && length(source.times) != length(controls)-1 &&
            throw(DimensionMismatch("times_by_stage must have one list per control interval"))
        for k in 1:length(controls)-1
            fractions = source.times_by_stage ? source.times[k] : source.times
            fractions isa AbstractVector || throw(ArgumentError("each times_by_stage entry must be a vector"))
            for tau in fractions
                tau isa Real && isfinite(tau) && 0 < tau <= 1 ||
                    throw(ArgumentError("stage-relative observation times must lie in (0, 1]"))
                push!(values, tau == 1 ? controls[k+1] : controls[k] + tau*(controls[k+1]-controls[k]))
            end
        end
    else
        for t in source.times
            push!(values, basis === :elapsed ? grid_start_time(E) + _elapsed_time(E, t) : _time_value(E, t))
        end
    end
    all(t -> isfinite(t) && grid_start_time(E) < t <= grid_end_time(E), values) ||
        throw(ArgumentError("observations must be finite and inside (t0, tf]; the initial state is already conditioned"))
    sort!(values)
    all(>(_time_tolerance(E.base_times)), diff(values)) ||
        throw(ArgumentError("duplicate observation time for source :$(source.id)"))
    return values
end

function _grid_index(times, t, tol)
    i = searchsortedfirst(times, t)
    i <= length(times) && abs(times[i]-t) <= tol && return i
    i > 1 && abs(times[i-1]-t) <= tol && return i-1
    throw(ArgumentError("observation time is missing from the resolved grid"))
end

function _resolve_epoch!(E::EpochManager, plan::ObservationPlan)
    owned = copy(plan)
    allunique(s.id for s in owned.sources) || throw(ArgumentError("observation source ids must be unique"))
    controls = E.control_times
    length(controls) >= 2 && first(controls) == grid_start_time(E) && last(controls) == grid_end_time(E) ||
        throw(ArgumentError("control nodes must include t0 and tf"))
    events = [_source_times(E, owned, source) for source in owned.sources]
    tol = _time_tolerance(E.base_times)
    # Keep base nodes exactly; only insert events not already on that grid.
    times = copy(E.base_times)
    for event_times in events, t in event_times
        i = searchsortedfirst(times, t)
        if (i <= length(times) && abs(times[i]-t) <= tol) || (i > 1 && abs(times[i-1]-t) <= tol)
            continue
        end
        insert!(times, i, t)
    end
    available = falses(length(times), length(events))
    for (j, event_times) in enumerate(events), t in event_times
        available[_grid_index(times, t, tol), j] = true
    end
    maneuver_indices = [_grid_index(times, t, tol) for t in controls]
    schedules = StaticObservationSchedule[]
    for k in 1:length(controls)-1
        a, b = maneuver_indices[k:k+1]
        push!(schedules, StaticObservationSchedule(diff(times[a:b]), available[a+1:b, :]))
    end
    epochs = [_epoch_at_coordinate(E.init_epoch, grid_start_time(E), E.time_chart, t) for t in times]
    E.N = length(times)
    E.dts = diff(times)
    E.epochs = epochs
    E.init_epoch = first(epochs)
    E.terminal_epoch = last(epochs)
    E.et = [to_physical_time(E.time_chart, t) for t in times]
    E.maneuver_inds = fill(false, E.N)
    E.maneuver_inds[maneuver_indices] .= true
    E.maneuver_indice = maneuver_indices
    E.observation_inds = vec(any(available; dims=2))
    E.observation_indice = findall(E.observation_inds)
    E.observation_plan = owned
    E.stage_schedules = schedules
    E.obs_policy, E.obs_snap = :exact, :none
    return E
end

"Replace the plan and resolve again from the original propagation grid. Rebuild any Problem and solver afterward."
function set_observation_plan!(E::EpochManager, plan::ObservationPlan;
        obs_policy::Symbol=:exact, obs_snap::Symbol=:none)
    obs_policy in (:nearest, :exact) || throw(ArgumentError("unknown observation policy"))
    obs_snap in (:substeps, :none) || throw(ArgumentError("unknown observation snapping mode"))
    return _resolve_epoch!(E, plan)
end

get_observation_plan(E::EpochManager) = deepcopy(E.observation_plan)

"The resolved propagation lengths and observations in control interval `(t[k], t[k+1]]`."
function stage_schedule(E::EpochManager, k::Integer)
    1 <= k < num_knots(E) || throw(BoundsError(E.control_times, k))
    isempty(E.stage_schedules) || return E.stage_schedules[k]
    a, b = E.maneuver_indice[k:k+1]
    return StaticObservationSchedule(grid_intervals(E)[a:b-1], falses(b-a, 0))
end

