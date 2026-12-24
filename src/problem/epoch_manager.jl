
@enum(TimeUnit, SECOND, MINUTE, HOUR, DAY, YEAR, CENTURY)

"""
    EpochManager

Manages shared timing for trajectory optimization, covariance propagation,
and Monte Carlo simulation, including the following information:
* Initial epoch
* Terminal epoch
* Timestep
* Ephemeris Time
* Maneuver availability
* Observation availability
"""
mutable struct EpochManager{T,D}
    t0::T
    tf::T
    N::Int
    dts::Vector{T}
    epochs::Vector{D}
    et::Vector{Float64}
    init_epoch::D
    terminal_epoch::D
    maneuver_inds::Vector{Bool}
    maneuver_indice::Vector{Int}
    observation_inds::Vector{Bool}
    observation_indice::Vector{Int}
    timeunit::TimeUnit
    T_nd::Float64 # physical seconds per normalized time unit
    is_nd::Bool # times in normalized units of T_nd seconds (otherwise in `timeunit`)
    observation_plan::Any
    obs_policy::Symbol
    obs_snap::Symbol
    base_times::Vector{Float64}
    control_times::Vector{Float64}
    time_chart::AffineTimeChart
    stage_schedules::Vector{StaticObservationSchedule}
    function EpochManager(t0::T, tf::T, N::Int, dts::Vector{T}, epochs::Vector{D}, et::Vector{Float64},
                                init_epoch::D, terminal_epoch::D,
                                maneuver_inds::Vector{Bool}, observation_inds::Vector{Bool},
                                timeunit::TimeUnit, T_nd,
                                is_nd::Bool,
                                observation_plan,
                                obs_policy::Symbol,
                                obs_snap::Symbol) where {T, D}
        @assert length(dts) == N - 1
        @assert length(epochs) == N
        @assert length(et) == N
        @assert length(maneuver_inds) == N
        @assert length(observation_inds) == N

        maneuver_indice = get_true_indices(maneuver_inds)
        observation_indice = get_true_indices(observation_inds)

        times = Float64[_epoch_value(t0); _epoch_value(t0) .+ cumsum(_epoch_value.(dts))]
        times[end] = _epoch_value(tf)
        scale = epochs[1] isa Real ? 1.0 :
            value(seconds(epochs[end] - epochs[1])) / (times[end] - times[1])
        chart = AffineTimeChart(et[1] - scale * times[1], scale)
        new{Float64,D}(_epoch_value(t0), _epoch_value(tf), N, Float64[_epoch_value(dt) for dt in dts], copy(epochs), copy(et),
                init_epoch, terminal_epoch,
                copy(maneuver_inds), maneuver_indice,
                copy(observation_inds),observation_indice,
                timeunit, Float64(_duration_seconds(T_nd)), is_nd,
                deepcopy(observation_plan), obs_policy, obs_snap,
                times, times[maneuver_indice], chart, StaticObservationSchedule[])
    end
end

_epoch_value(t::Real) = float(t)
_epoch_value(t::Duration) = value(t)

function EpochManager(t0::T, tf::T, N::Int, dts::Vector{T}, epochs::Vector{D}, et::Vector{Float64},
                            init_epoch::D, terminal_epoch::D,
                            maneuver_inds::Vector{Bool}, observation_inds::Vector{Bool},
                            timeunit::TimeUnit, T_nd,
                            is_nd::Bool) where {T, D}
    return EpochManager(t0, tf, N, dts, epochs, et,
                        init_epoch, terminal_epoch,
                        maneuver_inds, observation_inds,
                        timeunit, T_nd, is_nd,
                        nothing, :nearest, :substeps)
end

function _apply_index_spec(default_mask::AbstractVector{Bool}, spec)
    if spec === :all
        return collect(default_mask)
    elseif spec === :none
        return [false for _ in 1:length(default_mask)]
    elseif spec isa AbstractVector{Bool}
        length(spec) == length(default_mask) || throw(ArgumentError("mask length mismatch"))
        return collect(spec)
    elseif spec isa AbstractVector{<:Integer}
        mask = falses(length(default_mask))
        for idx in spec
            mask[idx] = true
        end
        return mask
    else
        throw(ArgumentError("Unsupported index spec: $(spec)"))
    end
end

function EpochManager(; tspan=nothing, intervals=nothing, control_times=nothing,
                        t0=nothing, tf=nothing, Ndv=nothing, substeps::Int=1,
                        maneuvers=:all, observations=:none,
                        observation_plan=nothing,
                        obs_policy::Symbol=:nearest,
                        obs_snap::Symbol=:substeps,
                        timeunit::TimeUnit=SECOND, T_nd=1.0seconds,
                        is_nd::Bool=false, chart=nothing)
    substeps >= 1 || throw(ArgumentError("substeps must be >= 1"))
    modern = tspan !== nothing || intervals !== nothing || control_times !== nothing
    modern && observation_plan === nothing && (observation_plan = ObservationPlan())
    if control_times !== nothing
        tspan === nothing && t0 === nothing && tf === nothing && Ndv === nothing ||
            throw(ArgumentError("use control_times or tspan, not both"))
        intervals === nothing || intervals == length(control_times)-1 ||
            throw(DimensionMismatch("intervals must match control_times"))
        nodes = collect(control_times)
    else
        if tspan !== nothing
            t0 === nothing && tf === nothing || throw(ArgumentError("use tspan or t0/tf, not both"))
            length(tspan) == 2 || throw(ArgumentError("tspan must contain start and end times"))
            t0, tf = tspan
        end
        t0 === nothing && (t0 = 0.0)
        tf === nothing && throw(ArgumentError("tspan or control_times is required"))
        intervals === nothing && (intervals = Ndv === nothing ? nothing : Ndv - 1)
        intervals isa Integer && intervals >= 1 || throw(ArgumentError("intervals must be a positive integer"))
        Ndv === nothing || Ndv == intervals + 1 || throw(ArgumentError("Ndv and intervals disagree"))
        if tf isa Duration && t0 isa Real
            t0 = t0 * get_timeunit(timeunit)
        end
        nodes = [t0 + (tf-t0) * (k/intervals) for k in 0:intervals]
        nodes[end] = tf isa Duration ? 1.0tf : tf
    end
    return _epoch_from_control_nodes(nodes; substeps, maneuvers, observations,
        observation_plan, obs_policy, obs_snap, timeunit, T_nd, is_nd, chart)
end

function _epoch_from_control_nodes(nodes; substeps=1, maneuvers=:all, observations=:none,
        observation_plan=nothing, obs_policy=:exact, obs_snap=:none,
        timeunit=SECOND, T_nd=1.0seconds, is_nd=false, chart=nothing)
    length(nodes) >= 2 || throw(ArgumentError("at least two control nodes are required"))
    scale = is_nd ? _duration_seconds(T_nd) : _time_factor(get_timeunit(timeunit))
    time_chart = chart === nothing ? AffineTimeChart(0.0, scale) : chart
    controls = Float64[_coordinate_time(time_chart, t) for t in nodes]
    all(isfinite, controls) && all(>(0), diff(controls)) ||
        throw(ArgumentError("control times must be finite and strictly increasing"))
    times = Float64[]
    for k in 1:length(controls)-1, j in 0:substeps-1
        push!(times, controls[k] + (controls[k+1]-controls[k]) * (j/substeps))
    end
    push!(times, last(controls))
    epochs = [_epoch_at_coordinate(first(nodes), first(controls), time_chart, t) for t in times]
    N = length(times)
    mask = falses(N)
    mask[1:substeps:N] .= true
    mask = _apply_index_spec(mask, maneuvers)
    mask[1] && mask[end] || throw(ArgumentError("first and last control nodes must be enabled"))
    observation_plan === nothing || observations === :none ||
        throw(ArgumentError("observation availability is defined by observation_plan"))
    obs = _apply_index_spec(trues(N), observations)
    E = EpochManager(first(times)*get_timeunit(timeunit), last(times)*get_timeunit(timeunit),
        N, diff(times).*get_timeunit(timeunit), epochs,
        Float64[to_physical_time(time_chart, t) for t in times], first(epochs), last(epochs),
        collect(mask), collect(obs), timeunit, T_nd, is_nd)
    E.time_chart = time_chart
    E.base_times = copy(times)
    E.control_times = times[mask]
    if observation_plan !== nothing
        set_observation_plan!(E, observation_plan)
    else
        _resolve_epoch!(E, ObservationPlan())
        E.observation_plan = nothing
        E.observation_inds .= obs
        E.observation_indice = findall(obs)
    end
    return E
end

_coordinate_time(chart::AffineTimeChart, t::Real) = float(t)
_coordinate_time(chart::AffineTimeChart, t::EphemerisEpoch) =
    to_normalized_time(chart, ephemeris_time(t))
_epoch_at_coordinate(origin::Real, start, chart, t) = t
_epoch_at_coordinate(origin::EphemerisEpoch, start, chart, t) = origin + ((t-start)*chart.scale)*seconds

function get_timeunit(timeunit::TimeUnit)
    if timeunit == SECOND
        return seconds
    elseif timeunit == MINUTE
        return minutes
    elseif timeunit == HOUR
        return hours
    elseif timeunit == DAY
        return days
    elseif timeunit == YEAR
        return years
    elseif timeunit == CENTURY
        return centuries
    else
        @assert throw(NotImplementedError(""))
    end
end

@inline grid_start_time(E::EpochManager) = _epoch_value(E.t0)
@inline grid_end_time(E::EpochManager) = _epoch_value(E.tf)
@inline ephemeris_times(E::EpochManager) = E.et
@inline grid_intervals(E::EpochManager) = _epoch_value.(E.dts)
@inline num_knots(E::EpochManager) = sum(E.maneuver_inds)
@inline first_knot_time(E::EpochManager) = _knot_times(E)[first(E.maneuver_indice)]
@inline knot_intervals(E::EpochManager) = begin
    times = _knot_times(E)
    [times[i == num_knots(E)-1 ? E.N : E.maneuver_indice[i+1]] - times[E.maneuver_indice[i]] for i in 1:num_knots(E)-1]
end

