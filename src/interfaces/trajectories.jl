"""
    AbstractTrajectory

An abstract representation of a state and control trajectory.

| **Required methods**  | **Brief description**  |
|:--------------------- |:---------------------- |
| `getstate(Z, t)` | Get the state at time `t`. |
| `getcontrol(Z, t)` | Get the control at time `t`. |
| `getinitialtime(Z)` | Get the initial time of the trajectory. |
| `getfinaltime(Z)` | Get the final time of the trajectory. |
"""
abstract type AbstractTrajectory end

"""
    SampledTrajectory(X, U; t0=0.0, dt)
    SampledTrajectory(X, U; t0=0.0, tf)

Trajectory of knot points built from vectors of states `X` and controls `U`
(`SVector`s). Give the time step `dt` (a number or a vector of the N − 1
intervals) or the final time `tf`. It supports iteration and indexing;
`state(Z[k])` reads the state at knot `k`. See
[`IntegratedMap`](@ref PartiallyObservableSDDP.IntegratedMap) for an example.
"""
struct SampledTrajectory{n,m,T,KP} <: AbstractTrajectory
    data::Vector{KP}
    times::Vector{T}
    function SampledTrajectory(Z::Vector{<:AbstractKnotPoint{n,m,<:Any,T}}) where {n,m,T}
        times = zeros(T, length(Z))
        for k = 1:length(Z)
            times[k] = time(Z[k])
        end
        new{n,m,T,eltype(Z)}(Z, times)
    end
end

#############################################
# Iteration and Indexing
#############################################
@inline Base.iterate(Z::SampledTrajectory) = iterate(Z.data)
@inline Base.iterate(Z::SampledTrajectory, k::Int) = iterate(Z.data, k)
Base.keys(Z::SampledTrajectory) = Base.keys(Z.data)
Base.IteratorSize(Z::SampledTrajectory) = Base.HasLength()
Base.IteratorEltype(Z::SampledTrajectory) = Base.IteratorEltype(Z.data)
@inline Base.eltype(Z::SampledTrajectory) = eltype(Z.data)
@inline Base.length(Z::SampledTrajectory) = length(Z.data)
@inline Base.getindex(Z::SampledTrajectory, i) = Z.data[i]
@inline Base.firstindex(Z::SampledTrajectory) = 1
@inline Base.lastindex(Z::SampledTrajectory) = lastindex(Z.data)

#############################################
# Constructors
#############################################

function SampledTrajectory{Nx,Nu}(X::Vector, U::Vector; kwargs...) where {Nx, Nu}
    N = length(X)
    if !haskey(kwargs, :tf) && !haskey(kwargs, :dt)
        error("Must specify either the time step or the total time.")
    end
    if haskey(kwargs, :N) && kwargs[:N] != N
        error("Specified an N inconsistent with the number of state vectors.")
    end
    times = _gettimeinfo(; N=N, kwargs...)
    dt = diff(times)
    Z = [KnotPoint{Nx,Nu}(length(X[k]), length(U[k]), [X[k]; U[k]], times[k], dt[k]) for k = 1:N-1]
    if length(U) == length(X)
        push!(Z, KnotPoint{Nx,Nu}(length(X[end]), length(U[end]), [X[end]; U[end]], times[N], Inf))
    else
        push!(Z, KnotPoint{Nx,Nu}(length(X[end]), length(U[end]), [X[end]; U[end]*0], times[N], 0.0))
    end
    return SampledTrajectory(Z)
end

function SampledTrajectory(X::Vector{<:StaticVector{Nx}}, U::Vector{<:StaticVector{Nu}};
              kwargs...) where {Nx,Nu}
    SampledTrajectory{Nx,Nu}(X, U; kwargs...)
end

function SampledTrajectory(X::Vector{<:ComponentVector}, U::Vector{<:ComponentVector}, use_static::Bool;
    kwargs...)
    N = length(X)
    if !haskey(kwargs, :tf) && !haskey(kwargs, :dt)
        error("Must specify either the time step or the total time.")
    end
    if haskey(kwargs, :N) && kwargs[:N] != N
        error("Specified an N inconsistent with the number of state vectors.")
    end
    times = _gettimeinfo(; N=N, kwargs...)
    dt = diff(times)
    Z = [ComponentKnotPoint(X[k], U[k], times[k], dt[k]; use_static=use_static) for k = 1:N-1]
    if length(U) == length(X)
        push!(Z, ComponentKnotPoint(X[end], U[end], times[N], Inf; use_static=use_static))
    else
        push!(Z, ComponentKnotPoint(X[end], U[end]*0, times[N], 0.0; use_static=use_static))
    end
    return SampledTrajectory(Z)
end

#############################################
# Getters
#############################################
knotpointtype(Z::SampledTrajectory{<:Any,<:Any,<:Any,KP}) where KP = KP
has_terminal_control(Z::SampledTrajectory) = !iszero(timestep(Z[end]))
state_dim(Z::SampledTrajectory, k::Integer) = state_dim(Z[k])
control_dim(Z::SampledTrajectory, k::Integer) = control_dim(Z[k])
dims(Z::SampledTrajectory) = (state_dim.(Z), control_dim.(Z), length(Z))

"""
    eachcontrol(Z)

Get the range of indices for valid controls.
"""
eachcontrol(Z::SampledTrajectory) = has_terminal_control(Z) ? Base.OneTo(length(Z)) : Base.OneTo(length(Z)-1)

"""
    times(Z)

Get a vector of times for the entire trajectory.
"""
function times(Z::SampledTrajectory)
    [time(z) for z in Z]
end

#############################################
# Setters
#############################################
"""
    setstates!(Z, X)

Set the states of a trajectory `Z`, where `X` can be a vector of vectors or a matrix
of size `(n,N)`.
"""
function setstates!(Z::SampledTrajectory, X)
    for k in eachindex(Z)
        setstate!(Z[k], X[k])
    end
end

function setstates!(Z::SampledTrajectory, X::AbstractMatrix)
    for k in eachindex(Z)
        setstate!(Z[k], view(X, :, k))
    end
end

"""
    setcontrols!(Z, U)

Set the controls of a trajectory `Z`, where `U` can be a vector of vectors or a matrix
of size `(m,N)` or a single vector of size `(m,)`, which will be copied to all the
time steps.
"""
function setcontrols!(Z::SampledTrajectory, U)
    for k in eachcontrol(Z)
        setcontrol!(Z[k], U[k])
    end
end

#############################################
# Copying and Comparison
#############################################

function Base.copy(Z::SampledTrajectory{Nx,Nu,T,ComponentKnotPoint{Nx,Nu,V,T,Tx,Tu}}) where {Nx,Nu,V,T,Tx<:ComponentVector,Tu<:ComponentVector}
    USE_STATIC = V <: StaticVector
    SampledTrajectory([ComponentKnotPoint(deepcopy(state(z)), deepcopy(control(z)), z.t, z.dt; use_static = USE_STATIC) for z in Z])
end

function Base.isapprox(Z1::SampledTrajectory, Z2::SampledTrajectory)
    all(zs->zs[1] ≈ zs[2], zip(Z1,Z2))
end

function Base.copyto!(Z::SampledTrajectory{Nx,Nu,T,ComponentKnotPoint{Nx,Nu,V,T,Tx,Tu}},
                    Z0::SampledTrajectory{Nx,Nu,T,ComponentKnotPoint{Nx,Nu,V,T,Tx,Tu}}) where {Nx,Nu,V,T,Tx<:ComponentVector,Tu<:ComponentVector}
    @assert length(Z) == length(Z0)
    N = length(Z)
    for k = 1:N-1
        copyto!(Z[k].x, Z0[k].x)
        copyto!(Z[k].u, Z0[k].u)
        Z[k].t = Z0[k].t
        Z[k].dt = Z0[k].dt
    end
    if is_terminal(Z[end])
        setstate!(Z[end], state(Z0[end]))
    else
        copyto!(Z[N].x, Z0[N].x)
    end
    Z[N].t = Z0[N].t
    Z[N].dt = Z0[N].dt
    Z
end

#############################################
# Misc
#############################################
function _gettimeinfo(;t0=0.0, tf=NaN, dt=NaN, N=0)
    if dt isa Vector
        return _gettimeinfo(dt, t0=t0, tf=tf, N=N)
    end
    Deltat = zero(t0)
    if isnan(tf) + isnan(dt) + (N == 0) > 1
        error("Must specify at least two of the following: dt, tf, N")
    end

    # Given tf, dt
    if (N==0) && !isnan(tf) && !isnan(dt)
        N = round(Int, tf / dt + 1)
        Deltat = tf - t0
        dt = Deltat / (N - 1)
    end

    # Given N, tf
    if !isnan(tf) && isnan(dt)
        dt = (tf - t0) / (N-1)
    end

    # Given N, dt
    if !isnan(dt) && isnan(tf)
        tf = t0 +  dt * (N - 1)
    end
    Deltat = tf - t0

    # Check consistency
    @assert tf ≈ t0 + dt * (N-1) "Inconsistent time step and final time."
    @assert dt ≈ Deltat / (N - 1) "Inconsistent time step and trajectory length., dt=$dt ≠ $(Deltat / (N - 1))"
    return range(t0, tf, length=N)
end

function _gettimeinfo(dt::AbstractVector; t0=0, tf=NaN, N=0)
    if (N == 0)
        N = length(dt) + 1
    end
    if isnan(tf)
        tf = sum(dt) + t0
    end
    Deltat = tf - t0
    @assert length(dt) == N-1 "Time step vector must have length of N-1, got $(length(dt)) with N=$N."
    @assert Deltat ≈ sum(dt) "Elapsed time ($Deltat) must be equal to the sum of the time steps (got $(sum(dt)))."
    return [t0; cumsum(dt).+t0]
end

#~~~~~~~~~~~~~~~~~~~~~~~~~~ FUNCTIONS ON TRAJECTORIES ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

"""
    rollout!(sig, model, Z, x0=state(Z[1]))

Propagate the state `x0` through the trajectory `Z` with the discrete map
`model` (or a vector of maps, one per interval), using the controls stored in
`Z`. `sig` is [`StaticReturn`](@ref)`()` or [`InPlace`](@ref)`()`.
"""
function rollout!(sig::FunctionSignature, model::AbstractDiscreteMap, Z::AbstractTrajectory, x0=state(Z[1]))
    setstate!(Z[1], x0)
    for k = 2:length(Z)
        propagate_dynamics!(sig, model, Z[k], Z[k-1])
    end
end

function rollout!(sig::FunctionSignature, model::Vector{<:AbstractDiscreteMap}, Z::AbstractTrajectory, x0=state(Z[1]))
    setstate!(Z[1], x0)
    for k = 2:length(Z)
        propagate_dynamics!(sig, model[k-1], Z[k], Z[k-1])
    end
end
