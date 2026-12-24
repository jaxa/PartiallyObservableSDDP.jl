"""
    ADVector{T}

A cache of vectors that makes it easier to use ForwardDiff. A vector of the desired
type is extracted by indexing:

    vec = adv[eltype(x)]

Since ForwardDiff Duals are parameterized on the chunk size, this type will store any
number of vectors for different chunk sizes. A new vector of duals will be automatically
created (once) if it doesn't exist yet.

For best performance (by avoiding type-instability), annotate the indexing operation:

    vec = adv[T]::Vector{T}

While the annotation could have been included in the indexing operation itself, some
benchmark results found it significantly faster to apply the annotation at the call site.

# Constructor

    ADVector{T}(n)

where `n` is the size of the vectors, and `T` is the numeric type (typically `Float64`).
"""
struct ADVector{T}
    v::Vector{T}
    d::Dict{DataType,Any}
    function ADVector{T}(n::Integer) where {T}
        new{T}(zeros(T,n), Dict{DataType,Any}())
    end

    # Copy constructor
    # Does a deep copy of the cache dictionary
    function ADVector(adv::ADVector{T}) where T
        new{T}(copy(adv.v), deepcopy(adv.d))
    end
end
function Base.getindex(adv::ADVector{T}, ::Type{<:Number}) where {T}
    adv.v
end
function Base.getindex(adv::ADVector{T}, ::Type{D}) where {T, D<:ForwardDiff.Dual}
    return get!(adv.d, D) do
        zeros(D, length(adv.v))
    end
end

########################################
# Explicit Methods
########################################

"""
    Euler

Explicit Euler integration:

```math
x_{k+1} = x_k + h f(x_k, u_k)
```
where ``h`` is the time step.

!!! warning
    In general, explicit Euler integration **SHOULD NOT BE USED!** It is the worst possible
    integration method since it is very inaccurate and can easily go unstable.
"""
struct Euler <: Explicit
    Euler(n::Integer, m::Integer) = new()
end

@doc raw"""
    RK3

A third-order explicit Runge-Kutta method:

```math
\begin{aligned}
&k_1 = f(x_k, u_k, t) h \\
&k_2 = f(x_k + \frac{1}{2} k_1, u_k, t + \frac{1}{2} h) h \\
&k_3 = f(x_k - k_1 + 2 k_2, u_k, t + h) h \\
&x_{k+1} = x_k + \frac{1}{6} (k_1 + 4 k_2 + k_3)
\end{aligned}
```
"""
struct RK3 <: Explicit
    k1::ADVector{Float64}
    k2::ADVector{Float64}
    k3::ADVector{Float64}
    A::Vector{Matrix{Float64}}
    B::Vector{Matrix{Float64}}
    dA::Vector{Matrix{Float64}}
    dB::Vector{Matrix{Float64}}
end
function RK3(n::Integer, m::Integer)
    k1, k2 = ADVector{Float64}(n), ADVector{Float64}(n)
    k3 = ADVector{Float64}(n)
    A = [zeros(n, n) for i = 1:3]
    B = [zeros(n, m) for i = 1:3]
    dA = [zeros(n, n) for i = 1:3]
    dB = [zeros(n, m) for i = 1:3]
    RK3(k1, k2, k3, A, B, dA, dB)
end

@doc raw"""
    RK4

The classic fourth-order explicit Runge-Kutta method.

```math
\begin{aligned}
& k_1 = f(x_k, u_k, t) h \\
& k_2 = f(x_k + \frac{1}{2} k_1, u_k, t + \frac{1}{2} h) h \\
& k_3 = f(x_k + \frac{1}{2} k_2, u_k, t + \frac{1}{2} h) h \\
& k_4 = f(x_k +  k_3, u_k, t + h) h \\
& x_{k+1} = x_k + \frac{1}{6}(k_1 + 2k_2 + 2k_3 + k_4)
\end{aligned}
```
"""
struct RK4 <: Explicit
    k1::ADVector{Float64}
    k2::ADVector{Float64}
    k3::ADVector{Float64}
    k4::ADVector{Float64}
    A::Vector{Matrix{Float64}}
    B::Vector{Matrix{Float64}}
    dA::Vector{Matrix{Float64}}
    dB::Vector{Matrix{Float64}}
end
function RK4(n::Integer, m::Integer)
    k1, k2 = ADVector{Float64}(n), ADVector{Float64}(n)
    k3, k4 = ADVector{Float64}(n), ADVector{Float64}(n)
    A = [zeros(n, n) for i = 1:4]
    B = [zeros(n, m) for i = 1:4]
    dA = [zeros(n, n) for i = 1:4]
    dB = [zeros(n, m) for i = 1:4]
    RK4(k1, k2, k3, k4, A, B, dA, dB)
end
function getks(int::RK4, ::Type{T}) where {T}
    return (
        int.k1[T],
        int.k2[T],
        int.k3[T],
        int.k4[T],
    )
end

function integrate(::RK4, model, x, u, t, h)
    k1 = dynamics(model, x, u, t) * h
    k2 = dynamics(model, x + k1 / 2, u, t + h / 2) * h
    k3 = dynamics(model, x + k2 / 2, u, t + h / 2) * h
    k4 = dynamics(model, x + k3, u, t + h) * h
    x + (k1 + 2k2 + 2k3 + k4) / 6
end

function integrate!(int::RK4, model, xn, x, u, t, h)
    T = eltype(xn)
    k1, k2, k3, k4 = getks(int, T)
    dynamics!(model, k1, x, u, t)
    @. xn = x + k1 * h / 2
    dynamics!(model, k2, xn, u, t + h / 2)
    @. xn = x + k2 * h / 2
    dynamics!(model, k3, xn, u, t + h / 2)
    @. xn = x + k3 * h
    dynamics!(model, k4, xn, u, t + h)
    @. xn = x + h * (k1 + 2k2 + 2k3 + k4) / 6
    return nothing
end

"""
    DiffEq{M,T} <: Explicit

A struct holding settings and solvers for ODE integration.
- `M`: Type of ODE solver method
- `T`: Floating-point type for tolerance values
"""
struct DiffEq{M,T,I,ID,ID2,RA} <: Explicit
    method::M
    reltol::T
    abstol::T
    maxiters::Int
    verbose::Bool
    is_impulsive::Bool
    integrator::I
    integrator_dual::ID
    integrator_dual2::ID2
    # Cached in-place ODE problems use FullSpecialize: AutoSpecialize tries to
    # wrap our untagged and nested Dual inputs in another, incompatible tag.
    # Extra cached integrators keyed by (eltype(x), eltype(u)). The
    # construction-time dual integrators are specialized for the full-width
    # ForwardDiff seeds produced by `make_dual_split` (N = n + m partials);
    # chunked AD sweeps (input dimension above `DEFAULT_CHUNK_SIZE`) call
    # `integrate!` with narrower Dual widths (the chunk width and its tail
    # remainder), and an ODE integrator cache can only be `reinit!`ed with the
    # exact element type it was built for. Each new element-type pair lazily
    # builds and caches its own integrator here.
    dual_cache::Dict{Any,Any}
    cache_lock::ReentrantLock
    # The component adapters of the model this integrator was built for
    # (`_ReturnODEAdapters`), which the return-value integration binds its
    # inputs with.
    return_adapters::RA
end

"""
    _ReturnODEAdapters{D}

The state and control adapters of a model of type `D` with the given
dimensions, for `_ComponentReturnODEFunction`. Built from the model layout
once, when the integrator is built: the layout of the default `model_layout`
is assembled from the dimensions at run time, so building the adapters at
every integration would allocate and dispatch at run time.
"""
struct _ReturnODEAdapters{D,X,U}
    state_dim::Int
    control_dim::Int
    state_adapter::X
    control_adapter::U
end
function _ReturnODEAdapters(model::D) where {D}
    layout = storage_layout(model)
    states, inputs = ComponentStorageAdapter(layout.states), ComponentStorageAdapter(layout.inputs)
    return _ReturnODEAdapters{D,typeof(states),typeof(inputs)}(state_dim(model), control_dim(model),
        states, inputs)
end

_copy_diffeq_cache(::Nothing, int::DiffEq, method, dictionary::IdDict) = nothing

function Base.deepcopy_internal(int::DiffEq, dictionary::IdDict)
    haskey(dictionary, int) && return dictionary[int]
    method = Base.deepcopy_internal(int.method, dictionary)
    copied = DiffEq(
        method,
        int.reltol,
        int.abstol,
        int.maxiters,
        int.verbose,
        int.is_impulsive,
        _copy_diffeq_cache(int.integrator, int, method, dictionary),
        _copy_diffeq_cache(int.integrator_dual, int, method, dictionary),
        _copy_diffeq_cache(int.integrator_dual2, int, method, dictionary),
        Dict{Any,Any}(),
        ReentrantLock(),
        int.return_adapters,
    )
    dictionary[int] = copied
    return copied
end

"""
    DiffEq(model::AbstractContinuousDynamics, args...; kwargs...)

Initialize an ODE integrator for a AbstractContinuousDynamics model.

# Arguments
- `model`: Continuous dynamics model
- `method`: ODE solver algorithm
- `reltol`, `abstol`: Relative and absolute tolerance
- `maxiters`: Maximum number of iterations
- `verbose`: Whether to display detailed output
- `x0`, `u0`: Initial state and control (used for `InPlace` mode)
"""
function DiffEq(model::AbstractContinuousDynamics;
                method=Vern7(), reltol=1e-10, abstol=1e-10, maxiters=10000, verbose=false, x0=nothing, u0=nothing, sig=StaticReturn(), is_impulsive=false)
    # Get state and control dimensions
    n, m = dims(model)

    # Initialize integrators for regular, first-derivative, and second-derivative calculations
    if sig == InPlace()
        # Bind declared state/input blocks for cached in-place integrators.
        _x0 = prepare_initial_state(model, x0, n)
        _u0 = prepare_initial_control(model, u0, m)
        integrator, integrator_dual, integrator_dual2 = initialize_integrators(
            model, _x0, _u0, is_impulsive, method, reltol, abstol, maxiters, verbose)
    else
        integrator, integrator_dual, integrator_dual2 = nothing, nothing, nothing
    end

    # Create struct with explicitly specified type parameters
    adapters = _ReturnODEAdapters(model)
    return DiffEq{typeof(method),typeof(reltol),typeof(integrator),typeof(integrator_dual),
            typeof(integrator_dual2),typeof(adapters)}(
        method, reltol, abstol, maxiters, verbose, is_impulsive,
        integrator, integrator_dual, integrator_dual2,
        Dict{Any,Any}(), ReentrantLock(), adapters)
end

"""
    prepare_initial_state(model, x0, n)

Prepare initial state using the model-declared storage layout.
"""
function prepare_initial_state(model::AbstractContinuousDynamics, x0, n)
    if x0 === nothing
        return component_storage(zeros(n), storage_layout(model).states)
    else
        return copy(x0)
    end
end

"""
    prepare_initial_control(model, u0, m)

Prepare initial control using the model-declared storage layout.
"""
function prepare_initial_control(model::AbstractContinuousDynamics, u0, m)
    if u0 === nothing
        return component_storage(zeros(m), storage_layout(model).inputs)
    else
        return copy(u0)
    end
end

# Restore the caller's state storage after a return-value ODE evaluation.
_ode_state_like(template::StaticVector, values) = SVector{length(template)}(values)
_ode_state_like(template::ComponentArray, values) =
    ComponentArray(collect(values), ComponentArrays.getaxes(template))
_ode_state_like(template::AbstractVector, values) = collect(values)

"""
    initialize_integrators(model, x0, u0, method, reltol, abstol, maxiters, verbose)

Initialize integrators for regular, first-derivative, and second-derivative calculations.
"""
function initialize_integrators(model::AbstractContinuousDynamics, x0, u0, is_impulsive,
        method, reltol, abstol, maxiters, verbose)
    function initialize_one(x, u)
        control = model_ode_control(model, u, is_impulsive)
        f! = model_ode_function(model, x, control)
        problem = ODEProblem{true,SciMLBase.FullSpecialize}(f!, x, (0.0, 0.01), control)
        return SciMLBase.init(problem, method; reltol, abstol, maxiters, verbose,
            save_everystep=false, save_start=false, save_end=true, dense=false, calck=false)
    end
    integrator = initialize_one(x0, u0)
    x_dual, u_dual, x_dual2, u_dual2 = make_dual_split(x0, u0)
    integrator_dual = initialize_one(x_dual, u_dual)
    integrator_dual2 = initialize_one(x_dual2, u_dual2)
    return integrator, integrator_dual, integrator_dual2
end

struct _ComponentReturnODEFunction{D,X,U,H}
    model::D
    state_adapter::X
    control_adapter::U
    step::H
end

function _ComponentReturnODEFunction(model, step)
    # Layouts are fixed for one solve. Keep only immutable metadata in the
    # callback so evaluations can bind arbitrary scalar types without sharing
    # mutable state, including nested AD and concurrent solves.
    layout = storage_layout(model)
    return _ComponentReturnODEFunction(model,
        ComponentStorageAdapter(layout.states),
        ComponentStorageAdapter(layout.inputs), step)
end
_ComponentReturnODEFunction(model, adapters::_ReturnODEAdapters, step) =
    _ComponentReturnODEFunction(model, adapters.state_adapter, adapters.control_adapter, step)

function _ode_component_input(values::AbstractVector, adapter::ComponentStorageAdapter)
    if _immutable_static_storage(values)
        length(values) == adapter.dimension || throw(DimensionMismatch(
            "vector length does not match declared blocks"))
        # Return-value dynamics only read their inputs. Preserve static storage
        # and its scalar type instead of copying it at every Runge-Kutta stage.
        return ComponentArray(_component_storage_data(values), adapter.axes)
    end
    return component_storage(values, adapter)
end

function (f::_ComponentReturnODEFunction)(value, control, epoch)
    z = ComponentKnotPoint(
        _ode_component_input(value, f.state_adapter),
        _ode_component_input(control, f.control_adapter), epoch, f.step)
    derivative = try
        dynamics(f.model, z)
    catch error
        (error isa MethodError || error isa NotImplementedError) || rethrow()
        # Preserve writable, strided storage for the in-place fallback. The
        # ordinary component_storage API deliberately retains this contract.
        z = ComponentKnotPoint(
            component_storage(value, f.state_adapter),
            component_storage(control, f.control_adapter), epoch, f.step)
        if _immutable_static_storage(value) || _immutable_static_storage(control)
            # A return-value model can require dense backing storage (for
            # example, a method specialized on Vector). Retry its original
            # input representation before falling back to dynamics!.
            try
                return _ode_state_like(value, dynamics(f.model, z))
            catch retry_error
                (retry_error isa MethodError || retry_error isa NotImplementedError) || rethrow()
            end
        end
        output = similar(state(z))
        dynamics!(f.model, output, z)
        output
    end
    return _ode_state_like(value, derivative)
end

function _fresh_return_integration(int::DiffEq, f, x, u, t, h)
    problem = ODEProblem{false}(f, x, (t, t + h), u)
    solution = SciMLBase.solve(problem, int.method;
        reltol=int.reltol, abstol=int.abstol, maxiters=int.maxiters, verbose=int.verbose,
        save_everystep=false, save_start=false, save_end=true, dense=false, calck=false)
    return solution.u[end]
end

# A leased cache belongs to one call, even if that task yields or migrates to
# another thread. Idle entries are shared by compatible stages, not stored once
# per stage: retaining nested-dual integrators at every shooting node is costly.
# The callback field is concretely typed; a `Union{Nothing,F}` field would store
# the callback boxed and allocate at every integration (an idle entry keeps the
# callback of its last call).
mutable struct _ReusableReturnODEFunction{F}
    callback::F
end
@inline (f::_ReusableReturnODEFunction)(x, control::Base.RefValue, t) = f.callback(x, control[], t)

# The arguments and the result of one leased integration, with the types the
# caller knows (the type of the integrator is not inferred). The caller writes
# them here and calls the solve with the cache alone, a heap object; a runtime
# dispatch with the state and control as arguments would box them. `settings` are
# those the integrator was built with (`_return_ode_settings`).
mutable struct _ReturnODEInputs{F,X,U,T,H,S}
    f::F
    x::X
    u::U
    t::T
    h::H
    result::X
    const settings::S
end

mutable struct _ReturnODECache{F,I,P}
    function_holder::_ReusableReturnODEFunction{F}
    integrator::I
    inputs::P
end

_return_ode_settings(int, h) = (int.method, int.reltol, int.abstol, int.maxiters, int.verbose, h > zero(h))

# Idle caches by the types of their inputs (the callback, state, control,
# time, step and settings); an entry also matches the settings. A type is the
# key; a tuple of types and values would be boxed at every lookup.
const _RETURN_ODE_POOLS = IdDict{Any,Vector{Any}}()
const _RETURN_ODE_POOL_LOCK = ReentrantLock()

@generated _return_ode_inputs_type(f, x, u, t, h, settings) = _ReturnODEInputs{f, x, u, t, h, settings}

# Lock and unlock directly: the do-block form of `lock` builds a closure.
function _take_return_ode_cache(::Type{P}, settings) where {P<:_ReturnODEInputs}
    lock(_RETURN_ODE_POOL_LOCK)
    try
        entries = get(_RETURN_ODE_POOLS, P, nothing)
        entries === nothing && return nothing
        for i in lastindex(entries):-1:firstindex(entries)
            entry = entries[i]
            if (entry.inputs::P).settings == settings
                deleteat!(entries, i)
                return entry
            end
        end
        return nothing
    finally
        unlock(_RETURN_ODE_POOL_LOCK)
    end
end

function _release_return_ode_cache!(::Type{P}, cache) where {P<:_ReturnODEInputs}
    lock(_RETURN_ODE_POOL_LOCK)
    try
        entries = get(_RETURN_ODE_POOLS, P, nothing)
        if entries === nothing
            entries = Any[]
            _RETURN_ODE_POOLS[P] = entries
        end
        length(entries) < Threads.maxthreadid() && push!(entries, cache)
    finally
        unlock(_RETURN_ODE_POOL_LOCK)
    end
    return nothing
end

function _build_return_ode_cache(int, f::F, x, u, t, h) where F
    holder = _ReusableReturnODEFunction{F}(f)
    # reinit!'s initial-step estimator reads sol.prob.p, while RK stages read
    # integrator.p. Share a mutable holder so both see the current control when
    # a cache moves between stages (also for nested-dual controls).
    problem = ODEProblem{false}(holder, x, (t, t + h), Ref(u))
    integrator = SciMLBase.init(problem, int.method;
        reltol=int.reltol, abstol=int.abstol, maxiters=int.maxiters, verbose=int.verbose,
        dtmax=abs(h), save_everystep=false, save_start=false, save_end=true,
        dense=false, calck=false)
    settings = _return_ode_settings(int, h)
    inputs = _return_ode_inputs_type(f, x, u, t, h, settings)(f, x, u, t, h, x, settings)
    return _ReturnODECache(holder, integrator, inputs)
end

# The integration of the cache's inputs into `inputs.result`.
function _solve_return_ode_cache!(cache::_ReturnODECache)
    inputs = cache.inputs
    t, h = inputs.t, inputs.h
    cache.function_holder.callback = inputs.f
    integrator = cache.integrator
    # Set the new control and callback before reinit! recomputes the initial RHS.
    integrator.p[] = inputs.u
    # init normalizes dtmax to the integration direction. Direct option updates
    # must keep that sign, including reverse-time solves.
    integrator.opts.dtmax = h
    # Vern7 is not FSAL: its steps write the stage vector `k` before reading it,
    # and otherwise only dense output reads it, which these integrators do not
    # keep (dense=false, calck=false). Re-initializing its cache would only
    # reset `k` to a new zero vector, an allocation per integration. Tsit5
    # (FSAL) re-evaluates its first stage there.
    reinit_cache = !(first(inputs.settings) isa Vern7)
    SciMLBase.reinit!(integrator, inputs.x; t0=t, tf=t+h, erase_sol=true,
        reset_dt=true, reinit_cache)
    SciMLBase.solve!(integrator)
    inputs.result = integrator.sol.u[end]
    return nothing
end

function _cached_return_integration(int, f::F, x::X, u::U, t::T, h::H) where {F,X,U,T,H}
    settings = _return_ode_settings(int, h)
    P = _return_ode_inputs_type(f, x, u, t, h, settings)
    cache = _take_return_ode_cache(P, settings)
    if cache === nothing
        cache = _build_return_ode_cache(int, f, x, u, t, h)
    end
    inputs = cache.inputs::P
    inputs.f = f
    inputs.x = x
    inputs.u = u
    inputs.t = t
    inputs.h = h
    completed = false
    local result
    try
        _solve_return_ode_cache!(cache)
        # Read before the cache returns to the pool: another task can lease it
        # (and overwrite its inputs and result) as soon as it is back.
        result = inputs.result
        completed = true
    finally
        # An exception can interrupt integrator initialization. Discard that
        # entry rather than returning a partially initialized cache to the pool.
        completed && _release_return_ode_cache!(P, cache)
    end
    return result
end

function integrate(int::DiffEq{M,T,I,ID,ID2}, model, x, u, t, h) where {M,T,I,ID,ID2}
    # The native STM/STT path uses immutable static states and controls. Other
    # storage types and algorithms use `_fresh_return_integration` below:
    # mutable results must not alias a pooled integrator, and backend
    # reinitialization contracts differ.
    if x isa SVector && u isa SVector && int.method isa Union{Vern7,Tsit5} &&
            isfinite(h) && !iszero(h)
        # The adapters of the integrator's model, unless another model is
        # integrated. The state has the type of x either way.
        adapters = int.return_adapters
        if adapters isa _ReturnODEAdapters{typeof(model)} &&
                adapters.state_dim == state_dim(model) && adapters.control_dim == control_dim(model)
            f = _ComponentReturnODEFunction(model, adapters, h)
            return _cached_return_integration(int, f, x, u, t, h)
        end
        return _cached_return_integration(int, _ComponentReturnODEFunction(model, h), x, u, t, h)
    end
    return _fresh_return_integration(int, _ComponentReturnODEFunction(model, h), x, u, t, h)
end

