abstract type AbstractSolverOptions{T<:Real} end
abstract type AbstractSolverStats{T} end

# Configuration containers are owned by the solver. Callbacks keep their
# identity so that captured loggers, channels and notification targets remain
# connected to the caller.
function _copy_solver_options(opts::AbstractSolverOptions)
    O = typeof(opts)
    result = O(ntuple(i -> getfield(opts, i), fieldcount(O))...)
    memo = IdDict{Any,Any}(opts => result)
    for key in fieldnames(O)
        value = getfield(opts, key)
        if !(value isa Function || endswith(String(key), "_callback"))
            setfield!(result, key, Base.deepcopy_internal(value, memo))
        end
    end
    return result
end

"""
    set_options!(opts::AbstractSolverOptions; kwargs...)
    set_options!(solver::AbstractSolver; opts...)

Set solver options via keyword arguments, supporting either solvers or solver option
types directly. Will set any and all options that match the provided arguments. For
example, `set_options!(solver::ALSolver, constraint_tolerance=1e-4)` will set the
constraint tolerance option of the Augmented Lagrangian solver. An option name that
the options type does not have raises an `ArgumentError`.

For the DDP and AL solvers, `dynamics_expansion_order` selects storage at
construction. Changing it requires rebuilding the solver. Full-belief maps in the
solver's private stage batch receive matching derivative storage automatically;
the input problem and its models are unchanged.

`verbose` is an integer log level. The DDP solver prints one line per iteration
from level 3. The Augmented Lagrangian solver prints one line per outer iteration
from level 2 and adds the inner DDP iterations from level 5.
"""
function set_options!(opts::OPT; d...) where OPT <: AbstractSolverOptions
    candidate = _copy_solver_options(opts)
    for (key,val) in pairs(d)
        if hasfield(OPT, key)
            val = convert(fieldtype(OPT, key), val)
            setfield!(candidate, key, val)
        else
            throw(ArgumentError("Unknown option $(repr(key)) for $(nameof(OPT))."))
        end
    end
    validate_options!(candidate)
    for key in fieldnames(OPT)
        setfield!(opts, key, getfield(candidate, key))
    end
    return opts
end

function validate_options!(opts::AbstractSolverOptions)
    for field in (:constraint_tolerance, :cost_tolerance, :cost_tolerance_intermediate,
                  :gradient_tolerance, :gradient_tolerance_intermediate,
                  :dual_tolerance, :complementarity_tolerance, :step_tolerance,
                  :projected_newton_tolerance,
                  :projected_newton_active_set_tolerance)
        if hasproperty(opts, field)
            value = getproperty(opts, field)
            isfinite(value) && value >= zero(value) ||
                throw(ArgumentError("$(field) must be finite and nonnegative."))
        end
    end
    for field in (:iterations, :iterations_inner, :iterations_outer,
                  :iterations_linesearch, :trust_region_max_iterations)
        if hasproperty(opts, field)
            getproperty(opts, field) > 0 ||
                throw(ArgumentError("$(field) must be positive."))
        end
    end
    if hasproperty(opts, :dynamics_expansion_order)
        getproperty(opts, :dynamics_expansion_order) in (1, 2) ||
            throw(ArgumentError("dynamics_expansion_order must be 1 or 2."))
    end
    if hasproperty(opts, :constraint_expansion_order)
        getproperty(opts, :constraint_expansion_order) in (1, 2) ||
            throw(ArgumentError("constraint_expansion_order must be 1 or 2."))
    end
    trust_region_fields = (
        :trust_region_radius,
        :trust_region_radius_min,
        :trust_region_radius_max,
    )
    if all(field -> hasproperty(opts, field), trust_region_fields)
        radius = getproperty(opts, :trust_region_radius)
        radius_min = getproperty(opts, :trust_region_radius_min)
        radius_max = getproperty(opts, :trust_region_radius_max)
        zero(radius_min) < radius_min <= radius <= radius_max ||
            throw(ArgumentError(
                "Trust-region radii must satisfy " *
                "0 < trust_region_radius_min ≤ trust_region_radius ≤ trust_region_radius_max.",
            ))
    end
    if hasproperty(opts, :penalty_update_threshold)
        threshold = getproperty(opts, :penalty_update_threshold)
        zero(threshold) < threshold <= one(threshold) ||
            throw(ArgumentError("penalty_update_threshold must lie in (0, 1]."))
    end
    if hasproperty(opts, :control_scaling_strategy)
        strategy = getproperty(opts, :control_scaling_strategy)
        strategy in (:block_relative, :jacobi_geomean, :jacobi_block_geomean) ||
            throw(ArgumentError(
                "control_scaling_strategy must be :block_relative, :jacobi_geomean, " *
                "or :jacobi_block_geomean.",
            ))
    end
    if hasproperty(opts, :control_scaling_application)
        application = getproperty(opts, :control_scaling_application)
        application in (:policy, :feedforward) || throw(ArgumentError(
            "control_scaling_application must be :policy or :feedforward.",
        ))
        if application === :feedforward &&
                hasproperty(opts, :svd_backward_pass) &&
                getproperty(opts, :svd_backward_pass)
            throw(ArgumentError(
                "control_scaling_application=:feedforward is not supported " *
                "with svd_backward_pass=true.",
            ))
        end
    end
    if hasproperty(opts, :control_scaling_power)
        power = getproperty(opts, :control_scaling_power)
        isfinite(power) && power > zero(power) || throw(ArgumentError(
            "control_scaling_power must be finite and positive.",
        ))
    end
    if hasproperty(opts, :control_scaling_min) &&
            hasproperty(opts, :control_scaling_max)
        lower = getproperty(opts, :control_scaling_min)
        upper = getproperty(opts, :control_scaling_max)
        isfinite(lower) && isfinite(upper) && zero(lower) < lower <= upper ||
            throw(ArgumentError(
                "control scaling bounds must satisfy 0 < min <= max.",
            ))
    end
    return opts
end

function normalize_scale_matrix(scale, ::Type{T}, dimension::Integer, name::Symbol) where T
    dimension >= 0 || throw(ArgumentError("$(name) dimension must be nonnegative."))
    matrix = if scale isa Real
        isfinite(scale) && scale > zero(scale) ||
            throw(ArgumentError("$(name) scalar must be finite and positive."))
        Matrix{T}(I, dimension, dimension) .* T(scale)
    elseif scale isa AbstractMatrix
        isempty(scale) && return Matrix{T}(I, dimension, dimension)
        size(scale) == (dimension, dimension) ||
            throw(DimensionMismatch("$(name) must have size ($(dimension), $(dimension)); got $(size(scale))."))
        Matrix{T}(scale)
    else
        throw(ArgumentError("$(name) must be a positive scalar or square matrix."))
    end
    isdiag(matrix) || throw(ArgumentError("$(name) must be diagonal."))
    all(value -> isfinite(value) && value > zero(value), diag(matrix)) ||
        throw(ArgumentError("$(name) diagonal entries must be finite and positive."))
    return matrix
end

function normalize_control_scale!(opts::AbstractSolverOptions, ::Type{T}, dimension::Integer) where T
    hasproperty(opts, :control_trust_region_scale) || return opts
    setproperty!(opts, :control_trust_region_scale, normalize_scale_matrix(
        getproperty(opts, :control_trust_region_scale), T, dimension,
        :control_trust_region_scale,
    ))
    if hasproperty(opts, :control_scaling_step_scale)
        setproperty!(opts, :control_scaling_step_scale, normalize_scale_matrix(
            getproperty(opts, :control_scaling_step_scale), T, dimension,
            :control_scaling_step_scale,
        ))
    end
    return opts
end

function uniform_problem_dimensions(prob::Problem, solver::Symbol)
    state_dims, control_dims = dims(prob)
    state_dims = state_dims isa Integer ? [state_dims] : collect(state_dims)
    control_dims = control_dims isa Integer ? [control_dims] : collect(control_dims)
    isempty(state_dims) && throw(ArgumentError("$(solver) requires at least one state dimension."))
    isempty(control_dims) && throw(ArgumentError("$(solver) requires at least one control dimension."))
    all(==(first(state_dims)), state_dims) ||
        throw(ArgumentError("$(solver) does not support varying state dimensions."))
    all(==(first(control_dims)), control_dims) ||
        throw(ArgumentError("$(solver) does not support varying control dimensions."))
    return first(state_dims), first(control_dims)
end

function validate_constraint_senses(constraints, solver::Symbol;
        allow_conic::Bool=false, allow_positive_orthant::Bool=false)
    for constraint in constraints
        constraint_sense = sense(constraint)
        supported = constraint_sense isa Equality || constraint_sense isa Inequality ||
            (allow_positive_orthant && constraint_sense isa PositiveOrthant) ||
            (allow_conic && constraint_sense isa Conic)
        supported || throw(ArgumentError(
            "$(solver) does not support constraint sense $(typeof(constraint_sense))."
        ))
    end
    return constraints
end

function reset!(stats::AbstractSolverStats, N::Int, parent::Symbol)
    if parent == stats.parent
        stats.is_reset = false  # force a reset
        reset!(stats, N)
    end
    return nothing
end

function reset!(stats::AbstractSolverStats, N::Int=0)
    stats.is_reset && return nothing
    stats.iterations = 0
    function reset!(v::AbstractVector{T}, N::Int) where T
        resize!(v, N)
        v .= zero(T)
    end
    reset!(stats.iteration, N)
    reset!(stats.cost, N)
    reset!(stats.dJ, N)
    reset!(stats.c_max, N)
    reset!(stats.gradient, N)
    reset!(stats.primal_residual, N)
    reset!(stats.dual_residual, N)
    reset!(stats.complementarity, N)
    stats.tstart = time_ns()
    stats.tsolve = Inf
    stats.is_reset = true
    stats.status = UNSOLVED
    if hasfield(typeof(stats), :final_riccati_attempted)
        stats.final_riccati_attempted = false
        stats.final_riccati_success = false
        stats.final_riccati_failure_reason = :not_attempted
    end
    if hasfield(typeof(stats), :failure_reason)
        stats.failure_reason = :none
    end
    return nothing
end

function record_iteration!(stats::AbstractSolverStats;
        cost=NaN, dJ=NaN, c_max=NaN, gradient=NaN,
        primal_residual=NaN, dual_residual=NaN, complementarity=NaN, iter=true
    )
    if iter
        stats.iterations += 1
    end
    i = stats.iterations
    function record!(vec, val, i)
        if isnan(val)
            if vec[i] != 0
                val = vec[i]
            elseif i > 1
                val = vec[i-1]
            else
                val = vec[i]
            end
        end
        vec[i] = val
    end
    stats.iteration[i] = i
    record!(stats.cost, cost, i)
    record!(stats.dJ, dJ, i)
    record!(stats.c_max, c_max, i)
    record!(stats.gradient, gradient, i)
    record!(stats.primal_residual, primal_residual, i)
    record!(stats.dual_residual, dual_residual, i)
    record!(stats.complementarity, complementarity, i)
    return stats.iterations
end

function trim!(stats::AbstractSolverStats, parent::Symbol)
    if parent == stats.parent
        trim!(stats)
    end
end
function trim!(stats::AbstractSolverStats)
    N = stats.iterations
    resize!(stats.iteration, N)
    resize!(stats.cost, N)
    resize!(stats.dJ, N)
    resize!(stats.c_max, N)
    resize!(stats.gradient, N)
    resize!(stats.primal_residual, N)
    resize!(stats.dual_residual, N)
    resize!(stats.complementarity, N)
    stats.is_reset = false
    return N
end

function Base.Dict(stats::AbstractSolverStats)
    fields = (:iteration, :cost, :dJ, :c_max, :gradient,
        :primal_residual, :dual_residual, :complementarity)
    hasfield(typeof(stats), :penalty_max) && (fields = (fields..., :penalty_max))
    pairs = [field=>getfield(stats,field) for field in fields]
    Base.Dict(pairs...)
end
