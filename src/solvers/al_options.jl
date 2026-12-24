"""
    ALSolverOptions(; kwargs...)

Options of the augmented Lagrangian `ALSolver`. It accepts the fields of
`DDPSolverOptions`, which configure the inner DDP solves, and adds:

- `iterations = 20000`: maximum number of inner DDP iterations over the solve.
- `iterations_outer = 100`: maximum number of dual and penalty updates.
- `constraint_tolerance = 1e-8`: maximum constraint violation at convergence.
- `cost_tolerance_intermediate = 1e-6`, `gradient_tolerance_intermediate = 1.0`:
  inner tolerances of every outer iteration but the last allowed one, which
  uses `cost_tolerance` and `gradient_tolerance`.
- `constraint_defaults = ConstraintOptions()`: penalty settings of the
  constraints given without their own options.
- `penalty_update_threshold = 0.25`: the penalties grow only when the
  violation has not dropped below this fraction of the previous one.

The examples use these defaults except for the options they set explicitly.
"""
Base.@kwdef mutable struct ALSolverOptions{T} <: AbstractSolverOptions{T}
    # Optimality Tolerances
    constraint_tolerance::T = 1e-8
    cost_tolerance::T = 1e-8
    cost_tolerance_intermediate::T = 1e-6
    gradient_tolerance::T = 10.0
    gradient_tolerance_intermediate::T = 1.0

    closed_loop_initial_rollout::Bool = false

    # TrustRegion method
    trust_region_radius::T = 1e-3
    trust_region_radius_max::T = 1e2
    trust_region_radius_min::T = 1e-16
    trust_region_expand_tolerance::T = 0.1
    trust_region_accept_tolerance::T = 0.1
    trust_region_update_fraction::T = 0.25
    trust_region_max_iterations::Int = 100
    control_trust_region_scale = 1.0
    # nothing: ComponentArray controls only; true: all controls; false: disabled
    automatic_control_scaling::Union{Nothing,Bool} = nothing
    control_scaling_strategy::Symbol = :block_relative
    control_scaling_application::Symbol = :policy
    control_scaling_power::T = 0.5
    control_scaling_min::T = 1e-6
    control_scaling_max::T = 1e6
    control_scaling_step_scale = 1.0
    control_norm_limit::T = 1.0e14
    numerical_zero_tolerance::T = 1e-15
    safeguard_enabled::Bool = true
    feedback_gain_safeguard_factor::T = 1.0e+3
    control_saturation_enabled::Bool = false
    feedforward_step_safeguard_factor::T = 1.0e+3
    svd_backward_pass::Bool = false
    svd_min_singular_value::T = 1e-12
    # Recompute the final augmented-Lagrangian value recursion at convergence.
    compute_final_riccati::Bool = true

    # Augmented Lagrangian. Per-constraint options are given with the constraints
    # (`constraints=[c => :stages => ConstraintOptions(...)]`); the others use these.
    constraint_defaults::ConstraintOptions{T} = ConstraintOptions()
    penalty_update_threshold::T = 0.25
    # Problems with many stages can need many gradual dual/penalty rounds. The
    # cap only bounds the runtime of a failing solve, so it is set generously.
    iterations_outer::Int = 100
    terminate_at_max_penalty::Bool = false
    # Optional callable `(solver, outer_iteration) -> nothing`, invoked after
    # outer tolerances are selected and before the inner DDP solve.
    al_outer_callback = nothing
    ddp_iteration_callback = nothing

    # General options
    # `nothing`: the stage maps' own method (analytic expansions for belief maps)
    dynamics_diffmethod::Union{Nothing,DiffMethod} = nothing
    dynamics_expansion_order::Int = 2
    trim_stats::Bool = true  # disable if you want to call methods after solve that add to history
    iterations::Int = 20000  # max number of iterations
    show_summary::Bool = true
    verbose::Int = 0
end

"""
    ALSolverStats

Struct containing key statistics collected during the solve, such as histories of
the cost and constraint violations by time step, number of iterations, solve time, etc.
"""
Base.@kwdef mutable struct ALSolverStats{T} <: AbstractSolverStats{T}
    # Iteration counts
    iterations::Int = 0
    iterations_outer::Int = 0
    iterations_pn::Int = 0

    # Iteration stats
    iteration::Vector{Int} = Int[]
    iteration_outer::Vector{Int} = Int[]
    # Projected-Newton flags. No solver here takes projected-Newton steps, so
    # `iterations_pn` stays 0 and every `iteration_pn` entry stays false.
    iteration_pn::Vector{Bool} = Bool[]
    cost::Vector{T} = Float64[]
    dJ::Vector{T} = Float64[]
    c_max::Vector{T} = Float64[]
    gradient::Vector{T} = Float64[]
    primal_residual::Vector{T} = Float64[]
    dual_residual::Vector{T} = Float64[]
    complementarity::Vector{T} = Float64[]
    penalty_max::Vector{T} = Float64[]

    # iLQR
    dJ_zero_counter::Int = 0
    is_failed::Bool = false
    is_trustregion_failed::Bool = false
    is_trustregion_minimized::Bool = false


    final_riccati_attempted::Bool = false
    final_riccati_success::Bool = false
    final_riccati_failure_reason::Symbol = :not_attempted

    # Other
    tstart::Float64 = Base.time()
    tsolve::Float64 = Inf
    status::TerminationStatus = UNSOLVED
    is_reset::Bool = false
    "Which solver is the top-level solver and responsible for resetting and trimming."
    parent::Symbol
end

function reset!(stats::ALSolverStats, N::Int, parent::Symbol)
    if parent == stats.parent
        stats.is_reset = false  # force a reset
        reset!(stats, N)
    end
    return nothing
end

function reset!(stats::ALSolverStats, N::Int=0)
    stats.is_reset && return nothing
    stats.iterations = 0
    stats.iterations_outer = 0
    stats.iterations_pn = 0
    function reset!(v::AbstractVector{T}, N::Int) where T
        resize!(v, N)
        v .= zero(T)
    end
    reset!(stats.iteration, N)
    reset!(stats.iteration_outer, N)
    reset!(stats.iteration_pn, N)
    reset!(stats.cost, N)
    reset!(stats.dJ, N)
    reset!(stats.c_max, N)
    reset!(stats.gradient, N)
    reset!(stats.primal_residual, N)
    reset!(stats.dual_residual, N)
    reset!(stats.complementarity, N)
    reset!(stats.penalty_max, N)
    stats.tstart = time_ns()
    stats.tsolve = Inf
    stats.dJ_zero_counter = 0
    stats.is_failed = false
    stats.is_trustregion_failed = false
    stats.is_trustregion_minimized = false
    stats.final_riccati_attempted = false
    stats.final_riccati_success = false
    stats.final_riccati_failure_reason = :not_attempted
    stats.is_reset = true
    stats.status = UNSOLVED
    return nothing
end

function record_iteration!(stats::ALSolverStats;
        cost=NaN, dJ=NaN, c_max=NaN, gradient=NaN, penalty_max=NaN,
        primal_residual=NaN, dual_residual=NaN, complementarity=NaN,
        is_pn::Bool=false, is_outer::Bool=false, iter=true
    )
    # don't increment the iteration for an outer loop
    if iter
        if is_outer
            stats.iterations_outer += 1
        else
            stats.iterations += 1
        end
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
    stats.iteration_outer[i] = stats.iterations_outer
    stats.iteration_pn[i] = is_pn
    record!(stats.cost, cost, i)
    record!(stats.dJ, dJ, i)
    record!(stats.c_max, c_max, i)
    record!(stats.gradient, gradient, i)
    record!(stats.primal_residual, primal_residual, i)
    record!(stats.dual_residual, dual_residual, i)
    record!(stats.complementarity, complementarity, i)
    record!(stats.penalty_max, penalty_max, i)
    is_pn && (stats.iterations_pn += 1)
    return stats.iterations
end

function trim!(stats::ALSolverStats, parent::Symbol)
    if parent == stats.parent
        trim!(stats)
    end
end
function trim!(stats::ALSolverStats)
    N = stats.iterations
    resize!(stats.iteration, N)
    resize!(stats.iteration_outer, N)
    resize!(stats.iteration_pn, N)
    resize!(stats.cost, N)
    resize!(stats.dJ, N)
    resize!(stats.c_max, N)
    resize!(stats.gradient, N)
    resize!(stats.primal_residual, N)
    resize!(stats.dual_residual, N)
    resize!(stats.complementarity, N)
    resize!(stats.penalty_max, N)
    stats.is_reset = false
    return N
end

function Base.Dict(stats::ALSolverStats)
    fields = (:iteration, :iteration_outer, :iteration_pn,
        :cost, :dJ, :c_max, :gradient, :primal_residual, :dual_residual,
        :complementarity, :penalty_max)
    pairs = [field=>getfield(stats,field) for field in fields]
    Base.Dict(pairs...)
end
