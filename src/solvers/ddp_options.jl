"""
    DDPSolverOptions(; kwargs...)

Options of the unconstrained `DDPSolver`. The most used ones:

- `iterations = 1000`: maximum number of DDP iterations.
- `cost_tolerance = 1e-6`, `gradient_tolerance = 1e-6`: converged when the
  cost decrease is below `cost_tolerance` and the mean over the knots of
  `max_i |d_i| / (|u_i| + 1)` (feedforward step `d`) is below
  `gradient_tolerance`.
- `trust_region_radius = 1e-3` (initial), `trust_region_radius_min`,
  `trust_region_radius_max`: trust region of the control step.
- `dynamics_expansion_order = 2`: order of the dynamics expansion (1 or 2).
- `dynamics_diffmethod = nothing`: differentiation of the dynamics; `nothing`
  uses the stage maps' own method (the analytic expansions for belief maps).
- `control_saturation_enabled = false`, `control_norm_limit = 1e14`: when
  enabled, the forward pass scales each control down to the norm limit.
- `verbose = 0`, `show_summary = true`: iteration log level and final summary.

The remaining fields tune the control scaling of the trust region and the step
safeguards; their defaults are the settings used in the paper's examples.
"""
Base.@kwdef mutable struct DDPSolverOptions{T} <: AbstractSolverOptions{T}
    # Optimality Tolerances
    cost_tolerance::T = 1e-6
    gradient_tolerance::T = 1e-6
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
    # :block_relative uses the block-relative trust metric.
    # :jacobi_geomean uses one geometric reference; :jacobi_block_geomean
    # uses an independent reference for each top-level ComponentVector block.
    control_scaling_strategy::Symbol = :block_relative
    # :policy applies the selected metric to both feedforward and feedback
    # regularization. :feedforward keeps the feedback solve on the supplied
    # physical trust-region metric and therefore solves a second TRQP per stage.
    control_scaling_application::Symbol = :policy
    control_scaling_power::T = 0.5
    control_scaling_min::T = 1e-6
    control_scaling_max::T = 1e6
    # Extra diagonal metric applied only to the scaled feedforward TRQP.
    # This is normalized to a matrix at solver construction.
    control_scaling_step_scale = 1.0
    control_norm_limit::T = 1.0e14
    numerical_zero_tolerance::T = 1.0e-15
    safeguard_enabled::Bool = true
    feedback_gain_safeguard_factor::T = 1.0e+3
    control_saturation_enabled::Bool = false
    feedforward_step_safeguard_factor::T = 1.0e+3
    svd_backward_pass::Bool = false
    svd_min_singular_value::T = 1e-12
    # Recompute the unregularized value recursion at a successful final iterate.
    compute_final_riccati::Bool = true
    # Called after each inner iteration as callback(solver, info).
    ddp_iteration_callback = nothing

    # General options
    # `nothing`: the stage maps' own method (analytic expansions for belief maps)
    dynamics_diffmethod::Union{Nothing,DiffMethod} = nothing
    dynamics_expansion_order::Int = 2
    trim_stats::Bool = true  # disable if you want to call methods after solve that add to history
    iterations::Int = 1000   # max number of iterations
    show_summary::Bool = true
    verbose::Int = 0
end

Base.@kwdef mutable struct DDPSolverStats{T} <: AbstractSolverStats{T}
    # Iteration counts
    iterations::Int = 0

    # Iteration stats
    iteration::Vector{Int} = Int[]
    cost::Vector{T} = Float64[]
    dJ::Vector{T} = Float64[]
    c_max::Vector{T} = Float64[]
    gradient::Vector{T} = Float64[]
    primal_residual::Vector{T} = Float64[]
    dual_residual::Vector{T} = Float64[]
    complementarity::Vector{T} = Float64[]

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
