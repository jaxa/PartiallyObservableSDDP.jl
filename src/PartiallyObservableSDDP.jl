"""
    PartiallyObservableSDDP

Belief-space trajectory optimization under partial observability: full
covariance belief dynamics with second-order expansions, stochastic costs and
constraints, an augmented Lagrangian differential dynamic programming solver,
and closed-loop Monte Carlo evaluation.

Companion code for "Stochastic Differential Dynamic Programming for Trajectory
Optimization Under Partial Observability", Journal of Guidance, Control, and
Dynamics, in press, doi:10.2514/1.G010208 (arXiv:2605.07529).
"""
module PartiallyObservableSDDP

using ComponentArrays, StaticArrays, LinearAlgebra
using ForwardDiff, FiniteDiff
using LoopVectorization
using Random, Statistics
using Parameters: @unpack
using StaticArrays: SUnitRange
import SciMLBase
using SciMLBase: ODEProblem
using OrdinaryDiffEqTsit5: Tsit5
using OrdinaryDiffEqVerner: Vern6, Vern7, Vern8, Vern9
using Distributions
using SolverLogging, Crayons

import Base: copyto!
# Solvers add methods to the shared `solve!`, so they compose with SciML and
# other CommonSolve packages instead of shadowing them.
import CommonSolve: solve!

const ColonSlice = Base.Slice{Base.OneTo{Int}}
const DataVector{T} = Union{Vector{T},StaticVector{<:Any,T},SubArray{T,1},ComponentVector{T}}

# ---------------------------------------------------------------------------
# Dense tensor kernels (generated at load time)
# ---------------------------------------------------------------------------
include("kernels/TensorKernels.jl")
import .TensorKernels
for kernel_name in (TensorKernels.KERNEL_NAMES..., Symbol("@fastloop"), :LOOP_KERNEL, :KERNEL_INLINE)
    @eval const $(kernel_name) = getfield(TensorKernels, $(QuoteNode(kernel_name)))
end

# ---------------------------------------------------------------------------
# Model interfaces: knot points, functions, automatic differentiation,
# state geometry and component storage, expansions, trajectories
# ---------------------------------------------------------------------------
include("interfaces/utils.jl")
include("interfaces/contraction.jl")
include("interfaces/knotpoint.jl")
include("interfaces/functionbase.jl")
include("interfaces/scalar_function.jl")
include("interfaces/state_geometry.jl")
include("interfaces/continuous_dynamics.jl")
include("interfaces/discrete_map.jl")
include("interfaces/observations.jl")
include("interfaces/expansion.jl")
include("interfaces/autodiff.jl")
include("interfaces/component_storage.jl")
include("interfaces/layout.jl")
include("interfaces/model_copy.jl")
include("interfaces/trajectories.jl")
include("interfaces/trajectory_api.jl")

# ---------------------------------------------------------------------------
# Time chart and discrete maps built from continuous dynamics
# ---------------------------------------------------------------------------
include("dynamics/time_chart.jl")
include("dynamics/integrated_map.jl")
include("dynamics/composed_map.jl")
include("dynamics/integration.jl")
include("dynamics/restricted_map.jl")
include("dynamics/map_operations.jl")
include("dynamics/map_copy.jl")

# ---------------------------------------------------------------------------
# Full covariance belief dynamics and their expansions
# ---------------------------------------------------------------------------
include("beliefs/matrix_helpers.jl")
include("beliefs/covariance_workspace.jl")
include("beliefs/expansion_cache.jl")
include("beliefs/derivative_projection.jl")
include("beliefs/observation_schedule.jl")
include("beliefs/kernel_data.jl")
include("beliefs/belief_map.jl")
include("beliefs/belief_interfaces.jl")
include("beliefs/belief_copy.jl")
include("beliefs/process_noise.jl")
include("beliefs/belief_expansion.jl")
include("beliefs/third_order_expansion.jl")

# ---------------------------------------------------------------------------
# Problem definition: time, epochs, observation plans, costs, constraints
# ---------------------------------------------------------------------------
include("problem/utils.jl")
include("problem/deferred_dimensions.jl")
include("problem/cost_functions.jl")
include("problem/cost_functions_stochastic.jl")
include("problem/objective.jl")
include("problem/time.jl")
include("problem/epoch_manager.jl")
include("problem/observation_plan.jl")
include("problem/cones.jl")
include("problem/abstract_constraint.jl")
include("problem/constraints.jl")
include("problem/constraints_stochastic.jl")
include("problem/constraint_list.jl")
include("problem/stage_transitions.jl")
include("problem/function_storage.jl")
include("problem/problem.jl")
include("problem/definition.jl")

# ---------------------------------------------------------------------------
# Solvers: unconstrained DDP and the augmented Lagrangian wrapper
# ---------------------------------------------------------------------------
const matmul! = mul!
include("solvers/utils.jl")
include("solvers/solvers.jl")
include("solvers/solver_opts.jl")
include("solvers/dynamics_expansion.jl")
include("solvers/cost_expansion.jl")
include("solvers/common.jl")
include("solvers/alcon.jl")
include("solvers/alconset.jl")
include("solvers/ddp_options.jl")
include("solvers/ddp_solver.jl")
include("solvers/ddp_forwardpass.jl")
include("solvers/ddp_backwardpass.jl")
include("solvers/ddp_solve.jl")
include("solvers/al_stationarity.jl")
include("solvers/al_options.jl")
include("solvers/al_objective.jl")
include("solvers/al_solver.jl")
include("solvers/al_solve.jl")
include("solvers/public_api.jl")

# ---------------------------------------------------------------------------
# Closed-loop simulation: estimators, guidance policies, Monte Carlo
# ---------------------------------------------------------------------------
include("simulation/guidance.jl")
include("simulation/estimation.jl")
include("simulation/monte_carlo.jl")

include("docstrings.jl")

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
# Only the names used to define, solve and evaluate a problem are exported.
# Model methods (`PO.dynamics`, `PO.evaluate`, `PO.state_dim`, ...), accessors
# (`PO.states`, `PO.num_knots`, ...) and time units (`PO.days`) are used
# qualified; they are declared `public` below.
# Model definition
export AbstractContinuousDynamics, AbstractProcessNoise, AbstractObservation,
    AbstractObservationNoise, @autodiff, StaticReturn, InPlace, CONTINUOUS, IMPULSIVE
# Integrators
export RK4, DiffEq
# Time and observations
export EpochManager, AffineTimeChart, ObservationPlan, ObservationSource
# Problem definition
export Problem, StochasticMinimumFuelCost, GoalConstraint, StochasticControlNorm,
    LogSchattenMaxApprox, LinearStateChanceConstraint
# Solvers
export DDPSolver, DDPSolverOptions, ALSolver, ALSolverOptions, ConstraintOptions, solve!,
    solution_summary
# Simulation
export LTVFeedbackGuidance, EKFEstimator, MonteCarloConfig, run_monte_carlo

# Public names that are used qualified.
# Model methods
public dynamics, dynamics!, impulsive_dynamics, impulsive_dynamics!, evaluate, evaluate!,
    state_dim, control_dim, output_dim, dims, ForwardAD, FiniteDifference
# Solver results
public status, iterations, objective_value, max_violation, states, controls, state,
    error_covariance, estimated_state_covariance, true_state_covariance, set_initial_guess!,
    MonteCarloResult
# Time grid and units
public EphemerisEpoch, ephemeris_time, ephemeris_times, num_knots, knot_intervals,
    grid_start_time, grid_end_time, grid_intervals, seconds, days, years
# Trajectory rollout of a continuous model (used for the planet ephemerides
# of the Earth-to-Mars example)
public SampledTrajectory, IntegratedMap, rollout!

end # module
