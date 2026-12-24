# Internal constructors may take ownership only of stages compiled in this module.
struct _OwnedStageTransitions end

"""
    Problem{T}

Trajectory Optimization Problem.
Contains the full definition of a trajectory optimization problem, including:
* dynamics model (`AbstractDiscreteMap`)
* objective (`Objective`)
* constraints (`ConstraintList`)
* initial state (`x0`)
* Primal variables (state and control trajectories)
* Discretization information: time grid and observation plan (`EpochManager`) and number
  of knot points (`N`)

# Constructor
```julia
Problem(dynamics; epoch, initial_state, objective, process_noise=nothing,
        constraints=nothing, initial_guess=(;), integration=RK4(dynamics),
        maneuvertype=CONTINUOUS)
```

The constructor compiles nominal dynamics and, when covariances and a process
noise model are given, the full-covariance belief state; see its method
documentation for the covariance inputs. `epoch` specifies the knots, their
times and the observation plan.

`initial_guess=(states=X0, controls=U0)` accepts matrices with knots in columns
or vectors of vectors. Controls may also be a constant vector or named
components. The initial state is the fixed boundary condition, separate from the
trajectory guess.
"""
struct Problem{T<:AbstractFloat}
    model::Vector{<:AbstractDiscreteMap}
    obj::AbstractObjective
    constraints::ConstraintList
    epoch::EpochManager
    x0::AbstractVector
    Z::SampledTrajectory{Nx,Nu,T,KP} where {Nx,Nu,KP}
    N::Int
    function Problem(::_OwnedStageTransitions, transitions::Vector{<:AbstractDiscreteMap}, obj::AbstractObjective,
            constraints::ConstraintList, epoch::EpochManager, x0::AbstractVector,
            Z::SampledTrajectory{Nx,Nu,V,KP}, N::Int, t0::T, tf::T) where {T,Nx,Nu,V,KP}
        length(transitions) == num_knots(epoch) - 1 ||
            throw(DimensionMismatch("compiled transitions must match maneuver stages"))
        nx, nu = dims(transitions)
        N == num_knots(epoch) || throw(DimensionMismatch("trajectory knot count must match maneuver stages"))
        length(x0) == nx[1] || throw(DimensionMismatch("initial state dimension does not match model"))
        length(Z) == N || throw(DimensionMismatch("trajectory length does not match stages"))
        for k in 1:N
            state_dim(Z[k]) == nx[k] || throw(DimensionMismatch("state at knot $k does not match model"))
            k == N || control_dim(Z[k]) == nu[k] || throw(DimensionMismatch("input at knot $k does not match model"))
        end
        @assert time(Z[1]) ≈ t0
        @assert time(Z[end]) ≈ tf
        Z_new = SampledTrajectory([copy_knotpoint(z) for z in Z])
        objective, bound_constraints = _bind_problem_functions(obj, constraints, transitions)
        new{T}(transitions, objective, bound_constraints, copy(epoch), copy(x0), Z_new, N)
    end
end

"Default input vector of a stage map: zeros, with each input block's declared default."
function _default_stage_control(model)
    layout = model_layout(model)
    value = zeros(layout_dimension(layout, :input))
    for block in layout.inputs
        block.default === nothing || (blockview(value, block) .= block.default)
    end
    return value
end

"The compiled discrete transition between adjacent optimization knots."
@inline stage_transition(prob::Problem, k::Integer) = prob.model[k]

#############################################
# Getters
#############################################

"""
    dims(prob)

Return vectors of the state and control dimensions at each time step in the problem.
"""
dims(prob::Problem) = dims(prob.model)

"""
    horizonlength(prob::Problem)

Number of knot points in the time horizon, i.e. the length of the sampled
state and control trajectories.
"""
horizonlength(prob::Problem) = prob.N

"""
	times(::Problem)

Get the times for all the knot points in the problem.
"""
@inline times(prob::Problem) = times(trajectory(prob))

"""
    get_initial_time(problem)

Get the initial time of the trajectory.
"""
get_initial_time(prob::Problem) = time(trajectory(prob)[1])

"""
    get_final_time(problem)

Get the final time of the trajectory.
"""
get_final_time(prob::Problem) = time(trajectory(prob)[end])

"Get problem constraints. Returns `ConstraintList`."
@inline get_constraints(prob::Problem) = prob.constraints

set_constraint_options!(prob::Problem, options) = (set_constraint_options!(get_constraints(prob), options); prob)

"""
    get_model(prob::Problem)

Get the dynamics models used at each time step.
Returns a vector of `AbstractDiscreteMap` subtypes. Homogeneous
stage maps retain their concrete element type. Reconstruct the problem when
changing a model type or layout so decision bindings are validated again.
"""
@inline get_model(prob::Problem) = prob.model

"Get the objective. Returns an `AbstractObjective`."
@inline get_objective(prob::Problem) = prob.obj

"Get the trajectory. Returns an `SampledTrajectory`"
@inline trajectory(prob::Problem) = prob.Z

"Get the epoch. Returns an `EpochManager`"
@inline get_epoch(prob::Problem) = prob.epoch

"Determines if the problem is constrained."
@inline is_constrained(prob::Problem) = !isempty(get_constraints(prob))

"Get the in initial state. Returns an `AbstractVector`."
@inline get_initial_state(prob::Problem) = prob.x0

#############################################
# Setters
#############################################

for f in (:error_covariance, :estimated_state_covariance, :true_state_covariance)
    @eval $f(prob::Problem) = $f(trajectory(prob))
end

"Evaluate the original objective on the current trajectory."
objective_value(prob::Problem) = cost(prob.obj, trajectory(prob))

#############################################
# Other Methods
#############################################

@inline rollout!(sig::FunctionSignature, prob::Problem) =
    rollout!(sig, get_model(prob), trajectory(prob), get_epoch(prob), get_initial_state(prob))

function rollout!(sig::FunctionSignature, models::Vector{<:AbstractDiscreteMap},
                Z::AbstractTrajectory, E::EpochManager, x0)
    setstate!(Z[1], x0)
    for k = 1:length(Z)-1
        propagate_dynamics!(sig, models[k], Z[k+1], Z[k])
    end
end
