# Quick start: a small light-dark problem that solves in a few seconds.
#
# A planar double integrator moves from the origin to (4, 0) in 4 s. A position
# sensor measures it once per control interval, with a noise that grows with
# the distance to a landmark at (5, 5). The solver optimizes the nominal
# control and the feedback gain under a chance constraint on the control norm,
# and a closed-loop Monte Carlo evaluates the policy with an EKF in the loop.
#
#   julia --project=. examples/quickstart.jl
#
# It needs only the package's own dependencies, so the root environment is
# enough.

using PartiallyObservableSDDP, LinearAlgebra, StaticArrays, Random
const PO = PartiallyObservableSDDP

# --- Models ---------------------------------------------------------------

# Dynamics ẋ = f(x, u, t): x = (position, velocity), u = acceleration.
PO.@autodiff struct DoubleIntegrator <: PO.AbstractContinuousDynamics end
PO.dynamics(::DoubleIntegrator, x, u, t) = @SVector [x[3], x[4], u[1], u[2]]
PO.state_dim(::DoubleIntegrator) = 4
PO.control_dim(::DoubleIntegrator) = 2

# Process noise: F(x, u) with F Fᵀ the noise intensity. Model parameters are
# fields; a parametric struct needs an inner constructor (see `@autodiff`).
PO.@autodiff struct ConstantNoise{T} <: PO.AbstractProcessNoise
    σ::T
    function ConstantNoise(σ)
        T = typeof(σ)
        new{T}(σ)
    end
end
PO.evaluate(model::ConstantNoise, x, u) = SMatrix{4,4}(model.σ * I)
PO.state_dim(::ConstantNoise) = 4
PO.control_dim(::ConstantNoise) = 2
PO.output_dim(::ConstantNoise) = 4

# Observation y = h(x, t): the position.
PO.@autodiff struct Position <: PO.AbstractObservation end
PO.evaluate(::Position, x, t) = @SVector [x[1], x[2]]
PO.state_dim(::Position) = 4
PO.output_dim(::Position) = 2

# Observation noise R(x, t): grows with the distance to the landmark.
PO.@autodiff struct LandmarkNoise{T} <: PO.AbstractObservationNoise
    base::T
    slope::T
    landmark::SVector{2,T}
    function LandmarkNoise(base, slope, landmark)
        T = typeof(base)
        new{T}(base, slope, SVector{2,T}(landmark))
    end
end
function PO.evaluate(model::LandmarkNoise, x, t)
    r² = (x[1] - model.landmark[1])^2 + (x[2] - model.landmark[2])^2
    σ² = model.base^2 + r² * model.slope^2
    return @SMatrix [σ² 0; 0 σ²]
end
PO.state_dim(::LandmarkNoise) = 4
PO.output_dim(::LandmarkNoise) = 2

# --- Problem --------------------------------------------------------------

dynamics = DoubleIntegrator()
n, m = PO.dims(dynamics)

# 8 knot points over 4 s, one position measurement at the end of every
# control interval.
plan = PO.ObservationPlan([PO.ObservationSource(:landmark, Position(),
    LandmarkNoise(1e-2, 1e-2, SVector(5.0, 5.0)); times=[1.0], basis=:stage_normalized)])
epoch = PO.EpochManager(; tspan=(0.0, 4.0), intervals=7, observation_plan=plan)

x0 = zeros(n)
xf = [4.0, 0.0, 0.0, 0.0]
Σ0 = Matrix(0.01I, n, n)   # initial estimation-error covariance
P0 = Matrix(0.01I, n, n)   # initial estimated-state covariance

# Minimum fuel, with penalties on the feedback gain and the covariances.
cost = PO.StochasticMinimumFuelCost(; smoothing=1e-8, gain_weight=1.0,
    error_covariance_weight=1.0, estimated_covariance_weight=1.0)

prob = PO.Problem(dynamics; epoch,
    initial_state=(nominal=x0, error_covariance=Σ0, estimated_state_covariance=P0),
    process_noise=ConstantNoise(1e-4),
    objective=(stage=cost, terminal=cost),
    constraints=[PO.StochasticControlNorm(5.0; probability=0.99, smoothing=1e-8) => :stages,
                 PO.GoalConstraint(xf) => :terminal => (penalty_initial=10.0,)],
    integration=PO.RK4(dynamics))

# --- Solve ----------------------------------------------------------------

solver = PO.ALSolver(prob; options=PO.ALSolverOptions(; verbose=0, show_summary=false))
PO.solve!(solver)
sol = PO.solution_summary(solver)

println("status:          ", sol.status)
println("iterations:      ", sol.iterations)
println("objective:       ", sol.objective)
println("max violation:   ", sol.max_violation)
println("terminal state:  ", round.(sol.nominal_states[end]; digits=6))

# Evaluate the policy only if the solve converged with every constraint
# satisfied; any other status means that convergence was not confirmed.
sol.status == PO.SOLVE_SUCCEEDED ||
    error("Solver convergence was not confirmed: $(sol.status)")

# --- Closed-loop Monte Carlo ----------------------------------------------

guidance = PO.LTVFeedbackGuidance(sol.nominal_controls, sol.feedback_gains, sol.nominal_states)
mc = PO.run_monte_carlo(prob, guidance, PO.MonteCarloConfig(n_trials=100, show_progress=false);
    rng=Xoshiro(1))

# `success_count` counts the trials that ran to the end without a numerical
# error, not constraint satisfaction. The RMS error is that of the terminal
# estimate, x_true - x_est, not the distance to the target.
println("Monte Carlo:     ", mc.success_count, "/", length(mc.trials),
    " trials completed without numerical errors")
println("RMS terminal estimation error: ", mc.rms_terminal_error)
