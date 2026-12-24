# Docstrings for public names that are defined without one where they are
# implemented (abstract types, enum values, generic functions with many methods).

"""
    AbstractProcessNoise

Supertype of process-noise models. Define

    evaluate(model, x, u)       # returns F (n × w)
    state_dim(model), control_dim(model), output_dim(model)   # n, m, w

and mark the struct with [`@autodiff`](@ref). F Fᵀ is the noise intensity in the
covariance dynamics, so the noise may depend on the state and the control. With
`sig=InPlace()`, define `evaluate!(model, F, x, u)` instead.
"""
AbstractProcessNoise

"""
    AbstractObservation

Supertype of observation models y = h(x, t). Define

    evaluate(model, x, t)       # returns y
    state_dim(model), output_dim(model)

and mark the struct with [`@autodiff`](@ref). With `sig=InPlace()`, define
`evaluate!(model, y, x, t)` instead. A model that does not depend on time may
define `evaluate(model, x)`.
"""
AbstractObservation

"""
    AbstractObservationNoise

Supertype of observation-noise models. Define

    evaluate(model, x, t)       # returns the covariance R
    state_dim(model), output_dim(model)

and mark the struct with [`@autodiff`](@ref). The covariance may depend on the
state. With `sig=InPlace()`, define `evaluate!(model, R, x, t)` instead.
"""
AbstractObservationNoise

"""
    StaticReturn()

Function signature in which the model methods return their result
(`dynamics(model, x, u, t)`, `evaluate(model, ...)`). An `SVector` or `SMatrix`
gives the best performance. This is the default `sig` of [`Problem`](@ref).
"""
StaticReturn

"""
    InPlace()

Function signature in which the model methods write their result into the first
argument after the model (`dynamics!(model, ẋ, x, u, t)`,
`evaluate!(model, out, ...)`). Pass `sig=InPlace()` to [`Problem`](@ref).
"""
InPlace

"""
    CONTINUOUS

Maneuver type in which the control acts continuously through the dynamics
ẋ = f(x, u, t). This is the default `maneuvertype` of [`Problem`](@ref).
"""
CONTINUOUS

"""
    IMPULSIVE

Maneuver type in which the control is an impulse applied at the start of each
knot interval through `impulsive_dynamics(model, x, u, t)`, which returns the
state just after the impulse. The feedback correction is applied with it; the
dynamics then see a zero input. Pass `maneuvertype=IMPULSIVE` to
[`Problem`](@ref).
"""
IMPULSIVE

"""
    ForwardAD()

Derivative method that uses forward-mode automatic differentiation
(ForwardDiff.jl). This is the default `diffmethod` of [`Problem`](@ref).
"""
ForwardAD

"""
    FiniteDifference()

Derivative method that uses finite differences (FiniteDiff.jl).
"""
FiniteDifference

"""
    evaluate(model, x, u)       # process noise: returns F
    evaluate(model, x, t)       # observation: returns y; observation noise: returns R

Evaluate a process-noise, observation or observation-noise model. Define the
method for your model; see [`AbstractProcessNoise`](@ref),
[`AbstractObservation`](@ref) and [`AbstractObservationNoise`](@ref).
"""
evaluate

"""
    evaluate!(model, out, x, u)
    evaluate!(model, out, x, t)

In-place form of [`evaluate`](@ref), used with `sig=InPlace()`.
"""
evaluate!

"""
    impulsive_dynamics(model, x, u, t)

Return the state just after an impulse `u` at time `t`. Define it for dynamics
used with `maneuvertype=IMPULSIVE`.
"""
impulsive_dynamics

"""
    impulsive_dynamics!(model, xi, x, u, t)

In-place form of [`impulsive_dynamics`](@ref), used with `sig=InPlace()`.
"""
impulsive_dynamics!

"""
    state_dim(model)

Dimension of the state that the model takes. Define it for every model.
"""
state_dim

"""
    control_dim(model)

Dimension of the control. Define it for the dynamics and the process noise.
"""
control_dim

"""
    output_dim(model)

Dimension of the model's output: the number of noise channels w of a process
noise (F is n × w), or the dimension of the measurement of an observation and of
its noise. Dynamics take the state dimension.
"""
output_dim

"""
    solve!(solver)

Solve the problem from the solver's current trajectory and return the solver.
The results are read with [`solution_summary`](@ref) or the accessors
(`PO.status`, `PO.states`, `PO.controls`, ...).
"""
solve!(::AbstractSolver)

"""
    status(solver)

Termination status of the last solve, such as `SOLVE_SUCCEEDED` or
`MAX_ITERATIONS`.
"""
status

"""
    iterations(solver)

Number of iterations of the last solve.
"""
iterations

"""
    controls(solver, component::Symbol)
    controls(trajectory, component::Symbol)

Extract a named control component (`:nominal` or `:feedback_gain`) at each
control interval. See [`states`](@ref).
"""
controls

"""
    true_state_covariance(solver)
    true_state_covariance(trajectory)

Covariance of the true state about the nominal state at each knot: the sum of
[`error_covariance`](@ref) and [`estimated_state_covariance`](@ref).
"""
true_state_covariance
